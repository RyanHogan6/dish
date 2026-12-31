"""Round 2 / Gate 2 helpers: fast window Ridge, width sweeps, saturation, checkpoints, and Gate 2 rules."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.decomposition import PCA

from src.round1 import noise_ceiling
from src.stimulus import TrainOnlyMinMax, fit_minmax_on_training
from src.targets import fit_standardizer_on_training

VALID_FAMILIES = (
    "pretrained_transformer",
    "convolutional",
    "pixel_reconstruction_vae",
    "raw_pixels",
)

DEFAULT_ENCODER_FAMILIES: dict[str, str] = {
    "dinov3_vits16": "pretrained_transformer",
    "clip_vit_b32": "pretrained_transformer",
    "dinov3_convnext_tiny": "convolutional",
    "resnet50": "convolutional",
    "sd_vae": "pixel_reconstruction_vae",
    "lab_vae": "pixel_reconstruction_vae",
    "pixel_pca": "raw_pixels",
}

CHECKPOINT_SCHEMA_VERSION = 1


@dataclass
class WidthSweepTransform:
    """Train-only PCA + per-width [0, 1] min-max scaling for a single encoder."""

    pca: PCA
    scalers: dict[int, TrainOnlyMinMax]
    widths: list[int]
    requested_widths: list[int]
    raw_dim: int
    max_available_dim: int
    n_samples_fit_: int
    fit_split_: str

    def project(self, features: np.ndarray) -> np.ndarray:
        flat = np.asarray(features, dtype=np.float32)
        if flat.ndim > 2:
            flat = flat.reshape(flat.shape[0], -1)
        return self.pca.transform(flat)

    def scale_projected(self, projected: np.ndarray, k: int) -> np.ndarray:
        k_int = int(k)
        if k_int not in self.scalers:
            raise KeyError(f"Width k={k_int} not fitted; available widths: {self.widths}")
        return self.scalers[k_int].transform(projected[:, :k_int]).astype(np.float32)

    def transform_k(self, features: np.ndarray, k: int) -> np.ndarray:
        return self.scale_projected(self.project(features), k)

    def transform_all(self, features: np.ndarray) -> dict[int, np.ndarray]:
        projected = self.project(features)
        return {k: self.scale_projected(projected, k) for k in self.widths}


def fit_width_sweep_transform(
    train_features: np.ndarray,
    widths: Sequence[int],
    *,
    scale_min: float = 0.0,
    scale_max: float = 1.0,
    seed: int = 0,
    max_width: int | None = None,
) -> WidthSweepTransform:
    """Fit nested PCA and per-width [0, 1] min-max scalers strictly on training photos."""
    flat = np.asarray(train_features, dtype=np.float32)
    if flat.ndim > 2:
        flat = flat.reshape(flat.shape[0], -1)
    if flat.ndim != 2:
        raise ValueError(f"Expected 2D training feature matrix, got shape {flat.shape}")
    n_train, raw_dim = int(flat.shape[0]), int(flat.shape[1])
    if n_train < 2:
        raise ValueError(f"Need at least 2 training samples, got {n_train}")

    max_available = min(n_train, raw_dim)
    cap = max_available if max_width is None else min(max_available, int(max_width))
    requested = sorted({int(k) for k in widths})
    valid_widths = [k for k in requested if 1 <= k <= cap]
    if not valid_widths:
        raise ValueError(
            f"No requested widths {requested} fit within available cap {cap} "
            f"(n_train={n_train}, raw_dim={raw_dim}, max_width={max_width})"
        )

    pca = PCA(n_components=max(valid_widths), random_state=int(seed))
    pca.fit(flat)
    train_projected = pca.transform(flat)
    scalers: dict[int, TrainOnlyMinMax] = {}
    for k in valid_widths:
        scalers[k] = fit_minmax_on_training(
            train_projected[:, :k],
            float(scale_min),
            float(scale_max),
        )

    return WidthSweepTransform(
        pca=pca,
        scalers=scalers,
        widths=valid_widths,
        requested_widths=requested,
        raw_dim=raw_dim,
        max_available_dim=max_available,
        n_samples_fit_=n_train,
        fit_split_="train",
    )


def extract_window_targets(eeg_avg: np.ndarray, window_mask: np.ndarray) -> np.ndarray:
    """Slice averaged EEG (n_images, n_channels, n_times) to window columns only."""
    arr = np.asarray(eeg_avg, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D averaged EEG (images, channels, time), got {arr.shape}")
    mask = np.asarray(window_mask, dtype=bool)
    if mask.ndim != 1 or mask.shape[0] != arr.shape[2]:
        raise ValueError(f"Window mask shape {mask.shape} incompatible with EEG time axis {arr.shape[2]}")
    if not np.any(mask):
        raise ValueError("Window mask selects zero time points")
    windowed = arr[:, :, mask]
    return windowed.reshape(arr.shape[0], -1).copy()


def _columnwise_mean_pearson(
    pred: np.ndarray,
    actual_centered: np.ndarray,
    actual_norm: np.ndarray,
) -> float:
    """Mean column-wise Pearson r matching src.metrics.window_mean(accuracy_over_time(...))."""
    if pred.shape[0] < 2:
        return 0.0
    a = pred - pred.mean(axis=0, keepdims=True)
    a_norm = np.sqrt(np.sum(a * a, axis=0))
    denom = a_norm * actual_norm
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    r = np.where(denom > 0.0, np.sum(a * actual_centered, axis=0) / safe_denom, 0.0)
    return float(np.mean(r))


class SVDRidgeSolver:
    """Single-pass compact-SVD Ridge solver across multiple alphas and target sets.

    Mathematically identical to ``sklearn.linear_model.Ridge(fit_intercept=True)``
    with train-only target standardization and window-only column scoring.
    """

    def __init__(self, train_x: np.ndarray, eval_x: np.ndarray) -> None:
        x_train = np.asarray(train_x, dtype=np.float64)
        x_eval = np.asarray(eval_x, dtype=np.float64)
        if x_train.ndim != 2 or x_eval.ndim != 2:
            raise ValueError(f"Expected 2D design matrices, got {x_train.shape} and {x_eval.shape}")
        if x_train.shape[1] != x_eval.shape[1]:
            raise ValueError(f"Feature dim mismatch {x_train.shape[1]} != {x_eval.shape[1]}")
        self.n_samples_fit_ = int(x_train.shape[0])
        self.x_mean_ = x_train.mean(axis=0, keepdims=True)
        xc_train = x_train - self.x_mean_
        xc_eval = x_eval - self.x_mean_
        u, s, vt = np.linalg.svd(xc_train, full_matrices=False)
        self._u = u
        self._s = s
        self._s2 = s * s
        self._xv = xc_eval @ vt.T

    def _project_target(self, train_y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_arr = np.asarray(train_y, dtype=np.float64)
        standardizer = fit_standardizer_on_training(y_arr)
        y_std = standardizer.transform(y_arr)
        uty = self._u.T @ y_std
        return uty, standardizer.mean_, standardizer.scale_

    def _predict_projected(
        self,
        uty: np.ndarray,
        mean_: np.ndarray,
        scale_: np.ndarray,
        alpha: float,
    ) -> np.ndarray:
        factors = self._s / (self._s2 + float(alpha))
        pred_std = self._xv @ (factors[:, None] * uty)
        return pred_std * scale_ + mean_

    def score_alphas(
        self,
        train_y: np.ndarray,
        eval_y: np.ndarray,
        alphas: Sequence[float],
    ) -> tuple[float, float, dict[float, float]]:
        if not alphas:
            raise ValueError("alpha_grid must be non-empty")
        uty, mean_, scale_ = self._project_target(train_y)
        y_eval = np.asarray(eval_y, dtype=np.float64)
        b = y_eval - y_eval.mean(axis=0, keepdims=True)
        b_norm = np.sqrt(np.sum(b * b, axis=0))

        best_alpha = float(alphas[0])
        best_score = -1e9
        scores: dict[float, float] = {}
        for alpha in alphas:
            alpha_f = float(alpha)
            pred = self._predict_projected(uty, mean_, scale_, alpha_f)
            score = _columnwise_mean_pearson(pred, b, b_norm)
            scores[alpha_f] = score
            if score > best_score:
                best_score = score
                best_alpha = alpha_f
        return best_alpha, float(best_score), scores

    def score_single(
        self,
        train_y: np.ndarray,
        eval_y: np.ndarray,
        alpha: float,
    ) -> float:
        uty, mean_, scale_ = self._project_target(train_y)
        y_eval = np.asarray(eval_y, dtype=np.float64)
        b = y_eval - y_eval.mean(axis=0, keepdims=True)
        b_norm = np.sqrt(np.sum(b * b, axis=0))
        pred = self._predict_projected(uty, mean_, scale_, float(alpha))
        return _columnwise_mean_pearson(pred, b, b_norm)


def score_no_dish_subjects_fast(
    train_x: np.ndarray,
    test_x: np.ndarray,
    subject_targets: dict[str, tuple[np.ndarray, np.ndarray]],
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    alpha_grid: Sequence[float],
    ceilings: dict[str, float],
    *,
    avg_targets: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Score no-dish Ridge EEG r for all subjects (+ subject average) in two SVD passes."""
    if not subject_targets:
        raise ValueError("subject_targets must be non-empty")
    fit_idx_arr = np.asarray(fit_idx, dtype=np.int64)
    val_idx_arr = np.asarray(val_idx, dtype=np.int64)
    alphas = [float(a) for a in alpha_grid]

    val_solver = SVDRidgeSolver(train_x[fit_idx_arr], train_x[val_idx_arr])
    test_solver = SVDRidgeSolver(train_x, test_x)

    per_subject: dict[str, dict[str, float]] = {}
    raw_scores: list[float] = []
    norm_scores: list[float] = []

    for subject, (train_y, test_y) in subject_targets.items():
        if subject not in ceilings:
            raise KeyError(f"Missing noise ceiling for subject {subject}")
        ceiling = float(ceilings[subject])
        if not np.isfinite(ceiling) or ceiling <= 0.0:
            raise ValueError(f"Invalid noise ceiling for {subject}: {ceiling}")
        best_alpha, val_r, _ = val_solver.score_alphas(
            train_y[fit_idx_arr],
            train_y[val_idx_arr],
            alphas,
        )
        test_r = test_solver.score_single(train_y, test_y, best_alpha)
        r_over_ceiling = float(test_r / ceiling)
        per_subject[subject] = {
            "eeg_r": float(test_r),
            "alpha": float(best_alpha),
            "val_eeg_r": float(val_r),
            "ceiling": ceiling,
            "r_over_ceiling": r_over_ceiling,
        }
        raw_scores.append(float(test_r))
        norm_scores.append(r_over_ceiling)

    subject_average: dict[str, float] | None = None
    if avg_targets is not None:
        avg_train_y, avg_test_y = avg_targets
        avg_alpha, avg_val_r, _ = val_solver.score_alphas(
            avg_train_y[fit_idx_arr],
            avg_train_y[val_idx_arr],
            alphas,
        )
        avg_test_r = test_solver.score_single(avg_train_y, avg_test_y, avg_alpha)
        subject_average = {
            "eeg_r": float(avg_test_r),
            "alpha": float(avg_alpha),
            "val_eeg_r": float(avg_val_r),
        }

    return {
        "per_subject": per_subject,
        "subject_average": subject_average,
        "mean_subject_eeg_r": float(np.mean(raw_scores)),
        "mean_r_over_ceiling": float(np.mean(norm_scores)),
        "max_r_over_ceiling": float(np.max(norm_scores)),
    }


def load_or_compute_ceilings(
    subjects: Sequence[str],
    *,
    round1_summary_path: str | Path | None = None,
    raw_test_eeg: dict[str, np.ndarray] | None = None,
    window_mask: np.ndarray | None = None,
    ceiling_splits: int = 20,
    ceiling_seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Load per-subject noise ceilings from Round 1 JSON, falling back to src.round1.noise_ceiling."""
    cached_ceilings: dict[str, Any] = {}
    summary_path = Path(round1_summary_path) if round1_summary_path is not None else None
    if summary_path is not None and summary_path.is_file():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("ceilings"), dict):
            cached_ceilings = payload["ceilings"]

    resolved: dict[str, dict[str, Any]] = {}
    for subject in subjects:
        entry = cached_ceilings.get(subject)
        ceiling_val: float | None = None
        if isinstance(entry, dict) and "ceiling" in entry:
            ceiling_val = float(entry["ceiling"])
        elif isinstance(entry, (int, float)):
            ceiling_val = float(entry)

        if ceiling_val is not None and np.isfinite(ceiling_val) and ceiling_val > 0.0:
            item = dict(entry) if isinstance(entry, dict) else {"ceiling": ceiling_val}
            item["ceiling"] = ceiling_val
            item["source"] = str(summary_path)
            resolved[subject] = item
            continue

        if raw_test_eeg is None or subject not in raw_test_eeg or window_mask is None:
            raise KeyError(
                f"Noise ceiling for {subject} not found in {summary_path} and "
                "no raw test EEG / window_mask was provided for fallback computation"
            )
        computed = noise_ceiling(
            raw_test_eeg[subject],
            window_mask,
            int(ceiling_splits),
            int(ceiling_seed),
        )
        computed["source"] = "computed_fallback"
        resolved[subject] = computed

    return resolved


def compute_saturation_width(
    curve: dict[int, float],
    *,
    tolerance: float = 0.01,
    rising_reference_k: int = 256,
    max_available_dim: int | None = None,
) -> dict[str, Any]:
    """Compute smallest k within ``tolerance`` ceiling-normalized r of peak, plus rising flag."""
    if not curve:
        raise ValueError("curve must be non-empty")
    ks = sorted(int(k) for k in curve)
    vals = {int(k): float(v) for k, v in curve.items()}
    peak_val = max(vals[k] for k in ks)
    min_val = min(vals[k] for k in ks)
    eps = 1e-12

    k_peak = min(k for k in ks if vals[k] >= peak_val - eps)
    sat_k = min(k for k in ks if vals[k] >= peak_val - float(tolerance) - eps)
    k_max = ks[-1]

    still_rising_at_256 = bool(
        k_max >= int(rising_reference_k)
        and k_peak == k_max
        and sat_k == k_max
        and len(ks) >= 2
    )
    if k_max < int(rising_reference_k) or len(ks) < 2:
        turned_over_at_256: bool | None = None
    else:
        turned_over_at_256 = bool(vals[k_max] <= vals[ks[-2]] + eps)

    return {
        "widths": ks,
        "curve": {str(k): vals[k] for k in ks},
        "peak_width": int(k_peak),
        "peak_r_over_ceiling": float(peak_val),
        "min_r_over_ceiling": float(min_val),
        "curve_span": float(peak_val - min_val),
        "saturation_width": int(sat_k),
        "saturation_tolerance": float(tolerance),
        "still_rising_at_256": still_rising_at_256,
        "turned_over_at_256": turned_over_at_256,
        "capped_below_256": bool(k_max < int(rising_reference_k)),
        "max_evaluated_width": int(k_max),
        "max_available_dim": None if max_available_dim is None else int(max_available_dim),
    }


def evaluate_gate2(
    blocks: Sequence[dict[str, Any]],
    encoder_families: dict[str, str] | None = None,
    *,
    saturation_tol: float = 0.01,
    flat_curve_threshold: float = 0.02,
    ceiling_stop_threshold: float = 1.0,
    base_round3_width: int = 64,
    rising_reference_k: int = 256,
    beyond_peak_width: int = 512,
) -> dict[str, Any]:
    """Evaluate Gate 2 saturation widths, diagnostic stops, and family-diverse finalists."""
    families = dict(DEFAULT_ENCODER_FAMILIES)
    if encoder_families:
        families.update(encoder_families)

    by_encoder: dict[str, list[dict[str, Any]]] = {}
    for block in blocks:
        enc = str(block["encoder"])
        by_encoder.setdefault(enc, []).append(block)

    encoder_summaries: dict[str, dict[str, Any]] = {}
    ceiling_violations: list[dict[str, Any]] = []
    global_max_r_over_ceiling = -1e9

    for enc, enc_blocks in sorted(by_encoder.items()):
        family = str(enc_blocks[0].get("family") or families.get(enc, ""))
        if family not in VALID_FAMILIES:
            raise ValueError(
                f"Encoder '{enc}' has invalid family '{family}'; expected one of {VALID_FAMILIES}"
            )
        curve = {int(b["k"]): float(b["mean_r_over_ceiling"]) for b in enc_blocks}
        raw_curve = {int(b["k"]): float(b["mean_subject_eeg_r"]) for b in enc_blocks}
        avg_curve = {
            int(b["k"]): (
                None
                if b.get("subject_average") is None
                else float(b["subject_average"]["eeg_r"])
            )
            for b in enc_blocks
        }
        max_avail_candidates = [
            int(b["max_available_dim"])
            for b in enc_blocks
            if b.get("max_available_dim") is not None
        ]
        max_avail = max(max_avail_candidates) if max_avail_candidates else None

        sat = compute_saturation_width(
            curve,
            tolerance=saturation_tol,
            rising_reference_k=rising_reference_k,
            max_available_dim=max_avail,
        )
        peak_k = sat["peak_width"]
        is_flat = bool(sat["curve_span"] < float(flat_curve_threshold))

        for b in enc_blocks:
            k_val = int(b["k"])
            for subject, subj_row in b.get("per_subject", {}).items():
                ratio = float(subj_row["r_over_ceiling"])
                if ratio > global_max_r_over_ceiling:
                    global_max_r_over_ceiling = ratio
                if ratio > float(ceiling_stop_threshold):
                    ceiling_violations.append(
                        {
                            "encoder": enc,
                            "family": family,
                            "k": k_val,
                            "subject": str(subject),
                            "eeg_r": float(subj_row["eeg_r"]),
                            "ceiling": float(subj_row["ceiling"]),
                            "r_over_ceiling": ratio,
                        }
                    )

        encoder_summaries[enc] = {
            "encoder": enc,
            "family": family,
            **sat,
            "peak_mean_subject_eeg_r": raw_curve[peak_k],
            "peak_subject_average_eeg_r": avg_curve[peak_k],
            "mean_subject_eeg_r_by_k": {str(k): raw_curve[k] for k in sorted(raw_curve)},
            "subject_average_eeg_r_by_k": {str(k): avg_curve[k] for k in sorted(avg_curve)},
            "is_flat": is_flat,
        }

    # Diagnostic Stop 1: every encoder curve is flat across k=16..256 (max - min < 0.02).
    flat_encoders = [name for name, info in encoder_summaries.items() if info["is_flat"]]
    stop_1_triggered = bool(
        len(encoder_summaries) > 0 and len(flat_encoders) == len(encoder_summaries)
    )
    diagnostic_stop_1 = {
        "name": "all_curves_flat",
        "triggered": stop_1_triggered,
        "threshold": float(flat_curve_threshold),
        "flat_encoders": flat_encoders,
        "curve_spans": {name: info["curve_span"] for name, info in encoder_summaries.items()},
        "reason": (
            f"All {len(encoder_summaries)} encoder curves are flat "
            f"(max - min < {flat_curve_threshold:.2f} ceiling-normalized); "
            "stop and debug PCA/scaling before entering Round 3."
            if stop_1_triggered
            else (
                f"{len(encoder_summaries) - len(flat_encoders)} of {len(encoder_summaries)} "
                f"encoders vary by >= {flat_curve_threshold:.2f} ceiling-normalized across k."
            )
        ),
    }

    # Diagnostic Stop 2: any encoder beats any subject's noise ceiling (r / ceiling > 1.0).
    stop_2_triggered = len(ceiling_violations) > 0
    diagnostic_stop_2 = {
        "name": "exceeds_noise_ceiling",
        "triggered": stop_2_triggered,
        "threshold": float(ceiling_stop_threshold),
        "n_violations": len(ceiling_violations),
        "max_r_over_ceiling": (
            None if global_max_r_over_ceiling <= -1e8 else float(global_max_r_over_ceiling)
        ),
        "violations": ceiling_violations,
        "reason": (
            f"{len(ceiling_violations)} (encoder, k, subject) cell(s) exceeded noise ceiling "
            f"(r / ceiling > {ceiling_stop_threshold:.2f}, max={global_max_r_over_ceiling:.4f}); "
            "stop and debug split/ceiling logic before entering Round 3."
            if stop_2_triggered
            else (
                f"No encoder exceeded any subject's noise ceiling "
                f"(max r/ceiling = {global_max_r_over_ceiling:.4f} <= {ceiling_stop_threshold:.2f})."
                if global_max_r_over_ceiling > -1e8
                else "No scores evaluated yet."
            )
        ),
    }

    # Rank encoders descending by peak 10-subject mean ceiling-normalized r.
    ranked_items = sorted(
        encoder_summaries.items(),
        key=lambda item: (
            -item[1]["peak_r_over_ceiling"],
            -item[1]["peak_mean_subject_eeg_r"],
            item[0],
        ),
    )
    ranking = [
        {
            "rank": idx + 1,
            "encoder": name,
            "family": info["family"],
            "peak_width": info["peak_width"],
            "peak_r_over_ceiling": info["peak_r_over_ceiling"],
            "peak_mean_subject_eeg_r": info["peak_mean_subject_eeg_r"],
            "saturation_width": info["saturation_width"],
            "still_rising_at_256": info["still_rising_at_256"],
        }
        for idx, (name, info) in enumerate(ranked_items)
    ]

    finalist_a = ranking[0] if ranking else None
    finalist_b = None
    if finalist_a is not None:
        for row in ranking[1:]:
            if row["family"] != finalist_a["family"]:
                finalist_b = row
                break

    round3_widths: list[int] = []
    beyond_peak_added = False
    if finalist_a is not None:
        width_set = {int(finalist_a["peak_width"]), int(base_round3_width)}
        a_info = encoder_summaries[finalist_a["encoder"]]
        max_avail_a = a_info.get("max_available_dim")
        if (
            a_info["still_rising_at_256"]
            and int(beyond_peak_width) > int(finalist_a["peak_width"])
            and (max_avail_a is None or int(max_avail_a) >= int(beyond_peak_width))
        ):
            width_set.add(int(beyond_peak_width))
            beyond_peak_added = True
        round3_widths = sorted(width_set)

    diagnostic_stop = stop_1_triggered or stop_2_triggered
    round3_allowed = bool(
        (not diagnostic_stop) and finalist_a is not None and finalist_b is not None
    )

    if diagnostic_stop:
        decision = "stop"
        reasons = []
        if stop_1_triggered:
            reasons.append("Diagnostic Stop 1 (all encoder curves flat)")
        if stop_2_triggered:
            reasons.append("Diagnostic Stop 2 (r / ceiling > 1.0)")
        decision_reason = "Gate 2 halted: " + " and ".join(reasons) + "."
    elif finalist_a is None or finalist_b is None:
        decision = "stop"
        decision_reason = (
            "Gate 2 could not select two family-diverse finalists "
            f"(finalist_a={finalist_a}, finalist_b={finalist_b})."
        )
    else:
        decision = "pass"
        decision_reason = (
            f"Finalist A = {finalist_a['encoder']} ({finalist_a['family']}, "
            f"peak k={finalist_a['peak_width']}, r/ceil={finalist_a['peak_r_over_ceiling']:.4f}); "
            f"Finalist B = {finalist_b['encoder']} ({finalist_b['family']}, "
            f"peak k={finalist_b['peak_width']}, r/ceil={finalist_b['peak_r_over_ceiling']:.4f}); "
            f"Round 3 widths = {round3_widths}."
        )

    return {
        "decision": decision,
        "decision_reason": decision_reason,
        "round3_allowed": round3_allowed,
        "diagnostic_stop": diagnostic_stop,
        "diagnostic_stop_1": diagnostic_stop_1,
        "diagnostic_stop_2": diagnostic_stop_2,
        "encoder_summaries": encoder_summaries,
        "ranking": ranking,
        "finalist_a": finalist_a,
        "finalist_b": finalist_b,
        "round3_widths": round3_widths,
        "beyond_peak_width_added": beyond_peak_added,
    }


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def checkpoint_path(checkpoint_dir: Path, encoder: str, k: int) -> Path:
    return checkpoint_dir / f"{encoder}_k{int(k)}.json"


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    to_write = dict(payload)
    to_write.setdefault("schema_version", CHECKPOINT_SCHEMA_VERSION)
    to_write.setdefault("completed_at_utc", datetime.now(timezone.utc).isoformat())
    atomic_write_json(path, to_write)


def load_valid_checkpoint(
    path: Path,
    *,
    encoder: str,
    k: int,
    expected_subjects: Sequence[str],
    expected_alpha_grid: Sequence[float],
) -> dict[str, Any] | None:
    """Return checkpoint payload if present and matching encoder, k, subjects, and alpha grid."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        return None
    if data.get("encoder") != encoder or int(data.get("k", -1)) != int(k):
        return None
    if list(data.get("subjects", [])) != list(expected_subjects):
        return None
    saved_alphas = [float(a) for a in data.get("alpha_grid", [])]
    if saved_alphas != [float(a) for a in expected_alpha_grid]:
        return None
    if not isinstance(data.get("per_subject"), dict):
        return None
    if set(data["per_subject"].keys()) != set(expected_subjects):
        return None
    return data


def render_progress_markdown(
    *,
    status: str,
    completed_blocks: Sequence[dict[str, Any]],
    total_blocks: int,
    elapsed_seconds: float,
    loaded_subjects: Sequence[str],
    gate2: dict[str, Any] | None = None,
    eta_seconds: float | None = None,
) -> str:
    done = len(completed_blocks)
    pct = (100.0 * done / total_blocks) if total_blocks > 0 else 100.0
    eta_text = "n/a" if eta_seconds is None else f"{eta_seconds:.1f}s"
    lines = [
        "# Round 2 / Gate 2 Progress",
        "",
        f"- Status: `{status}`",
        f"- Completed blocks: `{done}/{total_blocks}` ({pct:.1f}%)",
        f"- Subjects loaded ({len(loaded_subjects)}): {', '.join(loaded_subjects)}",
        f"- Elapsed: `{elapsed_seconds:.1f}s` | ETA: `{eta_text}`",
        f"- Updated (UTC): `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`",
        "",
        "## Completed `(encoder, k)` Blocks",
        "",
        "| encoder | family | k | mean raw r | mean r/ceiling | max r/ceiling | avg-EEG r | sec |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    sorted_blocks = sorted(completed_blocks, key=lambda b: (str(b["encoder"]), int(b["k"])))
    for b in sorted_blocks:
        avg_r = (
            ""
            if b.get("subject_average") is None
            else f"{float(b['subject_average']['eeg_r']):.4f}"
        )
        lines.append(
            f"| {b['encoder']} | {b['family']} | {int(b['k'])} | "
            f"{float(b['mean_subject_eeg_r']):.4f} | "
            f"{float(b['mean_r_over_ceiling']):.4f} | "
            f"{float(b['max_r_over_ceiling']):.4f} | "
            f"{avg_r} | {float(b.get('seconds', 0.0)):.2f} |"
        )

    if gate2 is not None and gate2.get("ranking"):
        lines.extend(
            [
                "",
                "## Running Encoder Ranking",
                "",
                "| rank | encoder | family | peak k | peak r/ceiling | sat k | still rising @256 |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for row in gate2["ranking"]:
            lines.append(
                f"| {row['rank']} | {row['encoder']} | {row['family']} | "
                f"{row['peak_width']} | {row['peak_r_over_ceiling']:.4f} | "
                f"{row['saturation_width']} | {row['still_rising_at_256']} |"
            )
        if gate2.get("diagnostic_stop_2", {}).get("triggered"):
            lines.extend(
                [
                    "",
                    f"ALERT: Diagnostic Stop 2 triggered — {gate2['diagnostic_stop_2']['reason']}",
                ]
            )
    return "\n".join(lines) + "\n"


def render_gate2_markdown(summary: dict[str, Any]) -> str:
    gate2 = summary["gate2"]
    lines = [
        "# Round 2 / Gate 2: No-Dish Encoder-Family & Width Selection",
        "",
        "Round 3 was not started.",
        "",
        "## Gate 2 Verdict",
        "",
        f"- Decision: **{gate2['decision'].upper()}**",
        f"- `round3_allowed`: `{gate2['round3_allowed']}`",
        f"- Summary: {gate2['decision_reason']}",
        "",
    ]

    fa = gate2.get("finalist_a")
    fb = gate2.get("finalist_b")
    if fa is not None:
        lines.append(
            f"- **Finalist A** (top overall): `{fa['encoder']}` (`{fa['family']}`), "
            f"peak `k = {fa['peak_width']}`, mean `r / ceiling = {fa['peak_r_over_ceiling']:.4f}`, "
            f"mean raw `r = {fa['peak_mean_subject_eeg_r']:.4f}`, "
            f"saturation width `k_sat = {fa['saturation_width']}`"
        )
    if fb is not None:
        lines.append(
            f"- **Finalist B** (top different family): `{fb['encoder']}` (`{fb['family']}`), "
            f"peak `k = {fb['peak_width']}`, mean `r / ceiling = {fb['peak_r_over_ceiling']:.4f}`, "
            f"mean raw `r = {fb['peak_mean_subject_eeg_r']:.4f}`, "
            f"saturation width `k_sat = {fb['saturation_width']}`"
        )
    lines.append(f"- **Round 3 width list**: `{gate2['round3_widths']}`")
    if gate2.get("beyond_peak_width_added"):
        lines.append(
            "  (Includes beyond-peak width because Finalist A had not saturated / turned over at `k = 256`.)"
        )

    lines.extend(["", "## Diagnostic Stops", ""])
    s1 = gate2["diagnostic_stop_1"]
    s2 = gate2["diagnostic_stop_2"]
    lines.append(
        f"- **Diagnostic Stop 1 (all curves flat, span < {s1['threshold']:.2f})**: "
        f"`{'TRIGGERED' if s1['triggered'] else 'OK'}` — {s1['reason']}"
    )
    lines.append(
        f"- **Diagnostic Stop 2 (any r / ceiling > {s2['threshold']:.2f})**: "
        f"`{'TRIGGERED' if s2['triggered'] else 'OK'}` — {s2['reason']}"
    )
    if s2["violations"]:
        lines.append("")
        lines.append("| encoder | k | subject | eeg_r | ceiling | r / ceiling |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for v in s2["violations"]:
            lines.append(
                f"| {v['encoder']} | {v['k']} | {v['subject']} | "
                f"{v['eeg_r']:.4f} | {v['ceiling']:.4f} | {v['r_over_ceiling']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## Encoder Saturation Widths & Summary",
            "",
            "| rank | encoder | family | widths | peak k | peak r/ceiling | peak raw r | sat k | span | rising @256 | notes |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in gate2["ranking"]:
        enc = row["encoder"]
        info = gate2["encoder_summaries"][enc]
        note_parts = []
        if info["capped_below_256"]:
            note_parts.append(f"capped at k<={info['max_evaluated_width']}")
        if info["still_rising_at_256"]:
            note_parts.append("still rising at k=256")
        if info["is_flat"]:
            note_parts.append("flat curve")
        note = "; ".join(note_parts)
        widths_str = ",".join(str(k) for k in info["widths"])
        lines.append(
            f"| {row['rank']} | {enc} | {row['family']} | {widths_str} | "
            f"{info['peak_width']} | {info['peak_r_over_ceiling']:.4f} | "
            f"{info['peak_mean_subject_eeg_r']:.4f} | {info['saturation_width']} | "
            f"{info['curve_span']:.4f} | {info['still_rising_at_256']} | {note} |"
        )

    lines.extend(
        [
            "",
            "## Full Width Sweep (`mean r / ceiling` and `mean raw r`)",
            "",
            "| encoder | family | k | mean raw r | mean r/ceiling | max r/ceiling | avg-EEG r |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for b in sorted(summary["blocks"], key=lambda x: (str(x["encoder"]), int(x["k"]))):
        avg_r = (
            ""
            if b.get("subject_average") is None
            else f"{float(b['subject_average']['eeg_r']):.4f}"
        )
        lines.append(
            f"| {b['encoder']} | {b['family']} | {int(b['k'])} | "
            f"{float(b['mean_subject_eeg_r']):.4f} | "
            f"{float(b['mean_r_over_ceiling']):.4f} | "
            f"{float(b['max_r_over_ceiling']):.4f} | "
            f"{avg_r} |"
        )

    lines.extend(["", "## Per-Subject Noise Ceilings", ""])
    lines.append("| subject | ceiling | source |")
    lines.append("| --- | --- | --- |")
    for subject, info in summary.get("ceilings", {}).items():
        lines.append(
            f"| {subject} | {float(info['ceiling']):.4f} | {info.get('source', '')} |"
        )

    lines.extend(
        [
            "",
            "## Per-Subject Breakdown at Peak Width (`r / ceiling`)",
            "",
        ]
    )
    subjects = list(summary.get("loaded_subjects", []))
    header = "| encoder | peak k | " + " | ".join(subjects) + " | mean |"
    sep = "| --- | --- | " + " | ".join(["---"] * len(subjects)) + " | --- |"
    lines.extend([header, sep])
    blocks_by_key = {(str(b["encoder"]), int(b["k"])): b for b in summary["blocks"]}
    for row in gate2["ranking"]:
        enc = row["encoder"]
        pk = int(row["peak_width"])
        blk = blocks_by_key.get((enc, pk))
        if blk is None:
            continue
        cells = [
            f"{float(blk['per_subject'][s]['r_over_ceiling']):.4f}"
            if s in blk["per_subject"]
            else ""
            for s in subjects
        ]
        lines.append(
            f"| {enc} | {pk} | " + " | ".join(cells) + f" | {float(blk['mean_r_over_ceiling']):.4f} |"
        )

    return "\n".join(lines) + "\n"
