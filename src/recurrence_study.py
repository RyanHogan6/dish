"""Dish recurrence study: weaker synapses vs the winning k=64 input.

Holds the established dinov3_vits16 site_pulse_transform 8x8 input at
pulse_amplitude 36.0 and sweeps recurrent connection strength, including the
current default (scale 1.0) and weaker settings, with connections_off as the
control. Scores 10-subject mean EEG r and, on the same train spikes, the
10-way THINGS-EEG2 category accuracy.

PCA, scalers, and EEG / category readouts are fit on training photographs
only. Official test photographs never enter those fits.
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from src.checkpoint import CheckpointStore, atomic_write_json, atomic_write_text
from src.data.things_eeg2 import ImageRecord
from src.fast_ridge import EEGTargetSet, resolve_device, score_feature_matrix_targets
from src.round3a import (
    PADS_K64,
    _atomic_save_npy,
    _build_eeg_targets,
    _wrap_on_checkpoint,
    build_finalist_pulses,
    make_dish_config,
    simulate_dish_binned,
)

CHANCE_TOP1 = 0.10
ENCODER_NAME = "dinov3_vits16"
PULSE_MODE = "site_pulse_transform"
CONDITION_OFF = "connections_off"
DEFAULT_STRENGTHS: tuple[dict[str, Any], ...] = (
    {
        "key": "scale_1.00",
        "recurrent": True,
        "recurrent_scale": 1.0,
        "label": "connections_on default",
    },
    {
        "key": "scale_0.50",
        "recurrent": True,
        "recurrent_scale": 0.5,
        "label": "weaker recurrence 0.50",
    },
    {
        "key": "scale_0.25",
        "recurrent": True,
        "recurrent_scale": 0.25,
        "label": "weaker recurrence 0.25",
    },
    {
        "key": CONDITION_OFF,
        "recurrent": False,
        "recurrent_scale": 0.0,
        "label": "connections_off control",
    },
)


def concept_display_name(concept: str) -> str:
    text = str(concept)
    if "_" in text:
        return text.split("_", 1)[-1]
    return text


def group_indices_by_concept(records: Sequence[ImageRecord]) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for record in records:
        grouped[str(record.concept)].append(int(record.index))
    return {concept: indices for concept, indices in grouped.items()}


def select_category_panels(
    records: Sequence[ImageRecord],
    *,
    n_panels: int = 5,
    n_concepts_per_panel: int = 10,
    photos_per_concept: int = 10,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Deterministically pick disjoint 10-concept panels from training photos."""
    grouped = group_indices_by_concept(records)
    eligible = sorted(
        concept
        for concept, indices in grouped.items()
        if len(indices) == int(photos_per_concept)
    )
    needed = int(n_panels) * int(n_concepts_per_panel)
    if len(eligible) < needed:
        raise ValueError(
            f"Need {needed} concepts with {photos_per_concept} photos, found {len(eligible)}"
        )
    rng = np.random.default_rng(int(seed))
    chosen = [eligible[i] for i in rng.choice(len(eligible), size=needed, replace=False)]
    panels: list[dict[str, Any]] = []
    for panel_id in range(int(n_panels)):
        concepts = chosen[
            panel_id * int(n_concepts_per_panel) : (panel_id + 1) * int(n_concepts_per_panel)
        ]
        photo_indices: list[int] = []
        labels: list[int] = []
        categories: list[str] = []
        for class_id, concept in enumerate(concepts):
            indices = list(grouped[concept])
            photo_indices.extend(indices)
            labels.extend([class_id] * len(indices))
            categories.append(concept_display_name(concept))
        panels.append(
            {
                "panel_id": int(panel_id),
                "concepts": list(concepts),
                "categories": categories,
                "photo_indices": np.asarray(photo_indices, dtype=np.int64),
                "labels": np.asarray(labels, dtype=np.int64),
            }
        )
    return panels


def stratified_photo_split(
    labels: np.ndarray,
    *,
    n_train_per_class: int = 7,
    n_test_per_class: int = 3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    train_local: list[int] = []
    test_local: list[int] = []
    for class_id in np.unique(y):
        class_idx = np.flatnonzero(y == class_id)
        expected = int(n_train_per_class) + int(n_test_per_class)
        if class_idx.size != expected:
            raise ValueError(
                f"Class {int(class_id)} has {class_idx.size} photos; expected {expected}"
            )
        order = rng.permutation(class_idx)
        train_local.extend(int(i) for i in order[: int(n_train_per_class)])
        test_local.extend(int(i) for i in order[int(n_train_per_class) :])
    train_arr = np.asarray(sorted(train_local), dtype=np.int64)
    test_arr = np.asarray(sorted(test_local), dtype=np.int64)
    if set(train_arr.tolist()) & set(test_arr.tolist()):
        raise RuntimeError("Train/test photo split leaked overlapping indices")
    return train_arr, test_arr


def _one_hot(labels: np.ndarray, n_classes: int) -> np.ndarray:
    y = np.asarray(labels, dtype=np.int64)
    out = np.zeros((y.shape[0], int(n_classes)), dtype=np.float64)
    out[np.arange(y.shape[0]), y] = 1.0
    return out


def ridge_predict_labels(
    train_x: np.ndarray,
    train_y: np.ndarray,
    eval_x: np.ndarray,
    alpha: float,
) -> np.ndarray:
    x_train = np.asarray(train_x, dtype=np.float64)
    x_eval = np.asarray(eval_x, dtype=np.float64)
    y_train = np.asarray(train_y, dtype=np.int64)
    n_classes = int(y_train.max()) + 1
    targets = _one_hot(y_train, n_classes)
    x_mean = x_train.mean(axis=0, keepdims=True)
    xc = x_train - x_mean
    yc = targets - targets.mean(axis=0, keepdims=True)
    n_samples, n_features = xc.shape
    if n_features <= n_samples:
        gram = xc.T @ xc
        gram.flat[:: n_features + 1] += float(alpha)
        weights = np.linalg.solve(gram, xc.T @ yc)
    else:
        gram = xc @ xc.T
        gram.flat[:: n_samples + 1] += float(alpha)
        weights = xc.T @ np.linalg.solve(gram, yc)
    intercept = targets.mean(axis=0) - x_mean.ravel() @ weights
    scores = (x_eval @ weights) + intercept
    return np.argmax(scores, axis=1).astype(np.int64)


def choose_ridge_alpha_train_only(
    train_x: np.ndarray,
    train_y: np.ndarray,
    alpha_grid: Sequence[float],
    *,
    default_alpha: float = 100.0,
    n_splits: int = 5,
    seed: int = 0,
) -> tuple[float, float]:
    x = np.asarray(train_x, dtype=np.float64)
    y = np.asarray(train_y, dtype=np.int64)
    alphas = [float(a) for a in alpha_grid]
    if not alphas:
        raise ValueError("alpha_grid must be non-empty")
    _, counts = np.unique(y, return_counts=True)
    max_splits = int(counts.min()) if counts.size else 0
    splits = min(int(n_splits), max_splits)
    if splits < 2:
        return float(default_alpha), float("nan")

    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=int(seed))
    best_alpha = float(default_alpha)
    best_score = -1.0
    for alpha in alphas:
        fold_scores: list[float] = []
        for fit_idx, val_idx in cv.split(x, y):
            pred = ridge_predict_labels(x[fit_idx], y[fit_idx], x[val_idx], alpha)
            fold_scores.append(float(accuracy_score(y[val_idx], pred)))
        score = float(np.mean(fold_scores))
        if score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12 and alpha < best_alpha
        ):
            best_score = score
            best_alpha = float(alpha)
    return best_alpha, best_score


def score_category_readout(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    alpha_grid: Sequence[float],
    *,
    default_alpha: float = 100.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit a ridge classifier on panel training photos only."""
    alpha, cv_acc = choose_ridge_alpha_train_only(
        train_x,
        train_y,
        alpha_grid,
        default_alpha=default_alpha,
        seed=seed,
    )
    pred = ridge_predict_labels(train_x, train_y, test_x, alpha)
    acc = float(accuracy_score(test_y, pred))
    return {
        "alpha": float(alpha),
        "cv_accuracy": None if not np.isfinite(cv_acc) else float(cv_acc),
        "top1_accuracy": acc,
        "macro_f1": float(f1_score(test_y, pred, average="macro", zero_division=0)),
        "n_train": int(len(train_y)),
        "n_test": int(len(test_y)),
        "chance_top1": CHANCE_TOP1,
        "delta_above_chance": float(acc - CHANCE_TOP1),
        "fit_split": "train",
        "n_samples_fit": int(len(train_y)),
    }


def planned_strengths(study_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    raw = study_cfg.get("strengths")
    if not raw:
        return [dict(item) for item in DEFAULT_STRENGTHS]
    out: list[dict[str, Any]] = []
    for item in raw:
        key = str(item["key"])
        recurrent = bool(item.get("recurrent", key != CONDITION_OFF))
        scale = float(item.get("recurrent_scale", 0.0 if not recurrent else 1.0))
        out.append(
            {
                "key": key,
                "recurrent": recurrent,
                "recurrent_scale": scale,
                "label": str(item.get("label", key)),
            }
        )
    keys = [row["key"] for row in out]
    if CONDITION_OFF not in keys:
        raise ValueError("strengths must include connections_off as the control")
    if not any(row["recurrent"] and abs(row["recurrent_scale"] - 1.0) < 1e-12 for row in out):
        raise ValueError("strengths must include the current default recurrent_scale=1.0")
    if not any(row["recurrent"] and row["recurrent_scale"] < 1.0 for row in out):
        raise ValueError("strengths must include a weaker recurrent_scale < 1.0")
    return out


def make_scaled_dish_config(
    base_config: dict[str, Any],
    *,
    wiring_seed: int,
    noise_seed: int,
    pulse_amplitude: float,
    recurrent: bool,
    recurrent_scale: float,
) -> dict[str, Any]:
    cfg = make_dish_config(
        base_config,
        wiring_seed=wiring_seed,
        noise_seed=noise_seed,
        pulse_amplitude=pulse_amplitude,
        recurrent=recurrent,
    )
    cfg["dish"]["recurrent_scale"] = float(recurrent_scale if recurrent else 0.0)
    return cfg


def resolve_reuse_spike_paths(
    strength: dict[str, Any],
    wiring_seed: int,
    noise_seed: int,
    *,
    spike_dir: Path,
    round1_spikes_dir: Path | None,
    round3a_spikes_dir: Path | None,
    reuse_default_k64_spikes: bool,
) -> tuple[Path, Path, str]:
    w = int(wiring_seed)
    n = int(noise_seed)
    key = str(strength["key"])
    local_train = spike_dir / f"{key}_w{w}_n{n}_train.npy"
    local_test = spike_dir / f"{key}_w{w}_n{n}_test.npy"
    if local_train.is_file() and local_test.is_file():
        return local_train, local_test, "recurrence_cache"

    is_default_on = bool(strength["recurrent"]) and abs(float(strength["recurrent_scale"]) - 1.0) < 1e-12
    is_off = not bool(strength["recurrent"])
    if reuse_default_k64_spikes and (is_default_on or is_off):
        mode = "connections_on" if is_default_on else "connections_off"
        if round3a_spikes_dir is not None:
            stem = f"dinov3_vits16_k64_{mode}_w{w}_n{n}"
            tr = round3a_spikes_dir / f"{stem}_train.npy"
            te = round3a_spikes_dir / f"{stem}_test.npy"
            if tr.is_file() and te.is_file():
                return tr, te, "round3a_cache"
        if round1_spikes_dir is not None:
            stem = f"full_{mode}_dino_w{w}_n{n}"
            tr = round1_spikes_dir / f"{stem}_train.npy"
            te = round1_spikes_dir / f"{stem}_test.npy"
            if tr.is_file() and te.is_file():
                return tr, te, "round1_cache"
    return local_train, local_test, "simulate"


def _mean(values: Sequence[float | None]) -> float | None:
    valid = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not valid:
        return None
    return float(np.mean(valid))


def _safe_ratio(num: float | None, denom: float | None) -> float | None:
    if num is None or denom is None or not np.isfinite(denom) or abs(float(denom)) <= 1e-12:
        return None
    return float(num) / float(denom)


def _fmt(val: float | None, digits: int = 4) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"{val:.{digits}f}"


def _fmt_pct(val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"{100.0 * val:.1f}%"


def summarize_strength(
    strength: dict[str, Any],
    dish_rows: Sequence[dict[str, Any]],
    no_dish: dict[str, dict[str, float]],
    loaded_subjects: Sequence[str],
    ceilings: dict[str, dict[str, Any]],
    category_rows: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    per_subject: dict[str, Any] = {}
    for subject in loaded_subjects:
        scores = [float(row["targets"][subject]["eeg_r"]) for row in dish_rows]
        ceiling = None
        entry = ceilings.get(subject)
        if isinstance(entry, dict) and "ceiling" in entry:
            ceiling = float(entry["ceiling"])
        mean_r = _mean(scores)
        no_dish_r = float(no_dish[subject]["eeg_r"])
        per_subject[subject] = {
            "eeg_r": mean_r,
            "kept_fraction": _safe_ratio(mean_r, no_dish_r),
            "over_ceiling": _safe_ratio(mean_r, ceiling),
            "n_runs": len(scores),
        }
    mean_r = _mean([per_subject[s]["eeg_r"] for s in loaded_subjects])
    no_dish_mean = _mean([float(no_dish[s]["eeg_r"]) for s in loaded_subjects])
    cat_acc = None
    if category_rows:
        cat_acc = _mean([float(row["top1_accuracy"]) for row in category_rows])
    return {
        "key": strength["key"],
        "label": strength["label"],
        "recurrent": bool(strength["recurrent"]),
        "recurrent_scale": float(strength["recurrent_scale"]),
        "mean_eeg_r": mean_r,
        "no_dish_mean_eeg_r": no_dish_mean,
        "kept_fraction": _safe_ratio(mean_r, no_dish_mean),
        "average_eeg_r": _mean(
            [float(row["targets"]["average"]["eeg_r"]) for row in dish_rows]
        ),
        "train_firing_rate": _mean([float(row["train_firing_rate"]) for row in dish_rows]),
        "test_firing_rate": _mean([float(row["test_firing_rate"]) for row in dish_rows]),
        "category_top1": cat_acc,
        "per_subject": per_subject,
        "n_runs": len(dish_rows),
    }


def render_recurrence_markdown(summary: dict[str, Any]) -> str:
    strengths = summary.get("strengths") or {}
    order = [row["key"] for row in summary.get("strength_plan") or []]
    off = strengths.get(CONDITION_OFF) or {}
    lines = [
        "# Dish recurrence study",
        "",
        "Software simulation of a 256-neuron Izhikevich sheet. Not living tissue.",
        "",
        f"- Status: **{summary.get('status', 'unknown')}**",
        f"- Winning input held fixed: `{summary.get('encoder')}` + `{summary.get('pulse_mode')}` "
        f"`{summary.get('n_sites')}×{summary.get('n_frames')}` at amp `{summary.get('pulse_amplitude')}`",
        f"- Why this input: {summary.get('input_choice_reason')}",
        f"- Pads: `{summary.get('stim_pad_indices')}`",
        f"- Seed grid: `{len(summary.get('wiring_seeds') or [])}` wirings × "
        f"`{len(summary.get('noise_seeds') or [])}` noise seeds",
        f"- Subjects: `{', '.join(summary.get('loaded_subjects') or [])}`",
        f"- EEG window: `{summary.get('window_ms')}` ms",
        f"- Units: `{summary.get('completed_units')}/{summary.get('total_units')}`",
        f"- Elapsed: `{_fmt(summary.get('seconds'), 1)} s` | estimated A10 cost "
        f"`${_fmt(summary.get('gpu_cost_usd'), 3)}`",
        "",
        "PCA, scalers, and EEG / category readouts were fit on training photographs only.",
        "",
        "## Condition table (10-subject mean EEG r)",
        "",
        "| condition | recurrent | scale | fire (train) | no-dish r | mean EEG r | kept | vs off Δr | category top-1 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    off_r = off.get("mean_eeg_r")
    no_dish_r = summary.get("no_dish_mean_eeg_r")
    for key in order:
        row = strengths.get(key) or {}
        delta = None
        if row.get("mean_eeg_r") is not None and off_r is not None:
            delta = float(row["mean_eeg_r"]) - float(off_r)
        lines.append(
            f"| `{key}` | {row.get('recurrent')} | {_fmt(row.get('recurrent_scale'), 2)} | "
            f"{_fmt(row.get('train_firing_rate'), 3)} | {_fmt(no_dish_r)} | "
            f"{_fmt(row.get('mean_eeg_r'))} | {_fmt_pct(row.get('kept_fraction'))} | "
            f"{_fmt(delta)} | {_fmt_pct(row.get('category_top1'))} |"
        )
    lines.extend(
        [
            "",
            "## Question",
            "",
            "Does weaker recurrence let the winning input keep more EEG signal than the current default, relative to connections_off?",
            "",
        ]
    )
    default = strengths.get("scale_1.00") or {}
    weaker_keys = [
        key
        for key in order
        if key not in {CONDITION_OFF, "scale_1.00"}
    ]
    if default.get("mean_eeg_r") is not None and off_r is not None:
        lines.append(
            f"- Default on vs off: `{_fmt(default.get('mean_eeg_r'))}` vs `{_fmt(off_r)}` "
            f"(Δ `{_fmt(float(default['mean_eeg_r']) - float(off_r))}`)"
        )
    for key in weaker_keys:
        row = strengths.get(key) or {}
        if row.get("mean_eeg_r") is None or default.get("mean_eeg_r") is None:
            continue
        lines.append(
            f"- `{key}` vs default on: `{_fmt(row.get('mean_eeg_r'))}` vs "
            f"`{_fmt(default.get('mean_eeg_r'))}` "
            f"(Δ `{_fmt(float(row['mean_eeg_r']) - float(default['mean_eeg_r']))}`)"
        )
    lines.append("")
    return "\n".join(lines)


def run_recurrence_study_experiment(
    *,
    config: dict[str, Any],
    train_maps: np.ndarray,
    test_maps: np.ndarray,
    train_images: Sequence[ImageRecord],
    loaded_subjects: list[str],
    excluded_subjects: list[str],
    train_windows: dict[str, np.ndarray],
    test_windows: dict[str, np.ndarray],
    ceilings_resolved: dict[str, dict[str, Any]],
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    results_dir: Path,
    round1_spikes_dir: Path | None = None,
    round3a_spikes_dir: Path | None = None,
    device: str = "auto",
    on_checkpoint: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    started = time.time()
    resolved_device = resolve_device(device)
    study = dict(config["recurrence_study"])
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    spike_dir = results_dir / "recurrence_spikes"
    spike_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = results_dir / "recurrence_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    progress_path = results_dir / "recurrence_progress.md"
    summary_path = results_dir / "recurrence_study.json"
    report_path = results_dir / "RECURRENCE.md"

    alpha_grid = [float(a) for a in config["ridge"]["alpha_grid"]]
    default_alpha = float(config["ridge"]["alpha"])
    wiring_seeds = [int(v) for v in study.get("wiring_seeds", [0, 1, 2, 3, 4])]
    noise_seeds = [int(v) for v in study.get("noise_seeds", [11, 22, 33])]
    record_mode = str(study.get("record_mode", "both"))
    pulse_amplitude = float(study.get("pulse_amplitude", 36.0))
    n_sites = int(study.get("n_sites", 8))
    n_frames = int(study.get("n_frames", 8))
    pads = [int(p) for p in study.get("stim_pad_indices", list(PADS_K64))]
    reuse_default = bool(study.get("reuse_default_k64_spikes", True))
    score_category = bool(study.get("score_category", True))
    a10_usd_per_sec = float(config.get("adapter", {}).get("a10_usd_per_sec", 0.000275))
    strengths = planned_strengths(study)
    n_seed_pairs = len(wiring_seeds) * len(noise_seeds)
    category_cfg = dict(study.get("category") or {})
    n_panels = int(category_cfg.get("n_panels", 5))
    n_concepts = int(category_cfg.get("n_concepts_per_panel", 10))
    photos_per_concept = int(category_cfg.get("photos_per_concept", 10))
    n_train_photos = int(category_cfg.get("n_train_photos_per_concept", 7))
    n_test_photos = int(category_cfg.get("n_test_photos_per_concept", 3))
    panel_seed = int(category_cfg.get("panel_seed", config.get("seed", 0)))
    split_seed = int(category_cfg.get("split_seed", 0))

    panels: list[dict[str, Any]] = []
    if score_category:
        panels = select_category_panels(
            train_images,
            n_panels=n_panels,
            n_concepts_per_panel=n_concepts,
            photos_per_concept=photos_per_concept,
            seed=panel_seed,
        )
        for panel in panels:
            train_local, test_local = stratified_photo_split(
                panel["labels"],
                n_train_per_class=n_train_photos,
                n_test_per_class=n_test_photos,
                seed=split_seed + int(panel["panel_id"]),
            )
            panel["train_local"] = train_local
            panel["test_local"] = test_local
            panel["train_indices"] = panel["photo_indices"][train_local]
            panel["test_indices"] = panel["photo_indices"][test_local]
            panel["train_labels"] = panel["labels"][train_local]
            panel["test_labels"] = panel["labels"][test_local]

    total_units = 1 + len(strengths) * n_seed_pairs
    if score_category:
        total_units += n_panels + len(strengths) * n_seed_pairs * n_panels
    adapted_cb = _wrap_on_checkpoint(on_checkpoint)
    checkpoint_store = CheckpointStore(
        ckpt_dir,
        progress_path=progress_path,
        title="Dish recurrence study progress",
        total_units=total_units,
        on_checkpoint=adapted_cb,
        metadata={
            "device": resolved_device,
            "encoder": ENCODER_NAME,
            "pulse_mode": PULSE_MODE,
            "n_subjects": len(loaded_subjects),
            "n_seed_pairs": n_seed_pairs,
        },
    )

    train_p, test_p, pulse_meta = build_finalist_pulses(
        ENCODER_NAME,
        train_maps,
        test_maps,
        k=n_sites * n_frames,
        config=config,
        pulse_mode=PULSE_MODE,
        n_frames=n_frames,
        n_sites=n_sites,
    )
    if pulse_meta["fit_split"] != "train":
        raise RuntimeError("Pulse PCA/scaler must be fit on training photographs only")

    fit_idx_arr = np.asarray(fit_idx, dtype=np.int64)
    val_idx_arr = np.asarray(val_idx, dtype=np.int64)
    all_targets = _build_eeg_targets(loaded_subjects, train_windows, test_windows)

    no_dish_key = "no_dish_site_pulse"
    cached_nd = checkpoint_store.load(no_dish_key)
    if cached_nd is None:
        train_x = train_p.reshape(len(train_p), -1).astype(np.float32)
        test_x = test_p.reshape(len(test_p), -1).astype(np.float32)
        cached_nd = score_feature_matrix_targets(
            train_x,
            test_x,
            all_targets,
            fit_idx_arr,
            val_idx_arr,
            alpha_grid,
            default_alpha=default_alpha,
            device=resolved_device,
        )
        mean_r = float(np.mean([cached_nd[s]["eeg_r"] for s in loaded_subjects]))
        checkpoint_store.save(
            no_dish_key,
            cached_nd,
            progress_summary=f"no_dish mean_r={mean_r:.4f}",
        )
    elif not checkpoint_store.is_recorded(no_dish_key):
        checkpoint_store.mark_resumed(no_dish_key, progress_summary="no_dish resumed")
    no_dish = cached_nd

    no_dish_category: list[dict[str, Any]] = []
    if score_category:
        train_flat = train_p.reshape(len(train_p), -1).astype(np.float32)
        for panel in panels:
            ckpt_key = f"no_dish_category_p{panel['panel_id']}"
            cached = checkpoint_store.load(ckpt_key)
            if cached is None:
                scored = score_category_readout(
                    train_flat[panel["train_indices"]],
                    panel["train_labels"],
                    train_flat[panel["test_indices"]],
                    panel["test_labels"],
                    alpha_grid,
                    default_alpha=default_alpha,
                    seed=split_seed + int(panel["panel_id"]),
                )
                scored["panel_id"] = int(panel["panel_id"])
                checkpoint_store.save(
                    ckpt_key,
                    scored,
                    progress_summary=f"no_dish cat p{panel['panel_id']} acc={scored['top1_accuracy']:.3f}",
                )
                cached = scored
            elif not checkpoint_store.is_recorded(ckpt_key):
                checkpoint_store.mark_resumed(ckpt_key)
            no_dish_category.append(cached)

    dish_store: dict[str, list[dict[str, Any]]] = {row["key"]: [] for row in strengths}
    category_store: dict[str, list[dict[str, Any]]] = {row["key"]: [] for row in strengths}

    for strength in strengths:
        key = str(strength["key"])
        for wiring in wiring_seeds:
            for noise_seed in noise_seeds:
                ckpt_key = f"dish_{key}_w{wiring}_n{noise_seed}"
                cached = checkpoint_store.load(ckpt_key)
                if cached is not None:
                    dish_store[key].append(cached)
                    if not checkpoint_store.is_recorded(ckpt_key):
                        checkpoint_store.mark_resumed(ckpt_key)
                    train_spikes = None
                    if score_category:
                        train_path = Path(cached["train_spike_path"])
                        if train_path.is_file():
                            train_spikes = np.load(train_path)
                else:
                    train_path, test_path, cache_source = resolve_reuse_spike_paths(
                        strength,
                        wiring,
                        noise_seed,
                        spike_dir=spike_dir,
                        round1_spikes_dir=round1_spikes_dir,
                        round3a_spikes_dir=round3a_spikes_dir,
                        reuse_default_k64_spikes=reuse_default,
                    )
                    if train_path.is_file() and test_path.is_file() and cache_source != "simulate":
                        train_binned = np.load(train_path)
                        test_binned = np.load(test_path)
                        train_fire = float(train_binned.mean(dtype=np.float64))
                        test_fire = float(test_binned.mean(dtype=np.float64))
                        reused = True
                    else:
                        dcfg = make_scaled_dish_config(
                            config,
                            wiring_seed=wiring,
                            noise_seed=noise_seed,
                            pulse_amplitude=pulse_amplitude,
                            recurrent=bool(strength["recurrent"]),
                            recurrent_scale=float(strength["recurrent_scale"]),
                        )
                        train_binned, train_fire = simulate_dish_binned(
                            dcfg,
                            train_p,
                            pads,
                            record_mode=record_mode,
                            device=resolved_device,
                        )
                        test_binned, test_fire = simulate_dish_binned(
                            dcfg,
                            test_p,
                            pads,
                            record_mode=record_mode,
                            device=resolved_device,
                        )
                        _atomic_save_npy(train_path, train_binned)
                        _atomic_save_npy(test_path, test_binned)
                        reused = False
                        cache_source = "simulate"

                    train_x = train_binned.reshape(train_binned.shape[0], -1).astype(np.float32)
                    test_x = test_binned.reshape(test_binned.shape[0], -1).astype(np.float32)
                    scored = score_feature_matrix_targets(
                        train_x,
                        test_x,
                        all_targets,
                        fit_idx_arr,
                        val_idx_arr,
                        alpha_grid,
                        default_alpha=default_alpha,
                        device=resolved_device,
                    )
                    record = {
                        "strength_key": key,
                        "recurrent": bool(strength["recurrent"]),
                        "recurrent_scale": float(strength["recurrent_scale"]),
                        "wiring_seed": int(wiring),
                        "noise_seed": int(noise_seed),
                        "pulse_amplitude": float(pulse_amplitude),
                        "train_firing_rate": float(train_fire),
                        "test_firing_rate": float(test_fire),
                        "reused_spikes": bool(reused),
                        "cache_source": cache_source,
                        "train_spike_path": str(train_path),
                        "test_spike_path": str(test_path),
                        "targets": scored,
                    }
                    mean_r = float(np.mean([scored[s]["eeg_r"] for s in loaded_subjects]))
                    checkpoint_store.save(
                        ckpt_key,
                        record,
                        progress_summary=(
                            f"{key} fire={train_fire:.3f} mean_r={mean_r:.4f}"
                        ),
                    )
                    dish_store[key].append(record)
                    train_spikes = train_binned

                if score_category:
                    if train_spikes is None:
                        train_path = Path(dish_store[key][-1]["train_spike_path"])
                        train_spikes = np.load(train_path)
                    train_flat = np.asarray(train_spikes).reshape(train_spikes.shape[0], -1).astype(
                        np.float32
                    )
                    for panel in panels:
                        cat_key = (
                            f"category_{key}_p{panel['panel_id']}_w{wiring}_n{noise_seed}"
                        )
                        cached_cat = checkpoint_store.load(cat_key)
                        if cached_cat is None:
                            scored_cat = score_category_readout(
                                train_flat[panel["train_indices"]],
                                panel["train_labels"],
                                train_flat[panel["test_indices"]],
                                panel["test_labels"],
                                alpha_grid,
                                default_alpha=default_alpha,
                                seed=split_seed + int(panel["panel_id"]),
                            )
                            scored_cat.update(
                                {
                                    "strength_key": key,
                                    "panel_id": int(panel["panel_id"]),
                                    "wiring_seed": int(wiring),
                                    "noise_seed": int(noise_seed),
                                }
                            )
                            checkpoint_store.save(
                                cat_key,
                                scored_cat,
                                progress_summary=(
                                    f"{key} p{panel['panel_id']} acc={scored_cat['top1_accuracy']:.3f}"
                                ),
                            )
                            cached_cat = scored_cat
                        elif not checkpoint_store.is_recorded(cat_key):
                            checkpoint_store.mark_resumed(cat_key)
                        category_store[key].append(cached_cat)
                    del train_spikes

    strength_summaries = {
        row["key"]: summarize_strength(
            row,
            dish_store[row["key"]],
            no_dish,
            loaded_subjects,
            ceilings_resolved,
            category_store[row["key"]] if score_category else None,
        )
        for row in strengths
    }
    elapsed = time.time() - started
    no_dish_mean = _mean([float(no_dish[s]["eeg_r"]) for s in loaded_subjects])
    payload = {
        "experiment": "recurrence_study",
        "status": "completed",
        "device": resolved_device,
        "encoder": ENCODER_NAME,
        "pulse_mode": PULSE_MODE,
        "n_sites": n_sites,
        "n_frames": n_frames,
        "k": n_sites * n_frames,
        "pulse_amplitude": pulse_amplitude,
        "stim_pad_indices": pads,
        "input_choice_reason": str(
            study.get(
                "input_choice_reason",
                "pca_spectrum 8x8 with crosstalk-aware pads is not on origin/main; "
                "using the established site_pulse_transform 8x8 amp 36 baseline.",
            )
        ),
        "pulse_transform": pulse_meta,
        "window_ms": [
            float(config["eeg"]["window_start_ms"]),
            float(config["eeg"]["window_end_ms"]),
        ],
        "wiring_seeds": wiring_seeds,
        "noise_seeds": noise_seeds,
        "record_mode": record_mode,
        "loaded_subjects": list(loaded_subjects),
        "excluded_subjects": list(excluded_subjects),
        "ceilings": ceilings_resolved,
        "strength_plan": strengths,
        "no_dish": no_dish,
        "no_dish_mean_eeg_r": no_dish_mean,
        "no_dish_category_top1": _mean(
            [float(row["top1_accuracy"]) for row in no_dish_category]
        )
        if no_dish_category
        else None,
        "strengths": strength_summaries,
        "category_enabled": score_category,
        "category_fit_split": "panel_train_photos_only",
        "fit_split": "train",
        "completed_units": len(checkpoint_store._completed_keys),
        "total_units": total_units,
        "seconds": elapsed,
        "gpu_cost_usd": elapsed * a10_usd_per_sec,
        "a10_usd_per_sec": a10_usd_per_sec,
    }
    atomic_write_json(summary_path, payload)
    atomic_write_text(report_path, render_recurrence_markdown(payload))
    checkpoint_store.write_progress(status="completed")
    return payload
