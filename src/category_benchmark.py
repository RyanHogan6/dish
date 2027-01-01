"""Cortical Labs-style 10-way object-category recognition on THINGS-EEG2 photos.

Asks whether a linear/ridge readout from simulated-dish spikes can tell that
photos of the same object concept belong together, mirroring the "all the 6s
look like 6s" demo on real natural photographs rather than digits.

Compares three k=64 pulse encodings:
  1. pixel_pca + pca_minmax          (naive pixel-to-electrode encoding)
  2. dinov3_vits16 + pca_minmax      (DINOv3 with flat pulse packaging)
  3. dinov3_vits16 + site_pulse_transform  (DINOv3 with spatial site pulses)

PCA, min-max scalers, SitePulseTransform, ridge alpha selection, and
classifiers are fit strictly on each panel's training photos. Held-out test
photos never enter those fits.
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestCentroid

from src.checkpoint import CheckpointStore, atomic_write_json, atomic_write_text
from src.data.things_eeg2 import ImageRecord
from src.round3a import (
    PADS_K64,
    RECURRENCE_MODES,
    _atomic_save_npy,
    _wrap_on_checkpoint,
    build_finalist_pulses,
    make_dish_config,
    simulate_dish_binned,
)
from src.fast_ridge import resolve_device
from src.stimulus import fit_image_transform

CHANCE_TOP1 = 0.10
CONDITION_PIXEL_PCA = "pixel_pca_pca_k64"
CONDITION_DINO_PCA = "dinov3_vits16_pca_k64"
CONDITION_DINO_SITE = "dinov3_vits16_site_k64"
DEFAULT_CONDITIONS: tuple[str, ...] = (
    CONDITION_PIXEL_PCA,
    CONDITION_DINO_PCA,
    CONDITION_DINO_SITE,
)
READOUT_MODES: tuple[str, ...] = ("no_dish", "connections_on", "connections_off")


def concept_display_name(concept: str) -> str:
    """THINGS folder names look like '00012_dog'; return the readable suffix."""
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
    """Deterministically pick disjoint 10-concept panels from THINGS-EEG2 train photos."""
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
    """Split each class into train/test photos. Indices are local to the panel."""
    y = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    train_local: list[int] = []
    test_local: list[int] = []
    for class_id in np.unique(y):
        class_idx = np.flatnonzero(y == class_id)
        if class_idx.size != int(n_train_per_class) + int(n_test_per_class):
            raise ValueError(
                f"Class {int(class_id)} has {class_idx.size} photos; expected "
                f"{int(n_train_per_class) + int(n_test_per_class)}"
            )
        order = rng.permutation(class_idx)
        train_local.extend(int(i) for i in order[: int(n_train_per_class)])
        test_local.extend(int(i) for i in order[int(n_train_per_class) :])
    train_arr = np.asarray(sorted(train_local), dtype=np.int64)
    test_arr = np.asarray(sorted(test_local), dtype=np.int64)
    if set(train_arr.tolist()) & set(test_arr.tolist()):
        raise RuntimeError("Train/test photo split leaked overlapping indices")
    return train_arr, test_arr


def fit_panel_pulses(
    condition_key: str,
    spec: dict[str, Any],
    train_raw: np.ndarray,
    test_raw: np.ndarray,
    *,
    k: int,
    n_frames: int,
    n_sites: int,
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit pulse transforms on panel training photos only and transform both splits."""
    pulse_mode = str(spec["pulse_mode"])
    encoder_name = str(spec["encoder"])
    kind = str(spec["kind"])

    if kind == "pixel_pca" or pulse_mode == "pca_minmax":
        train_arr = np.asarray(train_raw, dtype=np.float32)
        test_arr = np.asarray(test_raw, dtype=np.float32)
        if train_arr.ndim > 2:
            train_arr = train_arr.reshape(train_arr.shape[0], -1)
        if test_arr.ndim > 2:
            test_arr = test_arr.reshape(test_arr.shape[0], -1)
        transform = fit_image_transform(
            train_arr,
            pca_dim=int(k),
            scale_min=float(config["image_features"]["scale_min"]),
            scale_max=float(config["image_features"]["scale_max"]),
            seed=int(config["seed"]),
        )
        train_p = transform.transform(train_arr).reshape(
            train_arr.shape[0], int(n_frames), int(n_sites)
        ).astype(np.float32)
        test_p = transform.transform(test_arr).reshape(
            test_arr.shape[0], int(n_frames), int(n_sites)
        ).astype(np.float32)
        meta = {
            "condition_key": condition_key,
            "encoder": encoder_name,
            "transform_kind": "pca_minmax",
            "k": int(k),
            "n_frames": int(n_frames),
            "n_sites": int(n_sites),
            "n_samples_fit": int(transform.n_samples_fit_),
            "fit_split": str(transform.fit_split_),
        }
        return train_p, test_p, meta

    if pulse_mode == "site_pulse_transform":
        train_p, test_p, meta = build_finalist_pulses(
            encoder_name,
            train_raw,
            test_raw,
            k=int(k),
            config=config,
            pulse_mode="site_pulse_transform",
            n_frames=int(n_frames),
            n_sites=int(n_sites),
        )
        meta = dict(meta)
        meta["condition_key"] = condition_key
        return train_p, test_p, meta

    raise ValueError(f"Unknown pulse packaging for {condition_key}: {pulse_mode}")


def _one_hot(labels: np.ndarray, n_classes: int) -> np.ndarray:
    y = np.asarray(labels, dtype=np.int64)
    out = np.zeros((y.shape[0], int(n_classes)), dtype=np.float64)
    out[np.arange(y.shape[0]), y] = 1.0
    return out


def _ridge_predict_labels(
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
    """Pick ridge alpha by stratified CV on training photos only."""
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
            pred = _ridge_predict_labels(x[fit_idx], y[fit_idx], x[val_idx], alpha)
            fold_scores.append(float(accuracy_score(y[val_idx], pred)))
        score = float(np.mean(fold_scores))
        if score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12 and alpha < best_alpha
        ):
            best_score = score
            best_alpha = float(alpha)
    return best_alpha, best_score


def nearest_centroid_accuracy(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
) -> float:
    model = NearestCentroid()
    model.fit(np.asarray(train_x, dtype=np.float64), np.asarray(train_y, dtype=np.int64))
    pred = model.predict(np.asarray(test_x, dtype=np.float64))
    return float(accuracy_score(test_y, pred))


def spike_silhouette(features: np.ndarray, labels: np.ndarray) -> float | None:
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if x.shape[0] < 3 or np.unique(y).size < 2:
        return None
    if np.allclose(x, x[0]):
        return None
    try:
        return float(silhouette_score(x, y, metric="euclidean"))
    except ValueError:
        return None


def per_category_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    categories: Sequence[str],
) -> list[dict[str, Any]]:
    truth = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    rows: list[dict[str, Any]] = []
    for class_id, name in enumerate(categories):
        mask = truth == class_id
        n = int(mask.sum())
        acc = float(accuracy_score(truth[mask], pred[mask])) if n else None
        rows.append(
            {
                "class_id": int(class_id),
                "category": str(name),
                "n_test": n,
                "accuracy": acc,
            }
        )
    return rows


def score_readout(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    categories: Sequence[str],
    alpha_grid: Sequence[float],
    *,
    default_alpha: float = 100.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit a ridge classifier on train features only and score held-out photos."""
    alpha, cv_acc = choose_ridge_alpha_train_only(
        train_x,
        train_y,
        alpha_grid,
        default_alpha=default_alpha,
        seed=seed,
    )
    pred = _ridge_predict_labels(train_x, train_y, test_x, alpha)
    acc = float(accuracy_score(test_y, pred))
    macro_f1 = float(f1_score(test_y, pred, average="macro", zero_division=0))
    nc_acc = nearest_centroid_accuracy(train_x, train_y, test_x, test_y)
    combined_x = np.concatenate(
        [np.asarray(train_x, dtype=np.float64), np.asarray(test_x, dtype=np.float64)],
        axis=0,
    )
    combined_y = np.concatenate(
        [np.asarray(train_y, dtype=np.int64), np.asarray(test_y, dtype=np.int64)],
        axis=0,
    )
    return {
        "alpha": float(alpha),
        "cv_accuracy": None if not np.isfinite(cv_acc) else float(cv_acc),
        "top1_accuracy": acc,
        "macro_f1": macro_f1,
        "nearest_centroid_accuracy": nc_acc,
        "silhouette": spike_silhouette(combined_x, combined_y),
        "n_train": int(len(train_y)),
        "n_test": int(len(test_y)),
        "chance_top1": CHANCE_TOP1,
        "delta_above_chance": float(acc - CHANCE_TOP1),
        "predictions": pred.astype(int).tolist(),
        "per_category": per_category_accuracy(test_y, pred, categories),
        "fit_split": "train",
        "n_samples_fit": int(len(train_y)),
    }


def _mean_std(values: Sequence[float | None]) -> dict[str, float | None]:
    valid = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not valid:
        return {"mean": None, "std": None, "n": 0}
    arr = np.asarray(valid, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "n": int(arr.size),
    }


def _safe_ratio(num: float | None, denom: float | None) -> float | None:
    if num is None or denom is None:
        return None
    if not np.isfinite(num) or not np.isfinite(denom) or abs(float(denom)) <= 1e-12:
        return None
    return float(num) / float(denom)


def _fmt(val: float | None, digits: int = 3) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"{float(val):.{digits}f}"


def _fmt_pct(val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"{100.0 * float(val):.1f}%"


def _fmt_mean_std(stats: dict[str, Any] | None, *, pct: bool = False) -> str:
    if not stats or stats.get("mean") is None:
        return "—"
    mean = float(stats["mean"])
    std = stats.get("std")
    if pct:
        if std is None:
            return f"{100.0 * mean:.1f}%"
        return f"{100.0 * mean:.1f}% ± {100.0 * float(std):.1f}%"
    if std is None:
        return f"{mean:.3f}"
    return f"{mean:.3f} ± {float(std):.3f}"


def summarize_condition_runs(
    condition_key: str,
    spec: dict[str, Any],
    panel_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate panel × wiring metrics for one pulse condition."""
    by_mode: dict[str, list[dict[str, Any]]] = {mode: [] for mode in READOUT_MODES}
    for row in panel_rows:
        by_mode[str(row["readout_mode"])].append(row)

    summary_modes: dict[str, Any] = {}
    for mode, rows in by_mode.items():
        summary_modes[mode] = {
            "top1_accuracy": _mean_std([r["top1_accuracy"] for r in rows]),
            "macro_f1": _mean_std([r["macro_f1"] for r in rows]),
            "nearest_centroid_accuracy": _mean_std(
                [r["nearest_centroid_accuracy"] for r in rows]
            ),
            "silhouette": _mean_std([r.get("silhouette") for r in rows]),
            "delta_above_chance": _mean_std([r["delta_above_chance"] for r in rows]),
            "n_runs": len(rows),
        }

    no_dish_acc = summary_modes["no_dish"]["top1_accuracy"]["mean"]
    on_acc = summary_modes["connections_on"]["top1_accuracy"]["mean"]
    off_acc = summary_modes["connections_off"]["top1_accuracy"]["mean"]
    return {
        "condition_key": condition_key,
        "encoder": spec["encoder"],
        "family": spec.get("family"),
        "pulse_mode": spec["pulse_mode"],
        "kind": spec["kind"],
        "modes": summary_modes,
        "carry_through_retention_on": _safe_ratio(on_acc, no_dish_acc),
        "carry_through_retention_off": _safe_ratio(off_acc, no_dish_acc),
        "delta_on_minus_off": (
            None if on_acc is None or off_acc is None else float(on_acc - off_acc)
        ),
        "rows": list(panel_rows),
    }


def render_category_benchmark_markdown(summary: dict[str, Any]) -> str:
    """Render results/category_benchmark/CATEGORY_BENCHMARK.md."""
    conditions = summary.get("conditions") or {}
    panels = summary.get("panels") or []
    lines = [
        "# THINGS-EEG2 category-recognition benchmark",
        "",
        "Can a linear/ridge readout from simulated-dish spikes tell that photos of",
        "the same object concept belong together? This is the Cortical Labs",
        '"all the 6s look like 6s" question on real THINGS-EEG2 photographs.',
        "",
        f"- Status: **{summary.get('status', 'unknown')}**",
        f"- Dataset: `{summary.get('dataset', 'things-eeg2')}` training photos "
        f"(`{summary.get('n_train_images', 16540)}` photos, "
        f"`{summary.get('n_train_concepts', 1654)}` concepts × "
        f"`{summary.get('photos_per_concept', 10)}` photos)",
        f"- Task: `{summary.get('n_panels', 5)}` independent "
        f"`{summary.get('n_concepts_per_panel', 10)}`-way panels, "
        f"`{summary.get('n_train_photos_per_concept', 7)}` train / "
        f"`{summary.get('n_test_photos_per_concept', 3)}` test photos per concept",
        f"- Chance top-1: `{_fmt_pct(summary.get('chance_top1', CHANCE_TOP1))}`",
        f"- Dish: `k = {summary.get('k', 64)}`, pads `{summary.get('stim_pad_indices', list(PADS_K64))}`, "
        f"`pulse_amplitude = {float(summary.get('pulse_amplitude', 36.0)):.1f}` "
        "(main `SitePulseTransform`, default `PADS_8`)",
        f"- Seeds: wirings `{summary.get('wiring_seeds', [])}` × noise `{summary.get('noise_seeds', [])}`",
        f"- Leakage control: PCA, scalers, pulse transforms, ridge alpha, and classifiers "
        "fit on each panel's **training photos only**",
        "",
        "## 1. Encoding comparison (mean ± std across panels and wirings)",
        "",
        "| condition | encoder | packaging | no-dish top-1 | on top-1 | off top-1 | on macro-F1 | on retention | on Δ chance | on nearest-centroid | on silhouette |",
        "| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | --- | --- |",
    ]
    for key in summary.get("condition_order", list(conditions)):
        cond = conditions.get(key)
        if not cond:
            continue
        modes = cond["modes"]
        lines.append(
            f"| `{key}` | `{cond['encoder']}` | `{cond['pulse_mode']}` | "
            f"{_fmt_mean_std(modes['no_dish']['top1_accuracy'], pct=True)} | "
            f"{_fmt_mean_std(modes['connections_on']['top1_accuracy'], pct=True)} | "
            f"{_fmt_mean_std(modes['connections_off']['top1_accuracy'], pct=True)} | "
            f"{_fmt_mean_std(modes['connections_on']['macro_f1'])} | "
            f"{_fmt(cond.get('carry_through_retention_on'))} | "
            f"{_fmt_mean_std(modes['connections_on']['delta_above_chance'], pct=True)} | "
            f"{_fmt_mean_std(modes['connections_on']['nearest_centroid_accuracy'], pct=True)} | "
            f"{_fmt_mean_std(modes['connections_on']['silhouette'])} |"
        )

    lines.extend(
        [
            "",
            "## 2. Do photos of the same category cluster in dish spike space?",
            "",
            "Nearest-centroid accuracy and silhouette use the same train/test split as the ridge readout. "
            "Centroids are fit on training spikes only.",
            "",
            "| condition | no-dish NC | on NC | off NC | no-dish silhouette | on silhouette | off silhouette |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for key in summary.get("condition_order", list(conditions)):
        cond = conditions.get(key)
        if not cond:
            continue
        modes = cond["modes"]
        lines.append(
            f"| `{key}` | "
            f"{_fmt_mean_std(modes['no_dish']['nearest_centroid_accuracy'], pct=True)} | "
            f"{_fmt_mean_std(modes['connections_on']['nearest_centroid_accuracy'], pct=True)} | "
            f"{_fmt_mean_std(modes['connections_off']['nearest_centroid_accuracy'], pct=True)} | "
            f"{_fmt_mean_std(modes['no_dish']['silhouette'])} | "
            f"{_fmt_mean_std(modes['connections_on']['silhouette'])} | "
            f"{_fmt_mean_std(modes['connections_off']['silhouette'])} |"
        )

    primary = summary.get("primary_panel") or {}
    lines.extend(
        [
            "",
            "## 3. Primary panel per-category accuracy",
            "",
            f"- Panel `{primary.get('panel_id', 0)}` concepts: "
            + ", ".join(f"`{name}`" for name in primary.get("categories", [])),
            "",
            "| category | "
            + " | ".join(
                f"{key} {mode}"
                for key in summary.get("condition_order", list(conditions))
                for mode in ("no_dish", "connections_on")
            )
            + " |",
            "| --- | "
            + " | ".join(
                "---:"
                for _ in summary.get("condition_order", list(conditions))
                for _mode in ("no_dish", "connections_on")
            )
            + " |",
        ]
    )
    per_cat = primary.get("per_category") or {}
    categories = list(primary.get("categories") or [])
    for category in categories:
        cells = []
        for key in summary.get("condition_order", list(conditions)):
            for mode in ("no_dish", "connections_on"):
                stats = ((per_cat.get(key) or {}).get(mode) or {}).get(category)
                cells.append(_fmt_mean_std(stats, pct=True) if isinstance(stats, dict) else _fmt_pct(stats))
        lines.append(f"| `{category}` | " + " | ".join(cells) + " |")

    lines.extend(["", "## 4. Panels", ""])
    for panel in panels:
        names = ", ".join(panel.get("categories") or [])
        lines.append(f"- Panel `{panel.get('panel_id')}`: {names}")

    lines.extend(
        [
            "",
            "## 5. Protocol notes",
            "",
            "- Photos are real THINGS-EEG2 training images. Digits and other stand-in image sets are not used.",
            "- Official THINGS-EEG2 test concepts have one photo each, so the 10-way task uses the training split's 10 photos per concept.",
            "- Simulation is limited to the selected panel photos.",
            f"- Elapsed: `{_fmt(summary.get('seconds'), 1)} s` | estimated A10 cost `${_fmt(summary.get('gpu_cost_usd'), 4)}`",
            "",
        ]
    )
    return "\n".join(lines)


def _flatten_features(array: np.ndarray) -> np.ndarray:
    arr = np.asarray(array)
    return arr.reshape(arr.shape[0], -1).astype(np.float32)


def run_category_benchmark_experiment(
    *,
    config: dict[str, Any],
    records: Sequence[ImageRecord],
    feature_loader: Callable[[str], np.ndarray],
    results_dir: Path,
    device: str = "auto",
    on_checkpoint: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run the checkpointed category-recognition benchmark on selected THINGS photos."""
    started = time.time()
    resolved_device = resolve_device(device)
    cfg = dict(config["category_benchmark"])
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    spike_dir = results_dir / "spikes"
    spike_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = results_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    progress_path = results_dir / "progress.md"
    summary_path = results_dir / "category_benchmark.json"
    report_path = results_dir / "CATEGORY_BENCHMARK.md"

    n_panels = int(cfg.get("n_panels", 5))
    n_concepts = int(cfg.get("n_concepts_per_panel", 10))
    photos_per_concept = int(cfg.get("photos_per_concept", 10))
    n_train_photos = int(cfg.get("n_train_photos_per_concept", 7))
    n_test_photos = int(cfg.get("n_test_photos_per_concept", 3))
    k = int(cfg.get("k", 64))
    n_frames = int(cfg.get("n_frames", 8))
    n_sites = int(cfg.get("n_sites", 8))
    pads = [int(p) for p in cfg.get("stim_pad_indices", PADS_K64)]
    pulse_amplitude = float(cfg.get("pulse_amplitude", 36.0))
    wiring_seeds = [int(v) for v in cfg.get("wiring_seeds", [0, 1, 2])]
    noise_seeds = [int(v) for v in cfg.get("noise_seeds", [11])]
    record_mode = str(cfg.get("record_mode", "both"))
    alpha_grid = [float(a) for a in config["ridge"]["alpha_grid"]]
    default_alpha = float(config["ridge"]["alpha"])
    a10_usd_per_sec = float(config.get("adapter", {}).get("a10_usd_per_sec", 0.000275))
    conditions_cfg = dict(cfg.get("conditions") or {})
    condition_order = [key for key in DEFAULT_CONDITIONS if key in conditions_cfg]
    if not condition_order:
        condition_order = list(conditions_cfg)

    panels = select_category_panels(
        records,
        n_panels=n_panels,
        n_concepts_per_panel=n_concepts,
        photos_per_concept=photos_per_concept,
        seed=int(cfg.get("panel_seed", config.get("seed", 0))),
    )
    split_seed = int(cfg.get("split_seed", 0))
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

    n_seed_pairs = len(wiring_seeds) * len(noise_seeds)
    total_units = len(condition_order) * n_panels * (1 + 2 * n_seed_pairs)
    adapted_cb = _wrap_on_checkpoint(on_checkpoint)
    checkpoint_store = CheckpointStore(
        ckpt_dir,
        progress_path=progress_path,
        title="Category-recognition benchmark progress",
        total_units=total_units,
        on_checkpoint=adapted_cb,
        metadata={
            "device": resolved_device,
            "n_panels": n_panels,
            "n_photos": int(n_panels * n_concepts * photos_per_concept),
            "conditions": ",".join(condition_order),
        },
    )

    raw_cache: dict[str, np.ndarray] = {}

    def _raw(kind_key: str) -> np.ndarray:
        if kind_key not in raw_cache:
            raw_cache[kind_key] = np.asarray(feature_loader(kind_key))
        return raw_cache[kind_key]

    condition_rows: dict[str, list[dict[str, Any]]] = {key: [] for key in condition_order}

    for condition_key in condition_order:
        spec = dict(conditions_cfg[condition_key])
        raw_all = _raw(str(spec["kind"]))
        for panel in panels:
            pulse_key = f"pulses_{condition_key}_p{panel['panel_id']}"
            cached_pulses = checkpoint_store.load(pulse_key)
            if cached_pulses is None:
                train_raw = raw_all[panel["train_indices"]]
                test_raw = raw_all[panel["test_indices"]]
                train_p, test_p, pulse_meta = fit_panel_pulses(
                    condition_key,
                    spec,
                    train_raw,
                    test_raw,
                    k=k,
                    n_frames=n_frames,
                    n_sites=n_sites,
                    config=config,
                )
                if int(pulse_meta["n_samples_fit"]) != int(len(panel["train_indices"])):
                    raise RuntimeError(
                        f"{condition_key} panel {panel['panel_id']} pulse transform "
                        f"fit on {pulse_meta['n_samples_fit']} samples, expected "
                        f"{len(panel['train_indices'])} training photos"
                    )
                cached_pulses = {
                    "train_pulses": train_p,
                    "test_pulses": test_p,
                    "meta": pulse_meta,
                }
                # Keep pulses in memory via a sidecar npy pair rather than JSON arrays.
                pulse_dir = results_dir / "pulses"
                pulse_dir.mkdir(parents=True, exist_ok=True)
                train_pulse_path = pulse_dir / f"{condition_key}_p{panel['panel_id']}_train.npy"
                test_pulse_path = pulse_dir / f"{condition_key}_p{panel['panel_id']}_test.npy"
                _atomic_save_npy(train_pulse_path, train_p)
                _atomic_save_npy(test_pulse_path, test_p)
                checkpoint_store.save(
                    pulse_key,
                    {
                        "meta": pulse_meta,
                        "train_pulse_path": str(train_pulse_path),
                        "test_pulse_path": str(test_pulse_path),
                    },
                    progress_summary=(
                        f"fit_split={pulse_meta['fit_split']} n_fit={pulse_meta['n_samples_fit']}"
                    ),
                    advance=False,
                )
            else:
                train_p = np.load(cached_pulses["train_pulse_path"])
                test_p = np.load(cached_pulses["test_pulse_path"])
                pulse_meta = cached_pulses["meta"]
                if not checkpoint_store.is_recorded(pulse_key):
                    checkpoint_store.mark_resumed(
                        pulse_key,
                        progress_summary=(
                            f"fit_split={pulse_meta['fit_split']} n_fit={pulse_meta['n_samples_fit']}"
                        ),
                        advance=False,
                    )

            no_dish_key = f"no_dish_{condition_key}_p{panel['panel_id']}"
            cached_nd = checkpoint_store.load(no_dish_key)
            if cached_nd is None:
                scored = score_readout(
                    _flatten_features(train_p),
                    panel["train_labels"],
                    _flatten_features(test_p),
                    panel["test_labels"],
                    panel["categories"],
                    alpha_grid,
                    default_alpha=default_alpha,
                    seed=int(config["seed"]),
                )
                scored.update(
                    {
                        "condition_key": condition_key,
                        "panel_id": int(panel["panel_id"]),
                        "readout_mode": "no_dish",
                        "wiring_seed": None,
                        "noise_seed": None,
                        "pulse_transform": pulse_meta,
                    }
                )
                checkpoint_store.save(
                    no_dish_key,
                    scored,
                    progress_summary=(
                        f"acc={scored['top1_accuracy']:.3f} f1={scored['macro_f1']:.3f}"
                    ),
                )
                cached_nd = scored
            else:
                if not checkpoint_store.is_recorded(no_dish_key):
                    checkpoint_store.mark_resumed(
                        no_dish_key,
                        progress_summary=(
                            f"acc={cached_nd['top1_accuracy']:.3f} f1={cached_nd['macro_f1']:.3f}"
                        ),
                    )
            condition_rows[condition_key].append(cached_nd)

            for recurrent, mode in RECURRENCE_MODES:
                for wiring in wiring_seeds:
                    for noise_seed in noise_seeds:
                        ckpt_key = (
                            f"dish_{condition_key}_{mode}_p{panel['panel_id']}"
                            f"_w{wiring}_n{noise_seed}"
                        )
                        cached = checkpoint_store.load(ckpt_key)
                        if cached is not None:
                            condition_rows[condition_key].append(cached)
                            if not checkpoint_store.is_recorded(ckpt_key):
                                checkpoint_store.mark_resumed(
                                    ckpt_key,
                                    progress_summary=(
                                        f"acc={cached['top1_accuracy']:.3f} "
                                        f"f1={cached['macro_f1']:.3f}"
                                    ),
                                )
                            continue

                        stem = (
                            f"{condition_key}_{mode}_p{panel['panel_id']}"
                            f"_w{wiring}_n{noise_seed}"
                        )
                        train_path = spike_dir / f"{stem}_train.npy"
                        test_path = spike_dir / f"{stem}_test.npy"
                        if train_path.is_file() and test_path.is_file():
                            train_binned = np.load(train_path)
                            test_binned = np.load(test_path)
                            train_fire = float(train_binned.mean(dtype=np.float64))
                            test_fire = float(test_binned.mean(dtype=np.float64))
                        else:
                            dcfg = make_dish_config(
                                config,
                                wiring_seed=wiring,
                                noise_seed=noise_seed,
                                pulse_amplitude=pulse_amplitude,
                                recurrent=recurrent,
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

                        scored = score_readout(
                            _flatten_features(train_binned),
                            panel["train_labels"],
                            _flatten_features(test_binned),
                            panel["test_labels"],
                            panel["categories"],
                            alpha_grid,
                            default_alpha=default_alpha,
                            seed=int(config["seed"]),
                        )
                        scored.update(
                            {
                                "condition_key": condition_key,
                                "panel_id": int(panel["panel_id"]),
                                "readout_mode": mode,
                                "wiring_seed": int(wiring),
                                "noise_seed": int(noise_seed),
                                "train_firing_rate": float(train_fire),
                                "test_firing_rate": float(test_fire),
                                "pulse_transform": pulse_meta,
                            }
                        )
                        checkpoint_store.save(
                            ckpt_key,
                            scored,
                            progress_summary=(
                                f"fire={train_fire:.3f} acc={scored['top1_accuracy']:.3f} "
                                f"f1={scored['macro_f1']:.3f}"
                            ),
                        )
                        condition_rows[condition_key].append(scored)

    summaries = {
        key: summarize_condition_runs(key, conditions_cfg[key], condition_rows[key])
        for key in condition_order
    }

    primary_panel = panels[0]
    primary_breakdown: dict[str, Any] = {
        "panel_id": int(primary_panel["panel_id"]),
        "concepts": list(primary_panel["concepts"]),
        "categories": list(primary_panel["categories"]),
        "per_category": {},
    }
    for key in condition_order:
        primary_breakdown["per_category"][key] = {}
        for mode in ("no_dish", "connections_on", "connections_off"):
            rows = [
                row
                for row in condition_rows[key]
                if int(row["panel_id"]) == int(primary_panel["panel_id"])
                and str(row["readout_mode"]) == mode
            ]
            by_cat: dict[str, list[float]] = {name: [] for name in primary_panel["categories"]}
            for row in rows:
                for item in row.get("per_category") or []:
                    if item.get("accuracy") is not None:
                        by_cat[str(item["category"])].append(float(item["accuracy"]))
            primary_breakdown["per_category"][key][mode] = {
                name: _mean_std(vals) for name, vals in by_cat.items()
            }

    elapsed = time.time() - started
    payload = {
        "experiment": "category_benchmark",
        "status": "completed",
        "dataset": "things-eeg2",
        "device": resolved_device,
        "n_train_images": int(config["dataset"]["n_train_images"]),
        "n_train_concepts": int(config["dataset"]["n_train_concepts"]),
        "n_panels": n_panels,
        "n_concepts_per_panel": n_concepts,
        "photos_per_concept": photos_per_concept,
        "n_train_photos_per_concept": n_train_photos,
        "n_test_photos_per_concept": n_test_photos,
        "chance_top1": CHANCE_TOP1,
        "k": k,
        "n_frames": n_frames,
        "n_sites": n_sites,
        "stim_pad_indices": pads,
        "pulse_amplitude": pulse_amplitude,
        "site_pulse_transform": "main.SitePulseTransform",
        "wiring_seeds": wiring_seeds,
        "noise_seeds": noise_seeds,
        "record_mode": record_mode,
        "alpha_grid": alpha_grid,
        "condition_order": condition_order,
        "panels": [
            {
                "panel_id": int(panel["panel_id"]),
                "concepts": list(panel["concepts"]),
                "categories": list(panel["categories"]),
                "n_photos": int(len(panel["photo_indices"])),
                "n_train": int(len(panel["train_indices"])),
                "n_test": int(len(panel["test_indices"])),
            }
            for panel in panels
        ],
        "conditions": summaries,
        "primary_panel": primary_breakdown,
        "completed_units": len(checkpoint_store._completed_keys),
        "total_units": total_units,
        "seconds": elapsed,
        "gpu_cost_usd": elapsed * a10_usd_per_sec,
        "results_dir": str(results_dir),
        "simulated_photos_only": True,
        "fit_split": "panel_train_photos_only",
    }
    atomic_write_json(summary_path, payload)
    atomic_write_text(report_path, render_category_benchmark_markdown(payload))
    checkpoint_store.finish(
        extra_sections=[
            "## Category benchmark complete",
            "",
            f"- Artifacts: `{summary_path}` and `{report_path}`",
        ]
    )
    return payload
