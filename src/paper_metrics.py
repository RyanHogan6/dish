"""Metrics that match the published paper comparisons.

Gifford 2022: channel-averaged Pearson r, pairwise decoding, zero-shot ID.
Song 2024: n-way top-k retrieval.
Li 2024: PixCorr and SSIM.
Pont-Tuset 2017 / DAVIS: Jaccard J, boundary F, and J&F.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import binary_dilation, uniform_filter
from sklearn.svm import LinearSVC

from src.metrics import pearson_safe


def average_repeats(eeg: np.ndarray) -> np.ndarray:
    """images x repeats x channels x time -> images x channels x time."""
    values = np.asarray(eeg, dtype=np.float64)
    if values.ndim != 4:
        raise ValueError(f"Expected images x repeats x channels x time, got {values.shape}")
    return values.mean(axis=1)


def encoding_correlation_over_time(
    predicted: np.ndarray,
    actual: np.ndarray,
) -> np.ndarray:
    """Channel-averaged Pearson r across images at each time point.

    predicted, actual: images x channels x time
    """
    if predicted.shape != actual.shape:
        raise ValueError(f"Shape mismatch {predicted.shape} vs {actual.shape}")
    n_times = predicted.shape[2]
    scores = np.zeros(n_times, dtype=np.float64)
    for t in range(n_times):
        channel_scores = [
            pearson_safe(predicted[:, c, t], actual[:, c, t])
            for c in range(predicted.shape[1])
        ]
        scores[t] = float(np.mean(channel_scores))
    return scores


def peak_score(scores: np.ndarray, times_ms: np.ndarray) -> dict[str, float]:
    index = int(np.argmax(scores))
    return {
        "peak_value": float(scores[index]),
        "peak_time_ms": float(times_ms[index]),
        "peak_index": index,
    }


def score_at_time(scores: np.ndarray, times_ms: np.ndarray, target_ms: float) -> float:
    index = int(np.argmin(np.abs(times_ms - float(target_ms))))
    return float(scores[index])


def window_indices(times_ms: np.ndarray, start_ms: float, end_ms: float) -> np.ndarray:
    times = np.asarray(times_ms, dtype=np.float64)
    mask = (times >= float(start_ms)) & (times <= float(end_ms))
    if not np.any(mask):
        raise ValueError(f"No time points in [{start_ms}, {end_ms}] ms")
    return np.flatnonzero(mask)


def flatten_window(eeg: np.ndarray, index: np.ndarray) -> np.ndarray:
    """images x channels x time -> images x (channels * window)."""
    window = np.asarray(eeg, dtype=np.float64)[:, :, index]
    return window.reshape(window.shape[0], -1)


def pairwise_decoding_accuracy(
    train_vectors: np.ndarray,
    test_vectors: np.ndarray,
    *,
    max_pairs: int = 0,
    seed: int = 0,
) -> float:
    """Train a linear SVM on each pair of recorded vectors; test on predicted vectors.

    train_vectors and test_vectors are images x features. Labels are image identity.
    """
    recorded = np.asarray(train_vectors, dtype=np.float64)
    predicted = np.asarray(test_vectors, dtype=np.float64)
    if recorded.shape != predicted.shape:
        raise ValueError(f"Shape mismatch {recorded.shape} vs {predicted.shape}")
    n_images = recorded.shape[0]
    pairs = [(i, j) for i in range(n_images) for j in range(i + 1, n_images)]
    if max_pairs and max_pairs < len(pairs):
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(pairs), size=int(max_pairs), replace=False)
        pairs = [pairs[int(k)] for k in chosen]
    if not pairs:
        raise ValueError("Need at least two images for pairwise decoding")
    correct = 0
    total = 0
    for i, j in pairs:
        x_train = np.vstack([recorded[i], recorded[j]])
        y_train = np.array([0, 1], dtype=np.int64)
        model = LinearSVC(dual="auto", max_iter=4000)
        model.fit(x_train, y_train)
        x_test = np.vstack([predicted[i], predicted[j]])
        pred = model.predict(x_test)
        correct += int(pred[0] == 0) + int(pred[1] == 1)
        total += 2
    return float(correct / total)


def select_train_features(
    train_pred: np.ndarray,
    train_actual: np.ndarray,
    n_features: int,
) -> np.ndarray:
    """Pick EEG features best predicted on the training split only."""
    pred = np.asarray(train_pred, dtype=np.float64)
    actual = np.asarray(train_actual, dtype=np.float64)
    if pred.shape != actual.shape:
        raise ValueError(f"Shape mismatch {pred.shape} vs {actual.shape}")
    n_keep = min(int(n_features), pred.shape[1])
    scores = np.array(
        [pearson_safe(pred[:, k], actual[:, k]) for k in range(pred.shape[1])],
        dtype=np.float64,
    )
    return np.argsort(scores)[::-1][:n_keep]


def zero_shot_identification(
    recorded: np.ndarray,
    candidates: np.ndarray,
) -> float:
    """Identify each recorded vector among candidate vectors by Pearson correlation.

    recorded, candidates: images x features. Chance is 1 / n_images.
    """
    query = np.asarray(recorded, dtype=np.float64)
    gallery = np.asarray(candidates, dtype=np.float64)
    if query.shape != gallery.shape:
        raise ValueError(f"Shape mismatch {query.shape} vs {gallery.shape}")
    hits = 0
    for i in range(query.shape[0]):
        scores = np.array(
            [pearson_safe(query[i], gallery[j]) for j in range(gallery.shape[0])],
            dtype=np.float64,
        )
        hits += int(int(np.argmax(scores)) == i)
    return float(hits / query.shape[0])


def nway_topk_accuracy(
    queries: np.ndarray,
    gallery: np.ndarray,
    ks: tuple[int, ...] = (1, 5),
) -> dict[str, float]:
    """Cosine n-way retrieval. Row i of queries matches row i of gallery."""
    query = np.asarray(queries, dtype=np.float64)
    cand = np.asarray(gallery, dtype=np.float64)
    if query.shape != cand.shape:
        raise ValueError(f"Shape mismatch {query.shape} vs {cand.shape}")
    query = _l2_normalize(query)
    cand = _l2_normalize(cand)
    similarity = query @ cand.T
    order = np.argsort(-similarity, axis=1)
    n = query.shape[0]
    out: dict[str, float] = {"chance_top1": float(1.0 / n)}
    for k in ks:
        kk = min(int(k), n)
        hits = [int(i in order[i, :kk]) for i in range(n)]
        out[f"top{kk}"] = float(np.mean(hits))
    return out


def pixcorr(predicted: np.ndarray, actual: np.ndarray) -> float:
    """Mean pixelwise Pearson correlation across a batch of images."""
    pred = np.asarray(predicted, dtype=np.float64)
    real = np.asarray(actual, dtype=np.float64)
    if pred.shape != real.shape:
        raise ValueError(f"Shape mismatch {pred.shape} vs {real.shape}")
    if pred.ndim == 2:
        return pearson_safe(pred, real)
    scores = [pearson_safe(pred[i], real[i]) for i in range(pred.shape[0])]
    return float(np.mean(scores))


def ssim_image(predicted: np.ndarray, actual: np.ndarray) -> float:
    """Windowed SSIM for one grayscale image in [0, 1] or 0-255."""
    pred = _as_unit_image(predicted)
    real = _as_unit_image(actual)
    if pred.shape != real.shape:
        raise ValueError(f"Shape mismatch {pred.shape} vs {real.shape}")
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = uniform_filter(pred, size=7)
    mu_y = uniform_filter(real, size=7)
    sigma_x = uniform_filter(pred * pred, size=7) - mu_x * mu_x
    sigma_y = uniform_filter(real * real, size=7) - mu_y * mu_y
    sigma_xy = uniform_filter(pred * real, size=7) - mu_x * mu_y
    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return float(np.mean(numerator / np.maximum(denominator, 1e-12)))


def ssim_batch(predicted: np.ndarray, actual: np.ndarray) -> float:
    pred = np.asarray(predicted)
    real = np.asarray(actual)
    if pred.shape != real.shape:
        raise ValueError(f"Shape mismatch {pred.shape} vs {real.shape}")
    if pred.ndim == 2:
        return ssim_image(pred, real)
    return float(np.mean([ssim_image(pred[i], real[i]) for i in range(pred.shape[0])]))


def jaccard_index(annotation: np.ndarray, segmentation: np.ndarray) -> float:
    """DAVIS region similarity J. Empty union scores 1."""
    gt = np.asarray(annotation).astype(bool)
    pred = np.asarray(segmentation).astype(bool)
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch {gt.shape} vs {pred.shape}")
    inters = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return float(inters / union)


def boundary_f_measure(
    annotation: np.ndarray,
    segmentation: np.ndarray,
    bound_th: float = 0.008,
) -> float:
    """DAVIS contour F-measure. Matches the official bound_th default."""
    gt = np.asarray(annotation).astype(bool)
    pred = np.asarray(segmentation).astype(bool)
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch {gt.shape} vs {pred.shape}")
    bound_pix = bound_th if bound_th >= 1 else math.ceil(bound_th * np.linalg.norm(pred.shape))
    fg_boundary = _seg2bmap(pred)
    gt_boundary = _seg2bmap(gt)
    footprint = _disk(int(bound_pix))
    fg_dil = binary_dilation(fg_boundary, structure=footprint)
    gt_dil = binary_dilation(gt_boundary, structure=footprint)
    n_fg = int(fg_boundary.sum())
    n_gt = int(gt_boundary.sum())
    if n_fg == 0 and n_gt == 0:
        return 1.0
    if n_fg == 0 or n_gt == 0:
        return 0.0
    precision = float(np.logical_and(fg_boundary, gt_dil).sum() / n_fg)
    recall = float(np.logical_and(gt_boundary, fg_dil).sum() / n_gt)
    if precision + recall == 0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def j_and_f(annotation: np.ndarray, segmentation: np.ndarray) -> dict[str, float]:
    j = jaccard_index(annotation, segmentation)
    f = boundary_f_measure(annotation, segmentation)
    return {"J": j, "F": f, "J_and_F": 0.5 * (j + f)}


def mean_j_and_f(
    annotations: list[np.ndarray],
    segmentations: list[np.ndarray],
    *,
    skip_first: bool = True,
) -> dict[str, float]:
    if len(annotations) != len(segmentations):
        raise ValueError("Annotation and segmentation counts differ")
    start = 1 if skip_first and len(annotations) > 1 else 0
    scores = [
        j_and_f(annotations[i], segmentations[i])
        for i in range(start, len(annotations))
    ]
    if not scores:
        raise ValueError("No frames left to score")
    return {
        "J": float(np.mean([row["J"] for row in scores])),
        "F": float(np.mean([row["F"] for row in scores])),
        "J_and_F": float(np.mean([row["J_and_F"] for row in scores])),
        "n_frames": len(scores),
    }


def _l2_normalize(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return values / norms


def _as_unit_image(image: np.ndarray) -> np.ndarray:
    values = np.asarray(image, dtype=np.float64)
    if values.ndim == 3:
        values = values.mean(axis=2)
    if values.max() > 1.0:
        values = values / 255.0
    return values


def _seg2bmap(seg: np.ndarray) -> np.ndarray:
    mask = np.asarray(seg).astype(bool)
    east = np.zeros_like(mask)
    south = np.zeros_like(mask)
    southeast = np.zeros_like(mask)
    east[:, :-1] = mask[:, 1:]
    south[:-1, :] = mask[1:, :]
    southeast[:-1, :-1] = mask[1:, 1:]
    boundary = np.logical_or(
        np.logical_or(mask != east, mask != south),
        mask != southeast,
    )
    boundary[-1, :] = mask[-1, :] != east[-1, :]
    boundary[:, -1] = mask[:, -1] != south[:, -1]
    boundary[-1, -1] = False
    return boundary


def _disk(radius: int) -> np.ndarray:
    radius = max(int(radius), 1)
    axis = np.arange(-radius, radius + 1)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    return (yy * yy + xx * xx) <= radius * radius
