"""Prediction accuracy over time on held-out photos."""

from __future__ import annotations

import numpy as np


def pearson_safe(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 2:
        return 0.0
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt(np.sum(a * a) * np.sum(b * b))
    if denom == 0:
        return 0.0
    return float(np.sum(a * b) / denom)


def accuracy_over_time(
    predicted: np.ndarray,
    actual: np.ndarray,
) -> np.ndarray:
    """Mean Pearson correlation across channels at each time point.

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


def window_mean(scores: np.ndarray, mask: np.ndarray) -> float:
    return float(np.mean(scores[mask]))


def mean_feature_r(predicted: np.ndarray, actual: np.ndarray) -> float:
    scores = [
        pearson_safe(predicted[:, k], actual[:, k]) for k in range(actual.shape[1])
    ]
    return float(np.mean(scores))


def pairwise_pattern_distance(features: np.ndarray) -> np.ndarray:
    """Upper-triangle correlation distances between photo patterns."""
    values = np.asarray(features, dtype=np.float64)
    centered = values - values.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    unit = centered / norms
    similarity = unit @ unit.T
    distance = 1.0 - similarity
    index = np.triu_indices(values.shape[0], k=1)
    return distance[index]


def rsa_spearman(features_a: np.ndarray, features_b: np.ndarray) -> float:
    dist_a = pairwise_pattern_distance(features_a)
    dist_b = pairwise_pattern_distance(features_b)
    if dist_a.std() == 0 or dist_b.std() == 0:
        return 0.0
    rank_a = dist_a.argsort().argsort().astype(np.float64)
    rank_b = dist_b.argsort().argsort().astype(np.float64)
    return pearson_safe(rank_a, rank_b)
