"""Round 1 helpers: EEG shapes, noise ceilings, matched trim, and gates."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA

from src.metrics import accuracy_over_time, window_mean
from src.targets import fit_standardizer_on_training


def assert_eeg_shapes(
    train: np.ndarray,
    test: np.ndarray,
    expected_train: list[int] | tuple[int, ...],
    expected_test: list[int] | tuple[int, ...],
) -> dict[str, Any]:
    train_shape = tuple(int(v) for v in train.shape)
    test_shape = tuple(int(v) for v in test.shape)
    expected_train_t = tuple(int(v) for v in expected_train)
    expected_test_t = tuple(int(v) for v in expected_test)
    ok = train_shape == expected_train_t and test_shape == expected_test_t
    return {
        "ok": ok,
        "train_shape": list(train_shape),
        "test_shape": list(test_shape),
        "expected_train_shape": list(expected_train_t),
        "expected_test_shape": list(expected_test_t),
    }


def spearman_brown(half_r: float) -> float:
    if half_r <= -1.0:
        return 0.0
    return float(2.0 * half_r / (1.0 + half_r))


def noise_ceiling(
    test_eeg: np.ndarray,
    window_mask: np.ndarray,
    n_splits: int,
    seed: int,
) -> dict[str, Any]:
    """Split 80 test repeats into halves, correlate, Spearman-Brown correct."""
    if test_eeg.ndim != 4:
        raise ValueError(f"Expected images x repeats x channels x time, got {test_eeg.shape}")
    n_images, n_repeats, _, _ = test_eeg.shape
    if n_repeats < 2 or n_repeats % 2 != 0:
        raise ValueError(f"Need an even repeat count, got {n_repeats}")
    half = n_repeats // 2
    rng = np.random.default_rng(int(seed))
    split_scores = []
    for _ in range(int(n_splits)):
        left = np.zeros((n_images, test_eeg.shape[2], test_eeg.shape[3]), dtype=np.float64)
        right = np.zeros_like(left)
        for image in range(n_images):
            order = rng.permutation(n_repeats)
            left[image] = test_eeg[image, order[:half]].mean(axis=0)
            right[image] = test_eeg[image, order[half:]].mean(axis=0)
        half_r = float(window_mean(accuracy_over_time(left, right), window_mask))
        split_scores.append(half_r)
    mean_half = float(np.mean(split_scores))
    return {
        "n_splits": int(n_splits),
        "seed": int(seed),
        "half_r_mean": mean_half,
        "half_r_min": float(np.min(split_scores)),
        "half_r_max": float(np.max(split_scores)),
        "ceiling": spearman_brown(mean_half),
        "split_half_r": split_scores,
    }


def trim_pulses(train_pulses: np.ndarray, test_pulses: np.ndarray, fit_idx: np.ndarray, k: int):
    train_flat = train_pulses.reshape(len(train_pulses), -1)
    test_flat = test_pulses.reshape(len(test_pulses), -1)
    pca = PCA(random_state=0).fit(train_flat[fit_idx])
    train_z = pca.transform(train_flat)
    test_z = pca.transform(test_flat)
    if k < train_z.shape[1]:
        train_z[:, k:] = 0.0
        test_z[:, k:] = 0.0
    train_rec = pca.inverse_transform(train_z).reshape(train_pulses.shape).astype(np.float32)
    test_rec = pca.inverse_transform(test_z).reshape(test_pulses.shape).astype(np.float32)
    return train_rec, test_rec


def eeg_score(train_x, test_x, train_avg, test_avg, window_mask, alpha, seed: int) -> float:
    from sklearn.linear_model import Ridge

    flat = train_avg.reshape(train_avg.shape[0], -1)
    standardizer = fit_standardizer_on_training(flat)
    model = Ridge(alpha=float(alpha), fit_intercept=True, random_state=int(seed))
    model.fit(train_x, standardizer.transform(flat))
    pred = model.predict(test_x) * standardizer.scale_ + standardizer.mean_
    pred = pred.reshape(test_x.shape[0], train_avg.shape[1], train_avg.shape[2])
    return float(window_mean(accuracy_over_time(pred, test_avg), window_mask))


def choose_eeg_alpha(train_x, val_x, train_avg, val_avg, window_mask, config) -> float:
    best_alpha = float(config["ridge"]["alpha"])
    best = -1e9
    for alpha in config["ridge"]["alpha_grid"]:
        score = eeg_score(
            train_x, val_x, train_avg, val_avg, window_mask, alpha, int(config["seed"])
        )
        if score > best:
            best = score
            best_alpha = float(alpha)
    return best_alpha


def paired_win_fraction(dino_rows: list[dict], other_rows: list[dict], key: str = "eeg_r") -> dict[str, Any]:
    other = {(int(row["wiring_seed"]), int(row["noise_seed"])): row for row in other_rows}
    wins = 0
    pairs = 0
    deltas = []
    for row in dino_rows:
        pair = (int(row["wiring_seed"]), int(row["noise_seed"]))
        if pair not in other:
            raise KeyError(f"Missing paired run {pair}")
        delta = float(row[key]) - float(other[pair][key])
        deltas.append(delta)
        pairs += 1
        if delta > 0:
            wins += 1
    fraction = wins / pairs if pairs else 0.0
    return {
        "wins": wins,
        "pairs": pairs,
        "fraction": fraction,
        "majority": fraction > 0.5,
        "delta_mean": float(np.mean(deltas)) if deltas else 0.0,
        "delta_min": float(np.min(deltas)) if deltas else 0.0,
        "delta_max": float(np.max(deltas)) if deltas else 0.0,
    }


def gate_count_needed(n_loaded: int, planned: int = 7) -> int:
    if n_loaded <= 0:
        return planned
    if n_loaded >= 10:
        return planned
    return max(1, int(np.ceil(planned * n_loaded / 10.0)))


def beats_both_on_raw_r(dino_r: float, vae_r: float, pixel_r: float) -> bool:
    """Gate 1a: DINOv3 beats both opponents on raw EEG r."""
    return float(dino_r) > float(vae_r) and float(dino_r) > float(pixel_r)
