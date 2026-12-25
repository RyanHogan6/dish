"""Build EEG targets from the time axis stored in the file.

Average repeats, keep the early window, standardize with training statistics,
then PCA to 64 fitted on training images only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.decomposition import PCA

from src.data.pairing import averaged_eeg
from src.data.things_eeg2 import EEGSplit


@dataclass
class TrainOnlyStandardizer:
    mean_: np.ndarray
    scale_: np.ndarray
    n_samples_fit_: int
    fit_split_: str

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean_) / self.scale_


@dataclass
class EEGTargetTransform:
    times_ms: np.ndarray
    window_mask: np.ndarray
    standardizer: TrainOnlyStandardizer
    pca: PCA
    n_channels: int
    n_window_times: int
    n_samples_fit_: int
    fit_split_: str

    def transform_window(self, averaged: np.ndarray) -> np.ndarray:
        flat = flatten_window(averaged, self.window_mask)
        standardized = self.standardizer.transform(flat)
        return self.pca.transform(standardized)

    def inverse_to_window(self, targets: np.ndarray) -> np.ndarray:
        standardized = self.pca.inverse_transform(targets)
        flat = standardized * self.standardizer.scale_ + self.standardizer.mean_
        n_images = flat.shape[0]
        return flat.reshape(n_images, self.n_channels, self.n_window_times)


def times_to_ms(times: np.ndarray, seconds_if_max_abs_below: float) -> np.ndarray:
    times = np.asarray(times, dtype=np.float64)
    if np.max(np.abs(times)) < seconds_if_max_abs_below:
        return times * 1000.0
    return times


def window_mask_from_times(
    times_ms: np.ndarray,
    start_ms: float,
    end_ms: float,
) -> np.ndarray:
    mask = (times_ms >= start_ms) & (times_ms <= end_ms)
    if not np.any(mask):
        raise ValueError(
            f"No EEG samples fall in the window {start_ms} to {end_ms} ms"
        )
    return mask


def flatten_window(averaged: np.ndarray, mask: np.ndarray) -> np.ndarray:
    windowed = averaged[:, :, mask]
    return windowed.reshape(windowed.shape[0], -1)


def fit_standardizer_on_training(train_values: np.ndarray) -> TrainOnlyStandardizer:
    mean = train_values.mean(axis=0)
    scale = train_values.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    return TrainOnlyStandardizer(
        mean_=mean,
        scale_=scale,
        n_samples_fit_=int(train_values.shape[0]),
        fit_split_="train",
    )


def fit_eeg_transform(
    train_eeg: EEGSplit,
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, EEGTargetTransform]:
    averaged = averaged_eeg(train_eeg)
    times_ms = times_to_ms(
        train_eeg.times_s,
        float(config["eeg"]["time_unit_seconds_if_max_abs_below"]),
    )
    mask = window_mask_from_times(
        times_ms,
        float(config["eeg"]["window_start_ms"]),
        float(config["eeg"]["window_end_ms"]),
    )
    flat = flatten_window(averaged, mask)
    standardizer = fit_standardizer_on_training(flat)
    standardized = standardizer.transform(flat)
    pca = PCA(n_components=int(config["eeg"]["pca_dim"]), random_state=int(config["seed"]))
    targets = pca.fit_transform(standardized)
    transform = EEGTargetTransform(
        times_ms=times_ms,
        window_mask=mask,
        standardizer=standardizer,
        pca=pca,
        n_channels=averaged.shape[1],
        n_window_times=int(mask.sum()),
        n_samples_fit_=int(flat.shape[0]),
        fit_split_="train",
    )
    return averaged, targets, transform


def transform_eeg_split(
    eeg: EEGSplit,
    transform: EEGTargetTransform,
) -> tuple[np.ndarray, np.ndarray]:
    averaged = averaged_eeg(eeg)
    targets = transform.transform_window(averaged)
    return averaged, targets
