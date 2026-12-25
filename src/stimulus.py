"""Turn cached encoder features into 64 image numbers.

PCA and the 0-to-1 scaler are fit on training images only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA


@dataclass
class TrainOnlyMinMax:
    min_: np.ndarray
    max_: np.ndarray
    scale_min: float
    scale_max: float
    n_samples_fit_: int
    fit_split_: str

    def transform(self, values: np.ndarray) -> np.ndarray:
        span = np.where(self.max_ > self.min_, self.max_ - self.min_, 1.0)
        scaled = (values - self.min_) / span
        scaled = scaled * (self.scale_max - self.scale_min) + self.scale_min
        return np.clip(scaled, self.scale_min, self.scale_max)


@dataclass
class ImageFeatureTransform:
    pca: PCA
    scaler: TrainOnlyMinMax
    n_samples_fit_: int
    fit_split_: str

    def transform(self, features: np.ndarray) -> np.ndarray:
        reduced = self.pca.transform(features)
        return self.scaler.transform(reduced)


def fit_minmax_on_training(
    train_values: np.ndarray,
    scale_min: float,
    scale_max: float,
) -> TrainOnlyMinMax:
    return TrainOnlyMinMax(
        min_=train_values.min(axis=0),
        max_=train_values.max(axis=0),
        scale_min=scale_min,
        scale_max=scale_max,
        n_samples_fit_=int(train_values.shape[0]),
        fit_split_="train",
    )


def fit_image_transform(
    train_features: np.ndarray,
    pca_dim: int,
    scale_min: float,
    scale_max: float,
    seed: int,
) -> ImageFeatureTransform:
    pca = PCA(n_components=pca_dim, random_state=seed)
    reduced = pca.fit_transform(train_features)
    scaler = fit_minmax_on_training(reduced, scale_min, scale_max)
    return ImageFeatureTransform(
        pca=pca,
        scaler=scaler,
        n_samples_fit_=int(train_features.shape[0]),
        fit_split_="train",
    )


def cache_encoder_features(
    cache_path: Path,
    encoder,
    image_paths: list[Path],
    expected_n: int,
    expected_dim: int,
) -> np.ndarray:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape == (expected_n, expected_dim):
            return cached
    features = encoder.encode_paths(image_paths)
    if features.shape != (expected_n, expected_dim):
        raise ValueError(f"Encoder cache shape {features.shape} is wrong")
    np.save(cache_path, features)
    sidecar = cache_path.with_suffix(".json")
    sidecar.write_text(
        (
            "{\n"
            f'  "encoder": "{encoder.name}",\n'
            f'  "model_id": "{encoder.model_id}",\n'
            f'  "n_images": {expected_n},\n'
            f'  "feature_dim": {expected_dim},\n'
            '  "feature": "class_token"\n'
            "}\n"
        ),
        encoding="utf-8",
    )
    return features


def build_image_inputs(
    config: dict[str, Any],
    train_features: np.ndarray,
    test_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, ImageFeatureTransform]:
    transform = fit_image_transform(
        train_features,
        pca_dim=int(config["image_features"]["pca_dim"]),
        scale_min=float(config["image_features"]["scale_min"]),
        scale_max=float(config["image_features"]["scale_max"]),
        seed=int(config["seed"]),
    )
    train_x = transform.transform(train_features)
    test_x = transform.transform(test_features)
    return train_x, test_x, transform
