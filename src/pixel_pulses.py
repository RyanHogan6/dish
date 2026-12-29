"""Untrained pixel compression for the distillation input.

Each photo becomes an 8x8 grayscale thumbnail. The 2x4 stimulation layout
splits that thumbnail into 8 sites of 8 pixels. Those 8 pixels are the 8
frames. Scaling uses training photos only. DINOv3 is never used here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.stimulus import TrainOnlyMinMax, fit_minmax_on_training


THUMB_ROWS = 8
THUMB_COLS = 8


def thumbnail_gray(path: Path) -> np.ndarray:
    image = Image.open(path).convert("L").resize(
        (THUMB_COLS, THUMB_ROWS), Image.Resampling.BOX
    )
    array = np.asarray(image, dtype=np.float32) / 255.0
    image.close()
    return array


def thumbnails_from_paths(paths: list[Path]) -> np.ndarray:
    return np.stack([thumbnail_gray(path) for path in paths], axis=0)


def maps_to_site_frames(
    thumbs: np.ndarray,
    pool_rows: int,
    pool_cols: int,
    n_frames: int,
) -> np.ndarray:
    if thumbs.ndim != 3:
        raise ValueError(f"Expected thumbnails (n, rows, cols), got {thumbs.shape}")
    n_images, rows, cols = thumbs.shape
    if rows % pool_rows != 0 or cols % pool_cols != 0:
        raise ValueError("Thumbnail size must divide evenly into the site grid")
    patch_rows = rows // pool_rows
    patch_cols = cols // pool_cols
    if patch_rows * patch_cols != n_frames:
        raise ValueError(
            f"Each site patch has {patch_rows * patch_cols} pixels, expected {n_frames}"
        )
    sites = thumbs.reshape(
        n_images, pool_rows, patch_rows, pool_cols, patch_cols
    )
    sites = sites.transpose(0, 1, 3, 2, 4).reshape(
        n_images, pool_rows * pool_cols, n_frames
    )
    return np.transpose(sites, (0, 2, 1)).astype(np.float32)


@dataclass
class PixelPulseTransform:
    scaler: TrainOnlyMinMax
    pool_rows: int
    pool_cols: int
    n_frames: int
    n_samples_fit_: int
    fit_split_: str

    def transform(self, thumbs: np.ndarray) -> np.ndarray:
        frames = maps_to_site_frames(
            thumbs, self.pool_rows, self.pool_cols, self.n_frames
        )
        flat = frames.reshape(frames.shape[0], -1)
        scaled = self.scaler.transform(flat)
        return scaled.reshape(frames.shape).astype(np.float32)


def fit_pixel_pulse_transform(
    train_thumbs: np.ndarray,
    config: dict[str, Any],
) -> PixelPulseTransform:
    stim = config["stimulus"]
    pool_rows = int(stim["pool_rows"])
    pool_cols = int(stim["pool_cols"])
    n_frames = int(stim["n_frames"])
    frames = maps_to_site_frames(train_thumbs, pool_rows, pool_cols, n_frames)
    scaler = fit_minmax_on_training(
        frames.reshape(frames.shape[0], -1),
        float(config["image_features"]["scale_min"]),
        float(config["image_features"]["scale_max"]),
    )
    return PixelPulseTransform(
        scaler=scaler,
        pool_rows=pool_rows,
        pool_cols=pool_cols,
        n_frames=n_frames,
        n_samples_fit_=int(train_thumbs.shape[0]),
        fit_split_="train",
    )


def cache_thumbnails(cache_path: Path, paths: list[Path]) -> np.ndarray:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    expected = (len(paths), THUMB_ROWS, THUMB_COLS)
    if cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape == expected:
            return cached
    thumbs = thumbnails_from_paths(paths)
    if thumbs.shape != expected:
        raise ValueError(f"Thumbnail cache shape {thumbs.shape} != {expected}")
    np.save(cache_path, thumbs)
    return thumbs
