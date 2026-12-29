"""Turn mid-layer DINOv3 patch maps into a compact pulse sequence.

PCA and min-max scaling are fit on training photos only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import json
import numpy as np
from sklearn.decomposition import PCA

from src.stimulus import TrainOnlyMinMax, fit_minmax_on_training


@dataclass
class SitePulseTransform:
    pca: PCA
    scaler: TrainOnlyMinMax
    n_sites: int
    n_frames: int
    n_samples_fit_: int
    fit_split_: str

    def transform(self, maps: np.ndarray) -> np.ndarray:
        sites = _as_sites(maps, self.n_sites)
        n_images = sites.shape[0]
        reduced = self.pca.transform(sites.reshape(n_images * self.n_sites, -1))
        framed = reduced.reshape(n_images, self.n_sites, self.n_frames)
        flat = framed.reshape(n_images, self.n_sites * self.n_frames)
        scaled = self.scaler.transform(flat)
        return scaled.reshape(n_images, self.n_frames, self.n_sites).astype(np.float32)


@dataclass
class DinoCodeTransform:
    pca: PCA
    n_samples_fit_: int
    fit_split_: str

    def transform(self, maps: np.ndarray) -> np.ndarray:
        pooled = maps.mean(axis=(1, 2))
        return self.pca.transform(pooled).astype(np.float32)


def _as_sites(maps: np.ndarray, n_sites: int) -> np.ndarray:
    if maps.ndim != 4:
        raise ValueError(f"Expected patch maps (n, rows, cols, dim), got {maps.shape}")
    sites = maps.reshape(maps.shape[0], maps.shape[1] * maps.shape[2], maps.shape[3])
    if sites.shape[1] != n_sites:
        raise ValueError(f"Expected {n_sites} pooled sites, got {sites.shape[1]}")
    return sites


def cache_patch_maps(
    cache_path: Path,
    encoder,
    image_paths: list[Path],
    expected_shape: tuple[int, ...],
    layer_index: int,
    pool_rows: int,
    pool_cols: int,
) -> np.ndarray:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape == expected_shape:
            return cached
    maps = encoder.encode_mid_patch_maps(
        image_paths,
        layer_index=layer_index,
        pool_rows=pool_rows,
        pool_cols=pool_cols,
    )
    if maps.shape != expected_shape:
        raise ValueError(f"Patch-map cache shape {maps.shape} != {expected_shape}")
    np.save(cache_path, maps)
    sidecar = cache_path.with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {
                "encoder": encoder.name,
                "model_id": encoder.model_id,
                "feature": "mid_patch_tokens",
                "layer_index": int(layer_index),
                "pool_rows": int(pool_rows),
                "pool_cols": int(pool_cols),
                "shape": list(maps.shape),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return maps


def fit_site_pulse_transform(
    train_maps: np.ndarray,
    config: dict[str, Any],
) -> SitePulseTransform:
    stim = config["stimulus"]
    n_sites = int(stim["n_sites"])
    n_frames = int(stim["n_frames"])
    sites = _as_sites(train_maps, n_sites)
    pca = PCA(n_components=n_frames, random_state=int(config["seed"]))
    reduced = pca.fit_transform(sites.reshape(sites.shape[0] * n_sites, sites.shape[2]))
    framed = reduced.reshape(sites.shape[0], n_sites, n_frames)
    scaler = fit_minmax_on_training(
        framed.reshape(sites.shape[0], n_sites * n_frames),
        float(config["image_features"]["scale_min"]),
        float(config["image_features"]["scale_max"]),
    )
    return SitePulseTransform(
        pca=pca,
        scaler=scaler,
        n_sites=n_sites,
        n_frames=n_frames,
        n_samples_fit_=int(train_maps.shape[0]),
        fit_split_="train",
    )


def fit_dino_code_transform(
    train_maps: np.ndarray,
    config: dict[str, Any],
) -> DinoCodeTransform:
    pooled = train_maps.mean(axis=(1, 2))
    pca = PCA(
        n_components=int(config["image_features"]["pca_dim"]),
        random_state=int(config["seed"]),
    )
    pca.fit(pooled)
    return DinoCodeTransform(
        pca=pca,
        n_samples_fit_=int(train_maps.shape[0]),
        fit_split_="train",
    )


def flatten_pulses(site_rates: np.ndarray) -> np.ndarray:
    return site_rates.reshape(site_rates.shape[0], -1).astype(np.float32)


def flatten_binned_spikes(binned: np.ndarray) -> np.ndarray:
    return binned.reshape(binned.shape[0], -1).astype(np.float32)
