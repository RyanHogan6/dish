#!/usr/bin/env python3
"""THINGS-EEG2 category-recognition benchmark on the simulated dish.

Loads cached DINOv3 maps and 64x64 pixel photos when present, otherwise encodes
from the THINGS-EEG2 training photographs already on disk. Does not download
the dataset. Writes results/category_benchmark/.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_vae_baseline import _load_resized
from src.category_benchmark import run_category_benchmark_experiment
from src.config import load_config, resolve_path
from src.data.things_eeg2 import ImageRecord, _records_from_metadata, load_metadata
from src.encoders.factory import build_encoder
from src.spatiotemporal import cache_patch_maps


def _guard_no_standins(config: dict[str, Any]) -> None:
    if str(config.get("dataset", {}).get("name")) != "things-eeg2":
        raise RuntimeError("Category benchmark must use THINGS-EEG2, not a stand-in dataset")
    forbidden = [str(x).lower() for x in config.get("dataset", {}).get("forbidden_standins", [])]
    if "mnist" not in forbidden or "digits" not in forbidden:
        raise RuntimeError("Category benchmark config must forbid MNIST/digits stand-ins")


def _load_train_image_records(config: dict[str, Any]) -> list[ImageRecord]:
    raw = resolve_path(config, "raw_dir")
    extracted = resolve_path(config, "extracted_dir")
    ds = config["dataset"]
    metadata = load_metadata(raw / ds["metadata_filename"])
    train_images = _records_from_metadata(
        "train",
        list(metadata["train_img_concepts"]),
        list(metadata["train_img_files"]),
        extracted / ds["training_images_dirname"],
    )
    if len(train_images) != int(ds["n_train_images"]):
        raise ValueError(
            f"Expected {ds['n_train_images']} training photos, got {len(train_images)}"
        )
    return train_images


def _load_pixel_features(config: dict[str, Any], train_paths: list[Path]) -> np.ndarray:
    results_dir = resolve_path(config, "results_dir")
    cache_dirname = str(
        config["category_benchmark"].get("pixel_cache_dirname", "vae_cache")
    )
    cache_dir = results_dir / cache_dirname
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_cache = cache_dir / "train_64.npy"
    n_train = len(train_paths)
    image_size = int(config["category_benchmark"].get("pixel_image_size", 64))
    expected = (n_train, image_size, image_size, 3)
    if train_cache.is_file():
        cached = np.load(train_cache)
        if cached.shape == expected:
            print(f"load cached 64x64 training photos from {train_cache}", flush=True)
            return (cached.reshape(n_train, -1).astype(np.float32)) / 255.0
    print("cache 64x64 training photos", flush=True)
    images = _load_resized(train_paths)
    if images.shape != expected:
        raise ValueError(f"Pixel cache shape {images.shape} != {expected}")
    np.save(train_cache, images)
    return (images.reshape(n_train, -1).astype(np.float32)) / 255.0


def _load_dino_maps(config: dict[str, Any], train_paths: list[Path]) -> np.ndarray:
    cache_dir = resolve_path(config, "cache_dir")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_name = str(config["encoder"]["cache_filename"])
    train_path = cache_dir / f"train_{cache_name}"
    pool_rows = int(config["stimulus"]["pool_rows"])
    pool_cols = int(config["stimulus"]["pool_cols"])
    mid_channels = int(config["encoder"].get("feature_dim", 384))
    expected = (len(train_paths), pool_rows, pool_cols, mid_channels)
    if train_path.is_file():
        maps = np.load(train_path)
        if maps.shape == expected:
            print(f"load cached DINOv3 maps from {train_path}", flush=True)
            return maps.astype(np.float32)
    print("encode DINOv3 mid-layer maps for category benchmark", flush=True)
    encoder = build_encoder(config)
    maps = cache_patch_maps(
        train_path,
        encoder,
        train_paths,
        expected,
        int(config["encoder"]["mid_layer_index"]),
        pool_rows,
        pool_cols,
    )
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return maps.astype(np.float32)


def run_category_benchmark(
    config_path: str | Path | dict[str, Any] = ROOT / "configs" / "category_benchmark.yaml",
    *,
    device: str = "auto",
    results_dir: str | Path | None = None,
    on_checkpoint: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    config = (
        copy.deepcopy(config_path)
        if isinstance(config_path, dict)
        else load_config(config_path)
    )
    _guard_no_standins(config)
    cfg = config["category_benchmark"]
    out_dir = (
        Path(results_dir).resolve()
        if results_dir is not None
        else resolve_path(config, "results_dir") / str(cfg.get("results_subdir", "category_benchmark"))
    )

    print("load THINGS-EEG2 training photo records", flush=True)
    train_images = _load_train_image_records(config)
    train_paths = [record.path for record in train_images]

    feature_cache: dict[str, np.ndarray] = {}

    def _feature_loader(kind: str) -> np.ndarray:
        if kind in feature_cache:
            return feature_cache[kind]
        if kind == "pixel_pca":
            feature_cache[kind] = _load_pixel_features(config, train_paths)
        elif kind == "dinov3_mid_patch_maps":
            feature_cache[kind] = _load_dino_maps(config, train_paths)
        else:
            raise ValueError(f"Unknown category-benchmark feature kind {kind!r}")
        return feature_cache[kind]

    return run_category_benchmark_experiment(
        config=config,
        records=train_images,
        feature_loader=_feature_loader,
        results_dir=out_dir,
        device=device,
        on_checkpoint=on_checkpoint,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the THINGS-EEG2 category-recognition dish benchmark."
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "category_benchmark.yaml"),
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.limit is not None:
        raise RuntimeError("Category benchmark uses selected THINGS-EEG2 panels, not --limit")
    summary = run_category_benchmark(
        config_path=args.config,
        device=args.device,
        results_dir=args.results_dir,
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "completed_units": summary["completed_units"],
                "total_units": summary["total_units"],
                "results_dir": summary["results_dir"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
