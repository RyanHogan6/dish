#!/usr/bin/env python3
"""Gate 3b: 8-photo post-offset memory curve on held-out THINGS-EEG2 test photos.

Runs the pre-registered 8-photo discrimination curve across post-offset delays
[0, 50, 100, 300, 1000] ms with record_mode="response" ONLY (zero stimulus-period
bins), including connections_off, shuffled-label, and matched-strength random
controls. Writes incremental checkpoints under results/round3/memory_checkpoints/,
live updates to results/round3/memory_progress.md and results/round3/round3_memory.json,
and the final verdict to results/round3/GATE3B.md. Does NOT start Gate 3c.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data.things_eeg2 import ImageRecord, _records_from_metadata, load_metadata
from src.encoders.factory import build_encoder
from src.round3_memory import (
    get_git_commit_hash,
    run_memory_experiment,
    select_memory_photos,
)
from src.spatiotemporal import cache_patch_maps, fit_site_pulse_transform


def _guard_no_standins(config: dict[str, Any]) -> None:
    if str(config["dataset"]["name"]) != "things-eeg2":
        raise RuntimeError(
            "Gate 3b must use THINGS-EEG2 photos, not a stand-in image set"
        )


def _load_things_image_records(
    config: dict[str, Any],
) -> tuple[list[ImageRecord], list[ImageRecord]]:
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
    test_images = _records_from_metadata(
        "test",
        list(metadata["test_img_concepts"]),
        list(metadata["test_img_files"]),
        extracted / ds["test_images_dirname"],
    )
    if len(train_images) != int(ds["n_train_images"]):
        raise ValueError(
            f"Expected {ds['n_train_images']} training photos, got {len(train_images)}"
        )
    if len(test_images) != int(ds["n_test_images"]):
        raise ValueError(
            f"Expected {ds['n_test_images']} test photos, got {len(test_images)}"
        )
    return train_images, test_images


def _build_selected_photo_pulses(
    config: dict[str, Any],
    train_images: list[ImageRecord],
    test_images: list[ImageRecord],
    photo_indices: list[int],
    pulses_path: str | Path | None = None,
) -> np.ndarray:
    if pulses_path is not None:
        arr = np.load(Path(pulses_path)).astype(np.float32)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D pulses array at {pulses_path}, got {arr.shape}")
        if arr.shape[0] == len(photo_indices):
            return arr
        if arr.shape[0] == len(test_images):
            return arr[np.asarray(photo_indices, dtype=np.int64)]
        raise ValueError(
            f"Pulses array at {pulses_path} has first dim {arr.shape[0]}; "
            f"expected {len(photo_indices)} or {len(test_images)}"
        )

    cache_dir = resolve_path(config, "cache_dir")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_name = str(config["encoder"]["cache_filename"])
    train_map_path = cache_dir / f"train_{cache_name}"
    test_map_path = cache_dir / f"test_{cache_name}"

    pool_rows = int(config["stimulus"]["pool_rows"])
    pool_cols = int(config["stimulus"]["pool_cols"])
    feat_dim = int(config["encoder"]["feature_dim"])
    layer_index = int(config["encoder"]["mid_layer_index"])

    train_expected = (len(train_images), pool_rows, pool_cols, feat_dim)
    test_expected = (len(test_images), pool_rows, pool_cols, feat_dim)

    if train_map_path.is_file() and test_map_path.is_file():
        print("load cached DINOv3 mid-layer patch maps", flush=True)
        train_maps = np.load(train_map_path)
        test_maps = np.load(test_map_path)
        if train_maps.shape != train_expected or test_maps.shape != test_expected:
            raise ValueError(
                f"Cached map shapes {train_maps.shape}/{test_maps.shape} != "
                f"{train_expected}/{test_expected}"
            )
    else:
        print("encode DINOv3 mid-layer patch maps", flush=True)
        encoder = build_encoder(config)
        train_maps = cache_patch_maps(
            train_map_path,
            encoder,
            [rec.path for rec in train_images],
            train_expected,
            layer_index,
            pool_rows,
            pool_cols,
        )
        test_maps = cache_patch_maps(
            test_map_path,
            encoder,
            [rec.path for rec in test_images],
            test_expected,
            layer_index,
            pool_rows,
            pool_cols,
        )

    # Fit PCA and min-max scaling strictly on training photos only.
    print("fit site pulse transform on training maps only", flush=True)
    pulse_transform = fit_site_pulse_transform(train_maps, config)
    selected_test_maps = test_maps[np.asarray(photo_indices, dtype=np.int64)]
    selected_pulses = pulse_transform.transform(selected_test_maps)
    del train_maps, test_maps
    return selected_pulses


def run_round3_memory(
    config_path: str | Path = ROOT / "configs" / "round3_memory.yaml",
    *,
    device: str = "auto",
    results_dir: str | Path | None = None,
    pulses_path: str | Path | None = None,
    on_checkpoint: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Callable entrypoint for CLI and Modal runners (with optional on_checkpoint)."""
    config = load_config(config_path)
    _guard_no_standins(config)
    mem = config["round3_memory"]
    if str(mem.get("record_mode", "response")) != "response":
        raise ValueError("Gate 3b requires record_mode='response'")

    train_images, test_images = _load_things_image_records(config)
    photo_indices, selected_photos = select_memory_photos(
        test_images,
        photo_indices=mem.get("photo_indices"),
        n_photos=int(mem["n_photos"]),
    )
    selected_pulses = _build_selected_photo_pulses(
        config,
        train_images,
        test_images,
        photo_indices,
        pulses_path=pulses_path,
    )

    out_dir = (
        Path(results_dir).resolve()
        if results_dir is not None
        else resolve_path(config, "results_dir") / "round3"
    )
    commit = get_git_commit_hash(ROOT)
    return run_memory_experiment(
        config=config,
        photo_pulses=selected_pulses,
        selected_photos=selected_photos,
        results_dir=out_dir,
        device=device,
        on_checkpoint=on_checkpoint,
        git_commit=commit,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Gate 3b: 8-photo post-offset memory curve on THINGS-EEG2."
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "round3_memory.yaml"),
        help="Path to round3_memory YAML config.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Simulation device (auto prefers CUDA when available).",
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Optional override for output directory (defaults to results/round3).",
    )
    parser.add_argument(
        "--pulses-path",
        default=None,
        help="Optional precomputed test pulses .npy file (8 or 200 x frames x sites).",
    )
    args = parser.parse_args()

    report = run_round3_memory(
        config_path=args.config,
        device=args.device,
        results_dir=args.results_dir,
        pulses_path=args.pulses_path,
    )
    verdict = report["verdict"]
    print(
        json.dumps(
            {
                "decision": verdict["decision"],
                "round3c_allowed": verdict["round3c_allowed"],
                "round3c_started": verdict["round3c_started"],
                "network_level_memory": verdict["network_level_memory"],
                "memory_attribution": verdict["memory_attribution"],
                "passing_delays_ms": verdict["passing_delays_ms"],
                "shuffled_control_ok": verdict["shuffled_control_ok"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
