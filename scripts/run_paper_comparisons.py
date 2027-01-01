#!/usr/bin/env python3
"""Score published paper metrics on local THINGS-EEG2 or DAVIS data.

Does not download. Does not launch Modal. Does not touch the N=16384
video-scaling run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.checkpoint import atomic_write_json, atomic_write_text
from src.config import load_config, resolve_path
from src.data.things_eeg2 import load_things_eeg2
from src.paper_comparisons import (
    davis_paths_ready,
    guard_no_standins,
    load_davis_split,
    local_data_status,
    reconstruction_targets_from_records,
    score_davis_copy_baseline,
    score_gifford,
    score_li,
    score_song,
    things_paths_ready,
)
from src.paper_metrics import flatten_window, window_indices
from src.spatiotemporal import cache_patch_maps
from src.stimulus import fit_image_transform


def _flatten_maps(maps: np.ndarray) -> np.ndarray:
    values = np.asarray(maps, dtype=np.float64)
    return values.reshape(values.shape[0], -1)


def _image_codes(train_maps: np.ndarray, test_maps: np.ndarray, config: dict):
    train_flat = _flatten_maps(train_maps)
    test_flat = _flatten_maps(test_maps)
    transform = fit_image_transform(
        train_flat,
        int(config["image_features"]["pca_dim"]),
        float(config["image_features"]["scale_min"]),
        float(config["image_features"]["scale_max"]),
        int(config["seed"]),
    )
    return transform.transform(train_flat), transform.transform(test_flat)


def _local_maps(config: dict, dataset) -> tuple[np.ndarray, np.ndarray] | None:
    cache_dir = resolve_path(config, "cache_dir")
    train_cache = cache_dir / f"train_{config['encoder']['cache_filename']}"
    test_cache = cache_dir / f"test_{config['encoder']['cache_filename']}"
    if train_cache.is_file() and test_cache.is_file():
        return np.load(train_cache), np.load(test_cache)
    weights = Path(config["_root"]) / config["encoder"]["checkpoint_path"]
    env_path = os.environ.get(config["encoder"]["checkpoint_env_var"], "").strip()
    if not weights.is_file() and not (env_path and Path(env_path).is_file()):
        return None
    from src.encoders.factory import build_encoder

    encoder = build_encoder(config)
    stim = config["stimulus"]
    encoder_cfg = config["encoder"]
    train_shape = (
        int(config["dataset"]["n_train_images"]),
        int(stim["n_sites"]),
        int(encoder_cfg["feature_dim"]),
    )
    test_shape = (
        int(config["dataset"]["n_test_images"]),
        int(stim["n_sites"]),
        int(encoder_cfg["feature_dim"]),
    )
    train = cache_patch_maps(
        train_cache,
        encoder,
        [record.path for record in dataset.train_images],
        train_shape,
        int(encoder_cfg["mid_layer_index"]),
        int(stim["pool_rows"]),
        int(stim["pool_cols"]),
    )
    test = cache_patch_maps(
        test_cache,
        encoder,
        [record.path for record in dataset.test_images],
        test_shape,
        int(encoder_cfg["mid_layer_index"]),
        int(stim["pool_rows"]),
        int(stim["pool_cols"]),
    )
    return train, test


def _eeg_window_vectors(eeg: np.ndarray, times_s: np.ndarray, config: dict) -> np.ndarray:
    averaged = averaged_eeg_array(eeg)
    times_ms = _times_to_ms(times_s, config)
    index = window_indices(
        times_ms,
        float(config["eeg"]["window_start_ms"]),
        float(config["eeg"]["window_end_ms"]),
    )
    return flatten_window(averaged, index)


def averaged_eeg_array(eeg: np.ndarray) -> np.ndarray:
    values = np.asarray(eeg)
    if values.ndim == 4:
        return values.mean(axis=1)
    return values


def _times_to_ms(times_s: np.ndarray, config: dict) -> np.ndarray:
    times = np.asarray(times_s, dtype=np.float64)
    threshold = float(config["eeg"]["time_unit_seconds_if_max_abs_below"])
    if np.max(np.abs(times)) < threshold:
        return times * 1000.0
    return times


def run_things(config: dict) -> dict:
    dataset = load_things_eeg2(config)
    loaded = _local_maps(config, dataset)
    if loaded is None:
        return {
            "status": "missing_features",
            "detail": "THINGS-EEG2 is present, but DINOv3 features and weights are not local.",
        }
    train_maps, test_maps = loaded
    train_x, test_x = _image_codes(train_maps, test_maps, config)
    times = dataset.test_eeg.times_s
    size = int(config["paper_comparisons"]["reconstruction_size"])
    train_images = reconstruction_targets_from_records(dataset.train_images, size)
    test_images = reconstruction_targets_from_records(dataset.test_images, size)
    train_eeg_x = _eeg_window_vectors(dataset.train_eeg.data, dataset.train_eeg.times_s, config)
    test_eeg_x = _eeg_window_vectors(dataset.test_eeg.data, dataset.test_eeg.times_s, config)
    no_dish = {
        "gifford": score_gifford(
            train_x,
            dataset.train_eeg.data,
            test_x,
            dataset.test_eeg.data,
            times,
            config,
        ),
        "song": score_song(train_eeg_x, train_x, test_eeg_x, test_x, config),
        "li": score_li(train_x, train_images, test_x, test_images, config),
    }
    return {
        "status": "scored_no_dish",
        "fit_split": "train",
        "n_train": int(train_x.shape[0]),
        "n_test": int(test_x.shape[0]),
        "run_dish": bool(config["paper_comparisons"]["run_dish"]),
        "no_dish": no_dish,
        "note": (
            "Dish spike scoring uses the same functions once local spikes exist. "
            "This run scored no-dish features only."
        ),
    }


def run_davis(config: dict) -> dict:
    root = Path(config["_root"]) / config["paths"]["davis_dir"]
    split = str(config["paper_comparisons"]["davis_split"])
    image_set = str(config["paper_comparisons"]["davis_image_set"])
    sequences = load_davis_split(root, split)
    baseline = score_davis_copy_baseline(root, sequences, image_set)
    return {
        "status": "scored_copy_first_mask",
        "fit_split": "none_for_copy_baseline",
        "baseline": {
            "J": baseline["J"],
            "F": baseline["F"],
            "J_and_F": baseline["J_and_F"],
            "n_sequences": baseline["n_sequences"],
        },
        "published": baseline["published"],
        "note": (
            "Copy-first-mask is the semi-supervised DAVIS control. "
            "A dish mask readout can be fit on training sequences with fit_mask_readout."
        ),
    }


def write_report(results_dir: Path, payload: dict) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(results_dir / "paper_comparisons.json", payload)
    lines = [
        "# Paper comparisons",
        "",
        "Local scoring only. No download. No Modal.",
        "",
        f"- THINGS-EEG2 ready: `{payload['data']['things_eeg2_ready']}`",
        f"- DAVIS ready: `{payload['data']['davis_ready']}`",
        f"- Kagan Pong: `{payload['kagan']['status']}`",
        "",
    ]
    if "things" in payload:
        lines.append(f"- THINGS status: `{payload['things'].get('status')}`")
    if "davis" in payload:
        lines.append(f"- DAVIS status: `{payload['davis'].get('status')}`")
    lines.append("")
    atomic_write_text(results_dir / "PAPER_COMPARISONS.md", "\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/paper_comparisons.yaml")
    args = parser.parse_args()
    config = load_config(ROOT / args.config)
    guard_no_standins(config)
    status = local_data_status(config)
    payload = {
        "data": status,
        "kagan": {
            "status": "needs_new_protocol",
            "detail": "DishBrain Pong needs a closed-loop game, not THINGS-EEG2 or DAVIS.",
        },
        "download": False,
        "launch_modal": False,
    }
    if things_paths_ready(status):
        payload["things"] = run_things(config)
    else:
        payload["things"] = {
            "status": "missing_local_data",
            "detail": "THINGS-EEG2 is not on this machine. Nothing was downloaded.",
        }
    if davis_paths_ready(status):
        payload["davis"] = run_davis(config)
    else:
        payload["davis"] = {
            "status": "missing_local_data",
            "detail": "DAVIS masks are not on this machine. Nothing was downloaded.",
        }
    results_dir = resolve_path(config, "results_dir") / "paper_comparisons"
    write_report(results_dir, payload)
    print(json.dumps({k: payload[k] for k in ("data", "kagan", "things", "davis")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
