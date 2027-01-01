#!/usr/bin/env python3
"""Score published paper metrics on local THINGS-EEG2 or DAVIS data.

Kagan Pong runs on the simulated dish and needs no dataset.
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
from src.kagan_pong import run_kagan_comparison
from src.paper_comparisons import (
    davis_paths_ready,
    fit_mask_readout,
    guard_no_standins,
    load_davis_frames,
    load_davis_masks,
    load_davis_split,
    local_data_status,
    maps_as_4d,
    mean_davis_rows,
    predict_masks,
    reconstruction_targets_from_records,
    resize_mask,
    score_davis_copy_baseline,
    score_davis_readout_sequence,
    score_gifford,
    score_li,
    score_song,
    simulate_condition_spikes,
    things_paths_ready,
)
from src.paper_metrics import flatten_window, window_indices
from src.spatiotemporal import cache_patch_maps, fit_site_pulse_transform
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
        int(stim["pool_rows"]),
        int(stim["pool_cols"]),
        int(encoder_cfg["feature_dim"]),
    )
    test_shape = (
        int(config["dataset"]["n_test_images"]),
        int(stim["pool_rows"]),
        int(stim["pool_cols"]),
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
    payload = {
        "status": "scored_no_dish",
        "fit_split": "train",
        "n_train": int(train_x.shape[0]),
        "n_test": int(test_x.shape[0]),
        "run_dish": bool(config["paper_comparisons"]["run_dish"]),
        "no_dish": no_dish,
    }
    if not config["paper_comparisons"]["run_dish"]:
        payload["note"] = "run_dish is false, so only the no-dish control was scored."
        return payload
    train_maps_4d = maps_as_4d(train_maps, config)
    test_maps_4d = maps_as_4d(test_maps, config)
    pulse_transform = fit_site_pulse_transform(train_maps_4d, config)
    if pulse_transform.fit_split_ != "train":
        raise RuntimeError("Pulse transform was not fit on the training split")
    train_pulses = pulse_transform.transform(train_maps_4d)
    test_pulses = pulse_transform.transform(test_maps_4d)
    dish_scores = {}
    for condition in ("connections_off", "scale_1.00"):
        train_spikes, train_fire = simulate_condition_spikes(config, train_pulses, condition)
        test_spikes, test_fire = simulate_condition_spikes(config, test_pulses, condition)
        dish_scores[condition] = {
            "train_fire": train_fire,
            "test_fire": test_fire,
            "gifford": score_gifford(
                train_spikes,
                dataset.train_eeg.data,
                test_spikes,
                dataset.test_eeg.data,
                times,
                config,
            ),
            "song": score_song(train_spikes, train_x, test_spikes, test_x, config),
            "li": score_li(train_spikes, train_images, test_spikes, test_images, config),
        }
    payload["status"] = "scored_dish"
    payload["connections_off"] = dish_scores["connections_off"]
    payload["scale_1.00"] = dish_scores["scale_1.00"]
    payload["note"] = (
        "No-dish uses image codes. Dish conditions fit every readout on training spikes only."
    )
    return payload


def _encode_davis_frames(config: dict, paths: list[Path], cache_path: Path) -> np.ndarray:
    stim = config["stimulus"]
    encoder_cfg = config["encoder"]
    expected = (
        len(paths),
        int(stim["pool_rows"]),
        int(stim["pool_cols"]),
        int(encoder_cfg["feature_dim"]),
    )
    if cache_path.is_file():
        cached = np.load(cache_path)
        if cached.shape == expected:
            return cached
    weights = Path(config["_root"]) / config["encoder"]["checkpoint_path"]
    env_path = os.environ.get(config["encoder"]["checkpoint_env_var"], "").strip()
    if not weights.is_file() and not (env_path and Path(env_path).is_file()):
        raise FileNotFoundError(
            "DAVIS frames are local, but DINOv3 weights are not. Nothing was downloaded."
        )
    from src.encoders.factory import build_encoder

    encoder = build_encoder(config)
    return cache_patch_maps(
        cache_path,
        encoder,
        paths,
        expected,
        int(encoder_cfg["mid_layer_index"]),
        int(stim["pool_rows"]),
        int(stim["pool_cols"]),
    )


def _davis_sequence_arrays(
    config: dict,
    root: Path,
    sequence: str,
    image_set: str,
    mask_size: int,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    frames = load_davis_frames(root, sequence, image_set)
    masks = load_davis_masks(root, sequence, image_set)
    if len(frames) != len(masks):
        raise ValueError(f"{sequence} frame/mask count mismatch")
    cache = (
        resolve_path(config, "cache_dir")
        / "davis"
        / f"{sequence}_{config['encoder']['cache_filename']}"
    )
    maps = _encode_davis_frames(config, frames, cache)
    small = np.stack([resize_mask(mask, mask_size) for mask in masks], axis=0)
    return maps, small.astype(np.float64), masks


def run_davis(config: dict) -> dict:
    root = Path(config["_root"]) / config["paths"]["davis_dir"]
    split = str(config["paper_comparisons"]["davis_split"])
    train_split = str(config["paper_comparisons"]["davis_train_split"])
    image_set = str(config["paper_comparisons"]["davis_image_set"])
    mask_size = int(config["paper_comparisons"]["davis_mask_size"])
    eval_sequences = load_davis_split(root, split)
    baseline = score_davis_copy_baseline(root, eval_sequences, image_set)
    payload = {
        "status": "scored_copy_first_mask",
        "fit_split": "none_for_copy_baseline",
        "copy_first_mask": {
            "J": baseline["J"],
            "F": baseline["F"],
            "J_and_F": baseline["J_and_F"],
            "n_sequences": baseline["n_sequences"],
        },
        "published": baseline["published"],
        "run_dish": bool(config["paper_comparisons"]["run_dish"]),
    }
    if not config["paper_comparisons"]["run_dish"]:
        payload["note"] = "run_dish is false, so only the copy-first-mask control was scored."
        return payload
    train_sequences = load_davis_split(root, train_split)
    train_maps = []
    train_masks = []
    for name in train_sequences:
        maps, small, _ = _davis_sequence_arrays(config, root, name, image_set, mask_size)
        train_maps.append(maps)
        train_masks.append(small)
    train_maps_4d = np.concatenate(train_maps, axis=0)
    train_mask_flat = np.concatenate(train_masks, axis=0)
    pulse_transform = fit_site_pulse_transform(train_maps_4d, config)
    if pulse_transform.fit_split_ != "train":
        raise RuntimeError("DAVIS pulse transform was not fit on training sequences")
    train_pulses = pulse_transform.transform(train_maps_4d)
    dish_scores = {}
    for condition in ("connections_off", "scale_1.00"):
        train_spikes, train_fire = simulate_condition_spikes(config, train_pulses, condition)
        readout = fit_mask_readout(train_spikes, train_mask_flat, config)
        if readout["fit_split"] != "train":
            raise RuntimeError("DAVIS mask readout was not fit on training sequences")
        rows = []
        fires = []
        for name in eval_sequences:
            maps, _, gt_masks = _davis_sequence_arrays(
                config, root, name, image_set, mask_size
            )
            pulses = pulse_transform.transform(maps)
            spikes, fire = simulate_condition_spikes(config, pulses, condition)
            pred_small = predict_masks(readout, spikes)
            row = score_davis_readout_sequence(gt_masks, pred_small)
            row["sequence"] = name
            rows.append(row)
            fires.append(fire)
        summary = mean_davis_rows(rows)
        summary["train_fire"] = train_fire
        summary["eval_fire"] = float(np.mean(fires)) if fires else 0.0
        summary["fit_split"] = "train"
        summary["sequences"] = rows
        dish_scores[condition] = summary
    payload["status"] = "scored_dish_masks"
    payload["connections_off"] = dish_scores["connections_off"]
    payload["scale_1.00"] = dish_scores["scale_1.00"]
    payload["note"] = (
        "Copy-first-mask stays the control. Mask readouts fit on DAVIS training sequences only."
    )
    return payload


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
        "kagan": run_kagan_comparison(config),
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
