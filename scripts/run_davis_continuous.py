#!/usr/bin/env python3
"""Run the DAVIS 2017 continuous dish stream.

Desktop runs can encode local DAVIS frames. Modal runs must pass a
precomputed feature pack and never read video files. EEG claims stay on
THINGS-EEG2. Writes results/davis_continuous/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.davis_continuous import (
    build_stream_index,
    fit_train_pulse_transform,
    labels_from_streams,
    load_feature_pack,
    pulses_from_maps,
    run_davis_continuous_from_pulses,
)
from src.data.davis2017 import load_split
from src.encoders.factory import build_encoder
from src.video_benchmark import resolve_git_commit


def _guard(config: dict) -> None:
    if str(config["dataset"]["name"]) != "davis-2017":
        raise RuntimeError("DAVIS continuous experiment must use DAVIS 2017")
    forbidden = [str(item).lower() for item in config["dataset"].get("forbidden_standins", [])]
    if "mnist" not in forbidden:
        raise RuntimeError("DAVIS config must keep stand-in image sets forbidden")


def _encode_streams(rows, encoder, config) -> np.ndarray:
    paths = [path for row in rows for path in row["frame_paths"]]
    maps = encoder.encode_mid_patch_maps(
        paths,
        layer_index=int(config["encoder"]["mid_layer_index"]),
        pool_rows=int(config["stimulus"]["pool_rows"]),
        pool_cols=int(config["stimulus"]["pool_cols"]),
    )
    n_frames = int(config["davis_continuous"]["n_stream_frames"])
    if maps.shape[0] != len(rows) * n_frames:
        # Sequences shorter than n_stream_frames keep their own length; require a fixed length.
        raise RuntimeError(
            "Every DAVIS stream must use the same frame count. "
            "Increase clip length or lower n_stream_frames."
        )
    return maps


def _maps_and_labels_from_local_frames(config: dict) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    n_stream = int(config["davis_continuous"]["n_stream_frames"])
    train_rows = build_stream_index(
        load_split(config, str(config["dataset"]["train_split"])), n_stream
    )
    test_rows = build_stream_index(
        load_split(config, str(config["dataset"]["test_split"])), n_stream
    )
    encoder = build_encoder(config)
    train_maps = _encode_streams(train_rows, encoder, config)
    test_maps = _encode_streams(test_rows, encoder, config)
    return train_maps, test_maps, labels_from_streams(train_rows), labels_from_streams(test_rows)


def run_davis_continuous(
    config_path: str | Path = ROOT / "configs" / "davis_continuous.yaml",
    *,
    device: str = "auto",
    results_dir: str | Path | None = None,
    features_dir: str | Path | None = None,
    git_commit: str | None = None,
) -> dict:
    config = load_config(config_path)
    _guard(config)
    n_stream = int(config["davis_continuous"]["n_stream_frames"])
    if features_dir is not None:
        pack = load_feature_pack(Path(features_dir), config)
        train_maps = pack["train_maps"]
        test_maps = pack["test_maps"]
        train_labels = pack["train_labels"]
        test_labels = pack["test_labels"]
    else:
        train_maps, test_maps, train_labels, test_labels = _maps_and_labels_from_local_frames(config)
    transform = fit_train_pulse_transform(train_maps, config)
    train_pulses = pulses_from_maps(train_maps, transform, int(train_maps.shape[0] // n_stream), n_stream)
    test_pulses = pulses_from_maps(test_maps, transform, int(test_maps.shape[0] // n_stream), n_stream)
    out_dir = (
        Path(results_dir).resolve()
        if results_dir is not None
        else resolve_path(config, "results_dir") / "davis_continuous"
    )
    return run_davis_continuous_from_pulses(
        config,
        train_pulses=train_pulses,
        test_pulses=test_pulses,
        train_labels=train_labels,
        test_labels=test_labels,
        results_dir=out_dir,
        device=device,
        git_commit=resolve_git_commit(git_commit, ROOT),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the DAVIS 2017 continuous dish stream.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "davis_continuous.yaml"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument(
        "--features-dir",
        default=None,
        help="Precomputed DAVIS frame features. Required on Modal. Does not read video files.",
    )
    args = parser.parse_args()
    report = run_davis_continuous(
        args.config,
        device=args.device,
        results_dir=args.results_dir,
        features_dir=args.features_dir,
    )
    print(json.dumps({"status": report["status"], "seconds": report["seconds"]}, indent=2))


if __name__ == "__main__":
    main()
