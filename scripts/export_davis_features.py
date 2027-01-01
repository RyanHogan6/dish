#!/usr/bin/env python3
"""Encode local DAVIS 2017 frames into a feature pack for Modal.

Reads JPEG frames from the desktop data folder. Writes only mid-layer
maps and labels under data/cache/davis_continuous/. Does not upload.
Does not copy video files. EEG claims stay on THINGS-EEG2.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_davis_continuous import _encode_streams, _guard
from src.config import load_config
from src.davis_continuous import build_stream_index, default_feature_dir, write_feature_pack
from src.data.davis2017 import load_split
from src.encoders.factory import build_encoder


def export_davis_features(
    config_path: str | Path = ROOT / "configs" / "davis_continuous.yaml",
    *,
    features_dir: str | Path | None = None,
    encoder=None,
) -> dict:
    config = load_config(config_path)
    _guard(config)
    n_stream = int(config["davis_continuous"]["n_stream_frames"])
    train_rows = build_stream_index(
        load_split(config, str(config["dataset"]["train_split"])), n_stream
    )
    test_rows = build_stream_index(
        load_split(config, str(config["dataset"]["test_split"])), n_stream
    )
    encoder = encoder if encoder is not None else build_encoder(config)
    train_maps = _encode_streams(train_rows, encoder, config)
    test_maps = _encode_streams(test_rows, encoder, config)
    out_dir = Path(features_dir) if features_dir is not None else default_feature_dir(config)
    write_feature_pack(
        out_dir,
        train_maps=train_maps,
        test_maps=test_maps,
        train_rows=train_rows,
        test_rows=test_rows,
        config=config,
    )
    return {
        "features_dir": str(out_dir),
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "n_stream_frames": n_stream,
        "contains_frames": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Encode desktop DAVIS frames into a features-only pack."
    )
    parser.add_argument("--config", default=str(ROOT / "configs" / "davis_continuous.yaml"))
    parser.add_argument("--features-dir", default=None)
    args = parser.parse_args()
    report = export_davis_features(args.config, features_dir=args.features_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
