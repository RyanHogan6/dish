#!/usr/bin/env python3
"""Video scaling and inhibition follow-up on THINGS-EEG2 photos.

Writes results/video_scaling/VIDEO_SCALING.md and video_scaling.json.
Does not overwrite results/video_benchmark/.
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

from scripts.run_video_benchmark import (
    _guard_no_standins,
    _labels_task_a,
    _labels_task_b,
    _load_train_images,
    _render_and_encode_motion,
    _sequence_maps,
    _unique_photo_maps,
)
from src.config import load_config, resolve_path
from src.encoders.factory import build_encoder
from src.spatiotemporal import fit_site_pulse_transform
from src.video_benchmark import (
    assert_no_photo_leakage,
    build_memory_sequences,
    build_motion_clips,
    final_frame_direction_balance,
    maps_to_video_pulses,
    resolve_git_commit,
    select_panel_concepts,
    split_panel_photos,
)
from src.video_scaling import run_video_scaling_from_pulses


def run_video_scaling(
    config_path: str | Path = ROOT / "configs" / "video_scaling.yaml",
    *,
    device: str = "auto",
    results_dir: str | Path | None = None,
    on_checkpoint: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    _guard_no_standins(config)
    vb = config["video_benchmark"]
    train_images = _load_train_images(config)
    concepts = select_panel_concepts(
        train_images,
        n_concepts=int(vb["n_concepts"]),
        photos_per_concept=int(vb["n_train_photos_per_concept"])
        + int(vb["n_test_photos_per_concept"]),
    )
    split = split_panel_photos(
        train_images,
        concepts,
        n_train=int(vb["n_train_photos_per_concept"]),
        n_test=int(vb["n_test_photos_per_concept"]),
    )
    train_seqs = build_memory_sequences(
        split["train_photos"],
        concepts,
        n_sequences=int(vb["n_train_sequences"]),
        n_frames=int(vb["n_video_frames"]),
        seed=int(config["seed"]) + 101,
    )
    test_seqs = build_memory_sequences(
        split["test_photos"],
        concepts,
        n_sequences=int(vb["n_test_sequences"]),
        n_frames=int(vb["n_video_frames"]),
        seed=int(config["seed"]) + 202,
    )
    train_clips = build_motion_clips(
        split["train_photos"],
        concepts,
        n_clips=int(vb["n_train_clips"]),
        seed=int(config["seed"]) + 303,
    )
    test_clips = build_motion_clips(
        split["test_photos"],
        concepts,
        n_clips=int(vb["n_test_clips"]),
        seed=int(config["seed"]) + 404,
    )
    assert_no_photo_leakage(
        split["train_ids"],
        split["test_ids"],
        train_clip_ids=[seq["image_ids"] for seq in train_seqs]
        + [[clip["image_id"]] for clip in train_clips],
        test_clip_ids=[seq["image_ids"] for seq in test_seqs]
        + [[clip["image_id"]] for clip in test_clips],
    )

    cache_dir = resolve_path(config, "cache_dir")
    cache_dir.mkdir(parents=True, exist_ok=True)
    encoder = build_encoder(config)
    train_maps = _unique_photo_maps(
        split["train_photos"],
        encoder,
        config,
        cache_dir / "video_benchmark_train_panel_maps.npy",
    )
    test_maps = _unique_photo_maps(
        split["test_photos"],
        encoder,
        config,
        cache_dir / "video_benchmark_test_panel_maps.npy",
    )
    train_motion_maps = _render_and_encode_motion(train_clips, encoder, config)
    test_motion_maps = _render_and_encode_motion(test_clips, encoder, config)
    n_video = int(vb["n_video_frames"])
    train_fit_maps = np.concatenate(
        [
            np.stack([train_maps[rec.image_id] for rec in split["train_photos"]], axis=0),
            train_motion_maps,
        ],
        axis=0,
    )
    pulse_transform = fit_site_pulse_transform(train_fit_maps, config)
    if pulse_transform.fit_split_ != "train":
        raise RuntimeError("Pulse transform was not fit on the training split")

    task_a_train = maps_to_video_pulses(
        _sequence_maps(train_seqs, train_maps), pulse_transform, len(train_seqs), n_video
    )
    task_a_test = maps_to_video_pulses(
        _sequence_maps(test_seqs, test_maps), pulse_transform, len(test_seqs), n_video
    )
    task_b_train = maps_to_video_pulses(
        train_motion_maps, pulse_transform, len(train_clips), n_video
    )
    task_b_test = maps_to_video_pulses(
        test_motion_maps, pulse_transform, len(test_clips), n_video
    )
    balance = final_frame_direction_balance(train_clips + test_clips)
    if not balance["balanced"]:
        raise RuntimeError(f"Task B final-frame directions are not balanced: {balance}")

    out_dir = (
        Path(results_dir).resolve()
        if results_dir is not None
        else resolve_path(config, "results_dir") / "video_scaling"
    )
    return run_video_scaling_from_pulses(
        config,
        task_a_train=task_a_train,
        task_a_test=task_a_test,
        task_a_train_labels=_labels_task_a(train_seqs),
        task_a_test_labels=_labels_task_a(test_seqs),
        task_b_train=task_b_train,
        task_b_test=task_b_test,
        task_b_train_labels=_labels_task_b(train_clips),
        task_b_test_labels=_labels_task_b(test_clips),
        results_dir=out_dir,
        device=device,
        git_commit=resolve_git_commit(None, ROOT),
        protocol_extra={
            "concepts": concepts,
            "task_b_balance": balance,
            "pulse_fit_split": pulse_transform.fit_split_,
        },
        on_checkpoint=on_checkpoint,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the video scaling and inhibition follow-up.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "video_scaling.yaml"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--results-dir", default=None)
    args = parser.parse_args()
    report = run_video_scaling(
        config_path=args.config,
        device=args.device,
        results_dir=args.results_dir,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "seconds": report["seconds"],
                "gpu_cost_usd": report["gpu_cost_usd"],
                "git_commit": report["git_commit"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
