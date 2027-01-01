#!/usr/bin/env python3
"""Multi-frame video memory and motion-tracking benchmark on THINGS-EEG2 photos.

Streams 4-frame clips continuously through the simulated dish. The main
comparison never resets state between frames. Also scores a disjointed-frame
reset control, mid-recurrence scales, a firing-matched scale_1.00, and a
shorter-frame Task A timing arm. Uses DINOv3 ViT-S/16 concentrated pulses.
Writes results/video_benchmark/VIDEO_BENCHMARK.md and video_benchmark.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data.things_eeg2 import ImageRecord, _records_from_metadata, load_metadata
from src.encoders.factory import build_encoder
from src.spatiotemporal import cache_patch_maps, fit_site_pulse_transform
from src.video_benchmark import (
    assert_no_photo_leakage,
    build_memory_sequences,
    build_motion_clips,
    features_to_video_pulses,
    final_frame_direction_balance,
    fit_pixel_pca_transform,
    maps_to_video_pulses,
    render_motion_clip_frames,
    resolve_git_commit,
    run_video_benchmark_from_pulses,
    select_panel_concepts,
    split_panel_photos,
)


def _guard_no_standins(config: dict[str, Any]) -> None:
    if str(config["dataset"]["name"]) != "things-eeg2":
        raise RuntimeError(
            "Video benchmark must use THINGS-EEG2 photos, not a stand-in image set"
        )


def _load_train_images(config: dict[str, Any]) -> list[ImageRecord]:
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


def _encode_paths_maps(encoder, paths: list[Path], config: dict[str, Any]) -> np.ndarray:
    return encoder.encode_mid_patch_maps(
        paths,
        layer_index=int(config["encoder"]["mid_layer_index"]),
        pool_rows=int(config["stimulus"]["pool_rows"]),
        pool_cols=int(config["stimulus"]["pool_cols"]),
    )


def _unique_photo_maps(
    photos: list[ImageRecord],
    encoder,
    config: dict[str, Any],
    cache_path: Path,
) -> dict[str, np.ndarray]:
    maps = cache_patch_maps(
        cache_path,
        encoder,
        [rec.path for rec in photos],
        (
            len(photos),
            int(config["stimulus"]["pool_rows"]),
            int(config["stimulus"]["pool_cols"]),
            int(config["encoder"]["feature_dim"]),
        ),
        int(config["encoder"]["mid_layer_index"]),
        int(config["stimulus"]["pool_rows"]),
        int(config["stimulus"]["pool_cols"]),
    )
    return {rec.image_id: maps[i] for i, rec in enumerate(photos)}


def _sequence_maps(
    sequences: list[dict[str, Any]],
    maps_by_id: dict[str, np.ndarray],
) -> np.ndarray:
    rows = []
    for seq in sequences:
        for image_id in seq["image_ids"]:
            rows.append(maps_by_id[image_id])
    return np.stack(rows, axis=0)


def _render_and_encode_motion(
    clips: list[dict[str, Any]],
    encoder,
    config: dict[str, Any],
) -> np.ndarray:
    vb = config["video_benchmark"]
    canvas_rgb = tuple(int(v) for v in vb["canvas_rgb"])
    images: list[Image.Image] = []
    for clip in clips:
        with Image.open(clip["path"]) as photo:
            frames = render_motion_clip_frames(
                photo,
                str(clip["direction"]),
                (int(clip["final_center"][0]), int(clip["final_center"][1])),
                n_frames=int(vb["n_video_frames"]),
                canvas_size=int(vb["canvas_size"]),
                object_size=int(vb["object_size"]),
                step_px=int(vb["step_px"]),
                canvas_rgb=canvas_rgb,
            )
        images.extend(frames)
    maps = encoder.encode_mid_patch_maps_from_images(
        images,
        layer_index=int(config["encoder"]["mid_layer_index"]),
        pool_rows=int(config["stimulus"]["pool_rows"]),
        pool_cols=int(config["stimulus"]["pool_cols"]),
    )
    for image in images:
        image.close()
    return maps


def _pixel_features_from_paths(paths: list[Path], image_size: int) -> np.ndarray:
    rows = []
    for path in paths:
        with Image.open(path) as image:
            arr = np.asarray(
                image.convert("RGB").resize((image_size, image_size)),
                dtype=np.float32,
            )
        rows.append(arr.reshape(-1) / 255.0)
    return np.stack(rows, axis=0)


def _pixel_features_from_images(images: list[Image.Image], image_size: int) -> np.ndarray:
    rows = []
    for image in images:
        arr = np.asarray(
            image.convert("RGB").resize((image_size, image_size)),
            dtype=np.float32,
        )
        rows.append(arr.reshape(-1) / 255.0)
    return np.stack(rows, axis=0)


def _labels_task_a(sequences: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    return {
        "t": np.asarray([seq["label_t"] for seq in sequences], dtype=np.int64),
        "t1": np.asarray([seq["label_t1"] for seq in sequences], dtype=np.int64),
        "t2": np.asarray([seq["label_t2"] for seq in sequences], dtype=np.int64),
    }


def _labels_task_b(clips: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    return {
        "direction": np.asarray([clip["direction_index"] for clip in clips], dtype=np.int64),
        "quadrant": np.asarray([clip["quadrant"] for clip in clips], dtype=np.int64),
        "identity": np.asarray([clip["identity"] for clip in clips], dtype=np.int64),
    }


def run_video_benchmark(
    config_path: str | Path = ROOT / "configs" / "video_benchmark.yaml",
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
    print("encode panel photos with DINOv3 mid-layer maps", flush=True)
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

    print("encode Task B motion frames", flush=True)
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
    print("fit site_pulse_transform on training photos and training clip frames only", flush=True)
    pulse_transform = fit_site_pulse_transform(train_fit_maps, config)
    if pulse_transform.fit_split_ != "train":
        raise RuntimeError("Pulse transform was not fit on the training split")

    train_seq_maps = _sequence_maps(train_seqs, train_maps)
    test_seq_maps = _sequence_maps(test_seqs, test_maps)
    task_a_train_pulses = maps_to_video_pulses(
        train_seq_maps, pulse_transform, len(train_seqs), n_video
    )
    task_a_test_pulses = maps_to_video_pulses(
        test_seq_maps, pulse_transform, len(test_seqs), n_video
    )
    task_b_train_pulses = maps_to_video_pulses(
        train_motion_maps, pulse_transform, len(train_clips), n_video
    )
    task_b_test_pulses = maps_to_video_pulses(
        test_motion_maps, pulse_transform, len(test_clips), n_video
    )

    gaps = [int(g) for g in vb["gaps_ms"]]
    task_a_train = {gap: task_a_train_pulses for gap in gaps}
    task_a_test = {gap: task_a_test_pulses for gap in gaps}

    extra_no_dish = None
    if bool(vb.get("include_pixel_pca", False)):
        print("fit pixel_pca control on training frames only", flush=True)
        image_size = int(config["encoder"]["image_size"])
        train_photo_px = _pixel_features_from_paths(
            [rec.path for rec in split["train_photos"]], image_size
        )
        canvas_rgb = tuple(int(v) for v in vb["canvas_rgb"])
        train_motion_images: list[Image.Image] = []
        test_motion_images: list[Image.Image] = []
        for clip, bucket in ((train_clips, train_motion_images), (test_clips, test_motion_images)):
            for item in clip:
                with Image.open(item["path"]) as photo:
                    frames = render_motion_clip_frames(
                        photo,
                        str(item["direction"]),
                        (int(item["final_center"][0]), int(item["final_center"][1])),
                        n_frames=n_video,
                        canvas_size=int(vb["canvas_size"]),
                        object_size=int(vb["object_size"]),
                        step_px=int(vb["step_px"]),
                        canvas_rgb=canvas_rgb,
                    )
                bucket.extend(frames)
        train_motion_px = _pixel_features_from_images(train_motion_images, image_size)
        test_motion_px = _pixel_features_from_images(test_motion_images, image_size)
        pixel_tf = fit_pixel_pca_transform(
            np.concatenate([train_photo_px, train_motion_px], axis=0),
            config,
        )
        train_seq_px = _pixel_features_from_paths(
            [Path(p) for seq in train_seqs for p in seq["paths"]], image_size
        )
        test_seq_px = _pixel_features_from_paths(
            [Path(p) for seq in test_seqs for p in seq["paths"]], image_size
        )
        n_pulse = int(config["stimulus"]["n_frames"])
        n_sites = int(config["stimulus"]["n_sites"])
        pix_a_tr = features_to_video_pulses(
            train_seq_px, pixel_tf, len(train_seqs), n_video, n_pulse, n_sites
        )
        pix_a_te = features_to_video_pulses(
            test_seq_px, pixel_tf, len(test_seqs), n_video, n_pulse, n_sites
        )
        extra_no_dish = {
            "pixel_pca": {
                "task_a_train": {gap: pix_a_tr for gap in gaps},
                "task_a_test": {gap: pix_a_te for gap in gaps},
                "task_b_train": features_to_video_pulses(
                    train_motion_px, pixel_tf, len(train_clips), n_video, n_pulse, n_sites
                ),
                "task_b_test": features_to_video_pulses(
                    test_motion_px, pixel_tf, len(test_clips), n_video, n_pulse, n_sites
                ),
            }
        }
        for image in train_motion_images + test_motion_images:
            image.close()

    out_dir = (
        Path(results_dir).resolve()
        if results_dir is not None
        else resolve_path(config, "results_dir") / "video_benchmark"
    )
    balance = final_frame_direction_balance(train_clips + test_clips)
    if not balance["balanced"]:
        raise RuntimeError(f"Task B final-frame directions are not balanced: {balance}")

    report = run_video_benchmark_from_pulses(
        config,
        task_a_train=task_a_train,
        task_a_test=task_a_test,
        task_a_train_labels=_labels_task_a(train_seqs),
        task_a_test_labels=_labels_task_a(test_seqs),
        task_b_train=task_b_train_pulses,
        task_b_test=task_b_test_pulses,
        task_b_train_labels=_labels_task_b(train_clips),
        task_b_test_labels=_labels_task_b(test_clips),
        results_dir=out_dir,
        extra_no_dish=extra_no_dish,
        device=device,
        on_checkpoint=on_checkpoint,
        git_commit=resolve_git_commit(None, ROOT),
        protocol_extra={
            "concepts": concepts,
            "train_photo_ids": split["train_ids"],
            "test_photo_ids": split["test_ids"],
            "task_b_balance": balance,
            "pulse_fit_split": pulse_transform.fit_split_,
            "pulse_n_samples_fit": int(pulse_transform.n_samples_fit_),
        },
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the THINGS-EEG2 multi-frame video memory benchmark."
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "video_benchmark.yaml"),
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--results-dir", default=None)
    args = parser.parse_args()
    report = run_video_benchmark(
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
                "task_a": report["task_a"],
                "task_b": report["task_b"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
