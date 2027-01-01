#!/usr/bin/env python3
"""Sweep dish recurrent connection strength on the winning k=64 site-pulse input."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_noise_wiring import _val_concepts
from src.config import load_config, resolve_path
from src.data.osf_preprocessed import (
    discover_subject_archives,
    download_discovered_file,
    extract_subject_zip,
)
from src.data.pairing import averaged_eeg
from src.data.splits import held_out_concepts_from_training
from src.data.things_eeg2 import (
    ImageRecord,
    _load_eeg_dict,
    _records_from_metadata,
    load_metadata,
)
from src.encoders.factory import build_encoder
from src.recurrence_study import run_recurrence_study_experiment
from src.round1 import assert_eeg_shapes
from src.round2 import load_or_compute_ceilings
from src.spatiotemporal import cache_patch_maps
from src.targets import times_to_ms, window_mask_from_times


def _guard_no_standins(config: dict[str, Any]) -> None:
    if str(config.get("dataset", {}).get("name")) != "things-eeg2":
        raise RuntimeError("The recurrence study must use THINGS-EEG2, not a stand-in dataset")


def _window_mask(config: dict[str, Any], times_s: np.ndarray) -> np.ndarray:
    times_ms = times_to_ms(
        times_s,
        float(config["eeg"]["time_unit_seconds_if_max_abs_below"]),
    )
    return window_mask_from_times(
        times_ms,
        float(config["eeg"]["window_start_ms"]),
        float(config["eeg"]["window_end_ms"]),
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


def _load_vits_patch_maps(
    config: dict[str, Any],
    train_paths: list[Path],
    test_paths: list[Path],
) -> tuple[np.ndarray, np.ndarray]:
    enc_cfg = config["encoder"]
    cache_dir = resolve_path(config, "cache_dir")
    cache_dir.mkdir(parents=True, exist_ok=True)
    pool_rows = int(enc_cfg.get("pool_rows", config["stimulus"]["pool_rows"]))
    pool_cols = int(enc_cfg.get("pool_cols", config["stimulus"]["pool_cols"]))
    layer = int(enc_cfg["mid_layer_index"])
    mid_channels = int(enc_cfg.get("mid_channels", enc_cfg["feature_dim"]))
    cache_name = str(enc_cfg["cache_filename"])
    train_path = cache_dir / f"train_{cache_name}"
    test_path = cache_dir / f"test_{cache_name}"
    expected_train = (len(train_paths), pool_rows, pool_cols, mid_channels)
    expected_test = (len(test_paths), pool_rows, pool_cols, mid_channels)

    if train_path.is_file() and test_path.is_file():
        train_maps = np.load(train_path)
        test_maps = np.load(test_path)
        if train_maps.shape == expected_train and test_maps.shape == expected_test:
            print(f"load cached dinov3_vits16 maps from {cache_dir}", flush=True)
            return train_maps.astype(np.float32), test_maps.astype(np.float32)

    print("encode dinov3_vits16 mid-layer maps (cache miss)", flush=True)
    encoder = build_encoder(config)
    train_maps = cache_patch_maps(
        train_path, encoder, train_paths, expected_train, layer, pool_rows, pool_cols
    )
    test_maps = cache_patch_maps(
        test_path, encoder, test_paths, expected_test, layer, pool_rows, pool_cols
    )
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return train_maps.astype(np.float32), test_maps.astype(np.float32)


def _load_subjects_windowed_3d(
    config: dict[str, Any],
    round1_summary_path: Path,
) -> tuple[
    list[str],
    list[str],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, dict[str, Any]],
    np.ndarray,
]:
    extracted = resolve_path(config, "extracted_dir")
    raw_dir = resolve_path(config, "raw_dir")
    subjects_cfg = list(config["osf"]["subjects"])
    allow_download = bool(config["recurrence_study"].get("allow_osf_download", False))
    discovered = None

    loaded_subjects: list[str] = []
    excluded_subjects: list[str] = []
    train_windows: dict[str, np.ndarray] = {}
    test_windows: dict[str, np.ndarray] = {}
    ceilings_resolved: dict[str, dict[str, Any]] = {}
    window_mask: np.ndarray | None = None

    for subject in subjects_cfg:
        subj_dir = extracted / subject
        train_path = subj_dir / config["dataset"]["eeg_train_filename"]
        test_path = subj_dir / config["dataset"]["eeg_test_filename"]
        if not (train_path.is_file() and test_path.is_file()):
            if not allow_download:
                raise FileNotFoundError(
                    f"Missing extracted EEG for {subject} under {subj_dir}. "
                    "Upload/extract THINGS-EEG2 first or set recurrence_study.allow_osf_download=true."
                )
            if discovered is None:
                discovered = discover_subject_archives(
                    subjects_cfg, str(config["osf"]["list_url"])
                )
            item = discovered[subject]
            zip_path = raw_dir / item["name"]
            download_discovered_file(item, zip_path)
            extract_subject_zip(zip_path, extracted, subject)
            zip_path.unlink(missing_ok=True)

        train_eeg = _load_eeg_dict(train_path)
        test_eeg = _load_eeg_dict(test_path)
        shapes = assert_eeg_shapes(
            train_eeg.data,
            test_eeg.data,
            config["dataset"]["expected_train_shape"],
            config["dataset"]["expected_test_shape"],
        )
        if not shapes["ok"]:
            print(f"excluding {subject}: shapes {shapes}", flush=True)
            excluded_subjects.append(subject)
            del train_eeg, test_eeg
            continue

        if window_mask is None:
            window_mask = _window_mask(config, train_eeg.times_s)

        subj_ceiling = load_or_compute_ceilings(
            [subject],
            round1_summary_path=round1_summary_path,
            raw_test_eeg={subject: test_eeg.data},
            window_mask=window_mask,
            ceiling_splits=int(config["round1"]["ceiling_splits"]),
            ceiling_seed=int(config["round1"]["ceiling_seed"]),
        )
        ceilings_resolved[subject] = subj_ceiling[subject]

        train_avg = averaged_eeg(train_eeg)
        test_avg = averaged_eeg(test_eeg)
        train_windows[subject] = np.ascontiguousarray(train_avg[:, :, window_mask])
        test_windows[subject] = np.ascontiguousarray(test_avg[:, :, window_mask])
        loaded_subjects.append(subject)
        del train_eeg, test_eeg, train_avg, test_avg

    gc.collect()
    if not loaded_subjects or window_mask is None:
        raise RuntimeError("No valid THINGS-EEG2 subjects were loaded for the recurrence study")
    return (
        loaded_subjects,
        excluded_subjects,
        train_windows,
        test_windows,
        ceilings_resolved,
        window_mask,
    )


def _resolve_repo_relative(config: dict[str, Any], raw_path: str | Path) -> Path:
    path = Path(str(raw_path))
    if path.is_absolute():
        return path
    return (Path(config["_root"]) / path).resolve()


def run_recurrence_study(
    config_path: str | Path | dict[str, Any] = ROOT / "configs" / "recurrence_study.yaml",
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
    study = config["recurrence_study"]

    out_dir = (
        Path(results_dir).resolve()
        if results_dir is not None
        else resolve_path(config, "results_dir") / str(study.get("results_subdir", "recurrence"))
    )
    round1_summary_path = _resolve_repo_relative(
        config, study.get("round1_summary_path", "results/round1/round1_subjects.json")
    )
    round1_spikes_dir = _resolve_repo_relative(
        config, study.get("round1_spikes_dir", "results/round1/spikes")
    )
    round3a_spikes_dir = _resolve_repo_relative(
        config, study.get("round3a_spikes_dir", "results/round3/round3a_spikes")
    )

    print("load THINGS-EEG2 photo records", flush=True)
    train_images, test_images = _load_things_image_records(config)
    train_paths = [rec.path for rec in train_images]
    test_paths = [rec.path for rec in test_images]

    val_concepts = _val_concepts(train_images, int(config["adapter"]["n_val_concepts"]))
    fit_idx_list, val_idx_list = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx_list, dtype=np.int64)
    val_idx = np.asarray(val_idx_list, dtype=np.int64)

    print("load THINGS-EEG2 subject EEG (70-200 ms window) and Round 1 noise ceilings", flush=True)
    (
        loaded_subjects,
        excluded_subjects,
        train_windows,
        test_windows,
        ceilings_resolved,
        _window_mask_unused,
    ) = _load_subjects_windowed_3d(config, round1_summary_path)

    train_maps, test_maps = _load_vits_patch_maps(config, train_paths, test_paths)
    return run_recurrence_study_experiment(
        config=config,
        train_maps=train_maps,
        test_maps=test_maps,
        train_images=train_images,
        loaded_subjects=loaded_subjects,
        excluded_subjects=excluded_subjects,
        train_windows=train_windows,
        test_windows=test_windows,
        ceilings_resolved=ceilings_resolved,
        fit_idx=fit_idx,
        val_idx=val_idx,
        results_dir=out_dir,
        round1_spikes_dir=round1_spikes_dir,
        round3a_spikes_dir=round3a_spikes_dir,
        device=device,
        on_checkpoint=on_checkpoint,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep dish recurrent connection strength on THINGS-EEG2."
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "recurrence_study.yaml"),
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Optional override for output directory (defaults to results/recurrence).",
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.limit is not None:
        raise RuntimeError("The recurrence study uses the full THINGS-EEG2 photo sets, not --limit")

    summary = run_recurrence_study(
        config_path=args.config,
        device=args.device,
        results_dir=args.results_dir,
    )
    table = {
        key: {
            "mean_eeg_r": row.get("mean_eeg_r"),
            "kept_fraction": row.get("kept_fraction"),
            "category_top1": row.get("category_top1"),
            "train_firing_rate": row.get("train_firing_rate"),
        }
        for key, row in (summary.get("strengths") or {}).items()
    }
    print(
        json.dumps(
            {
                "status": summary["status"],
                "no_dish_mean_eeg_r": summary.get("no_dish_mean_eeg_r"),
                "conditions": table,
                "completed_units": summary["completed_units"],
                "total_units": summary["total_units"],
                "seconds": summary["seconds"],
                "gpu_cost_usd": summary["gpu_cost_usd"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
