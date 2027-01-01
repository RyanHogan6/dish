#!/usr/bin/env python3
"""Run the Round 3a fast diagnostic suite on THINGS-EEG2.

Explains Round 3a's two key findings:
  1. k = 64 mechanism: pre-dish representation/pulse diagnostics + train-only
     slot-permutation (pad-only & full 64-slot) and ZCA spectrum-whitening
     ablations on dinov3_vits16_k64 and dinov3_convnext_tiny_k64.
  2. k = 128 SNR / electrode-crowding diagnostics: 8 pads x 16 frames @ amp=36,
     16 pads x 8 frames amplitude sweep [12, 20, 28, 36], and k = 64 @ amp=12.
"""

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
from src.round1 import assert_eeg_shapes
from src.round2 import load_or_compute_ceilings
from src.round3a_diagnostics import run_round3a_diagnostics_experiment
from src.spatiotemporal import cache_patch_maps
from src.targets import times_to_ms, window_mask_from_times


def _guard_no_standins(config: dict[str, Any]) -> None:
    if str(config.get("dataset", {}).get("name")) != "things-eeg2":
        raise RuntimeError(
            "Round 3a diagnostics must use THINGS-EEG2, not a stand-in dataset"
        )


def _val_concepts(train_images: list[ImageRecord], n_val_concepts: int) -> set[str]:
    concepts = sorted({record.concept for record in train_images})
    if n_val_concepts <= 0 or n_val_concepts >= len(concepts):
        raise ValueError("n_val_concepts must leave both fit and validation concepts")
    return set(concepts[-n_val_concepts:])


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


def _sub_encoder_config(config: dict[str, Any], enc_spec: dict[str, Any]) -> dict[str, Any]:
    sub = copy.deepcopy(config)
    top_enc = dict(config.get("encoder", {}))
    merged_enc = dict(enc_spec["encoder"])
    if "device" in top_enc and top_enc["device"] != "auto":
        merged_enc["device"] = top_enc["device"]
    else:
        merged_enc.setdefault("device", top_enc.get("device", "auto"))
    if "batch_size" in top_enc:
        merged_enc.setdefault("batch_size", top_enc["batch_size"])
    if "token_env_vars" in top_enc:
        merged_enc.setdefault("token_env_vars", top_enc["token_env_vars"])
    sub["encoder"] = merged_enc
    return sub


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


def _load_finalist_patch_maps(
    encoder_name: str,
    spec: dict[str, Any],
    config: dict[str, Any],
    train_paths: list[Path],
    test_paths: list[Path],
) -> tuple[np.ndarray, np.ndarray]:
    """Load cached 4D (n, pool_rows, pool_cols, mid_channels) patch maps, encoding only if missing."""
    enc_cfg = spec["encoder"]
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
            print(
                f"load cached {encoder_name} maps from {cache_dir} ({cache_name})",
                flush=True,
            )
            return train_maps.astype(np.float32), test_maps.astype(np.float32)

    print(f"encode {encoder_name} mid-layer {layer} maps (cache miss)", flush=True)
    sub_cfg = _sub_encoder_config(config, spec)
    encoder = build_encoder(sub_cfg)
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
    """Load extracted EEG for all subjects as 3D (images, channels, win_times) windows + ceilings."""
    extracted = resolve_path(config, "extracted_dir")
    raw_dir = resolve_path(config, "raw_dir")
    subjects_cfg = list(config["osf"]["subjects"])
    allow_download = bool(
        config["round3a_diagnostics"].get("allow_osf_download", False)
    )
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
                    "Upload/extract THINGS-EEG2 first or set round3a_diagnostics.allow_osf_download=true."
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
        raise RuntimeError(
            "No valid THINGS-EEG2 subjects were loaded for Round 3a diagnostics"
        )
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


def run_round3a_diagnostics(
    config_path: str | Path | dict[str, Any] = ROOT / "configs" / "round3a_diagnostics.yaml",
    *,
    device: str = "auto",
    results_dir: str | Path | None = None,
    on_checkpoint: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Callable entry point for local or Modal execution of Round 3a diagnostics."""
    config = (
        copy.deepcopy(config_path)
        if isinstance(config_path, dict)
        else load_config(config_path)
    )
    _guard_no_standins(config)
    diag_cfg = config["round3a_diagnostics"]

    out_dir = (
        Path(results_dir).resolve()
        if results_dir is not None
        else resolve_path(config, "results_dir")
        / str(diag_cfg.get("results_subdir", "round3"))
    )
    round1_summary_path = _resolve_repo_relative(
        config,
        diag_cfg.get("round1_summary_path", "results/round1/round1_subjects.json"),
    )
    round1_spikes_dir = _resolve_repo_relative(
        config, diag_cfg.get("round1_spikes_dir", "results/round1/spikes")
    )
    round3a_spikes_dir = _resolve_repo_relative(
        config, diag_cfg.get("round3a_spikes_dir", "results/round3/round3a_spikes")
    )

    print("load THINGS-EEG2 photo records", flush=True)
    train_images, test_images = _load_things_image_records(config)
    train_paths = [rec.path for rec in train_images]
    test_paths = [rec.path for rec in test_images]

    val_concepts = _val_concepts(train_images, int(config["adapter"]["n_val_concepts"]))
    fit_idx_list, val_idx_list = held_out_concepts_from_training(
        train_images, val_concepts
    )
    fit_idx = np.asarray(fit_idx_list, dtype=np.int64)
    val_idx = np.asarray(val_idx_list, dtype=np.int64)

    print(
        "load THINGS-EEG2 subject EEG (70-200 ms window) and Round 1 noise ceilings",
        flush=True,
    )
    (
        loaded_subjects,
        excluded_subjects,
        train_windows,
        test_windows,
        ceilings_resolved,
        _window_mask,
    ) = _load_subjects_windowed_3d(config, round1_summary_path)

    finalists = dict(diag_cfg["finalists"])

    def _feature_loader(enc_name: str) -> tuple[np.ndarray, np.ndarray]:
        return _load_finalist_patch_maps(
            enc_name,
            finalists[enc_name],
            config,
            train_paths,
            test_paths,
        )

    return run_round3a_diagnostics_experiment(
        config=config,
        feature_loader=_feature_loader,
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
        description="Run Round 3a fast diagnostic suite (k=64 mechanism & k=128 SNR/crowding)."
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "round3a_diagnostics.yaml"),
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Optional override for output directory (defaults to results/round3).",
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.limit is not None:
        raise RuntimeError(
            "Round 3a diagnostics uses the full THINGS-EEG2 photo sets, not --limit"
        )

    summary = run_round3a_diagnostics(
        config_path=args.config,
        device=args.device,
        results_dir=args.results_dir,
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "n_conditions": len(summary["conditions"]),
                "completed_units": summary["completed_units"],
                "total_units": summary["total_units"],
                "seconds": round(float(summary["seconds"]), 2),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
