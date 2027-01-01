#!/usr/bin/env python3
"""Round 3a 2x2 Packaging Control (k = 64): Architecture x Pulse Packaging on THINGS-EEG2.

Reuses the 2 completed k = 64 cells from results/round3/round3a_carry.json
  - (ViT, site_pulse_transform) = dinov3_vits16_k64
  - (ConvNeXt, pca_minmax)      = dinov3_convnext_tiny_k64
and runs ONLY the 2 missing cells at identical k = 64 settings (8 pads x 8 frames,
pulse_amplitude = 36.0, 5 wiring seeds x 3 noise seeds, connections_on and connections_off,
all 10 subjects + subject average):
  - (ViT, pca_minmax)                = dinov3_vits16_pca_k64
  - (ConvNeXt, site_pulse_transform) = dinov3_convnext_tiny_site_k64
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_noise_wiring import _val_concepts
from scripts.run_round3a import (
    _guard_no_standins,
    _load_finalist_patch_maps,
    _load_things_image_records,
    _resolve_repo_relative,
    _window_mask,
)
from src.config import load_config, resolve_path
from src.data.osf_preprocessed import (
    discover_subject_archives,
    download_discovered_file,
    extract_subject_zip,
)
from src.data.pairing import averaged_eeg
from src.data.splits import held_out_concepts_from_training
from src.data.things_eeg2 import _load_eeg_dict
from src.round1 import assert_eeg_shapes
from src.round2 import load_or_compute_ceilings
from src.round3a_2x2 import run_round3a_2x2_experiment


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
    allow_download = bool(config["round3a_2x2"].get("allow_osf_download", False))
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
                    "Upload/extract THINGS-EEG2 first or set round3a_2x2.allow_osf_download=true."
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
        raise RuntimeError("No valid THINGS-EEG2 subjects were loaded for Round 3a 2x2")
    return (
        loaded_subjects,
        excluded_subjects,
        train_windows,
        test_windows,
        ceilings_resolved,
        window_mask,
    )


def run_round3a_2x2(
    config_path: str | Path | dict[str, Any] = ROOT / "configs" / "round3a_2x2.yaml",
    *,
    device: str = "auto",
    results_dir: str | Path | None = None,
    round3a_carry_path: str | Path | None = None,
    on_checkpoint: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Callable entry point for local or Modal execution of the Round 3a k=64 2x2 control."""
    config = (
        copy.deepcopy(config_path)
        if isinstance(config_path, dict)
        else load_config(config_path)
    )
    _guard_no_standins(config)
    cfg_2x2 = config["round3a_2x2"]

    out_dir = (
        Path(results_dir).resolve()
        if results_dir is not None
        else resolve_path(config, "results_dir") / str(cfg_2x2.get("results_subdir", "round3"))
    )
    round1_summary_path = _resolve_repo_relative(
        config, cfg_2x2.get("round1_summary_path", "results/round1/round1_subjects.json")
    )
    carry_path = (
        Path(round3a_carry_path).resolve()
        if round3a_carry_path is not None
        else _resolve_repo_relative(
            config, cfg_2x2.get("round3a_carry_path", "results/round3/round3a_carry.json")
        )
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
        _window_mask_arr,
    ) = _load_subjects_windowed_3d(config, round1_summary_path)

    finalists = dict(cfg_2x2["finalists"])

    def _feature_loader(enc_name: str) -> tuple[np.ndarray, np.ndarray]:
        return _load_finalist_patch_maps(
            enc_name,
            finalists[enc_name],
            config,
            train_paths,
            test_paths,
        )

    return run_round3a_2x2_experiment(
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
        round3a_carry_path=carry_path,
        device=device,
        on_checkpoint=on_checkpoint,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Round 3a k=64 2x2 Architecture x Pulse Packaging control on THINGS-EEG2."
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "round3a_2x2.yaml"),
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
    parser.add_argument(
        "--round3a-carry",
        default=None,
        help="Optional override for results/round3/round3a_carry.json.",
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.limit is not None:
        raise RuntimeError("Round 3a 2x2 uses the full THINGS-EEG2 photo sets, not --limit")

    summary = run_round3a_2x2(
        config_path=args.config,
        device=args.device,
        results_dir=args.results_dir,
        round3a_carry_path=args.round3a_carry,
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "driver": summary["verdict"]["driver"],
                "completed_units": summary["completed_units"],
                "total_units": summary["total_units"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
