#!/usr/bin/env python3
"""Round 4: Concentrated pulse packaging, crosstalk-aware pad assignment, and uncrowded 8x16 (k = 128)."""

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
from src.round4_packaging import run_round4_packaging_experiment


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
    allow_download = bool(config["round4_packaging"].get("allow_osf_download", False))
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
                    "Upload/extract THINGS-EEG2 first or set round4_packaging.allow_osf_download=true."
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
        raise RuntimeError("No valid THINGS-EEG2 subjects were loaded for Round 4 packaging")
    return (
        loaded_subjects,
        excluded_subjects,
        train_windows,
        test_windows,
        ceilings_resolved,
        window_mask,
    )


def run_round4_packaging(
    config_path: str | Path | dict[str, Any] = ROOT / "configs" / "round4_packaging.yaml",
    *,
    device: str = "auto",
    results_dir: str | Path | None = None,
    on_checkpoint: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Callable entry point for local or Modal execution of Round 4 packaging."""
    config = (
        copy.deepcopy(config_path)
        if isinstance(config_path, dict)
        else load_config(config_path)
    )
    _guard_no_standins(config)
    r4_cfg = config["round4_packaging"]

    out_dir = (
        Path(results_dir).resolve()
        if results_dir is not None
        else resolve_path(config, "results_dir")
        / str(r4_cfg.get("results_subdir", "round4"))
    )
    round1_summary_path = _resolve_repo_relative(
        config, r4_cfg.get("round1_summary_path", "results/round1/round1_subjects.json")
    )
    round1_spikes_dir = _resolve_repo_relative(
        config, r4_cfg.get("round1_spikes_dir", "results/round1/spikes")
    )
    round3a_spikes_dir = _resolve_repo_relative(
        config, r4_cfg.get("round3a_spikes_dir", "results/round3/round3a_spikes")
    )
    round3a_2x2_spikes_dir = _resolve_repo_relative(
        config,
        r4_cfg.get("round3a_2x2_spikes_dir", "results/round3/round3a_2x2_spikes"),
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
        _window_mask_arr,
    ) = _load_subjects_windowed_3d(config, round1_summary_path)

    finalists = dict(r4_cfg["finalists"])

    def _feature_loader(enc_name: str) -> tuple[np.ndarray, np.ndarray]:
        return _load_finalist_patch_maps(
            enc_name,
            finalists[enc_name],
            config,
            train_paths,
            test_paths,
        )

    return run_round4_packaging_experiment(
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
        round3a_2x2_spikes_dir=round3a_2x2_spikes_dir,
        device=device,
        on_checkpoint=on_checkpoint,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Round 4 concentrated pulse packaging & uncrowded 8x16 experiment on THINGS-EEG2."
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "round4_packaging.yaml"),
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Optional override for output directory (defaults to results/round4).",
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.limit is not None:
        raise RuntimeError("Round 4 uses the full THINGS-EEG2 photo sets, not --limit")

    summary = run_round4_packaging(
        config_path=args.config,
        device=args.device,
        results_dir=args.results_dir,
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "n_conditions": len(summary.get("conditions", {})),
                "completed_units": summary["completed_units"],
                "total_units": summary["total_units"],
                "seconds": round(float(summary.get("seconds", 0.0)), 1),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
