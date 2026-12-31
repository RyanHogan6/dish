#!/usr/bin/env python3
"""Round 2 / Gate 2: No-dish encoder-family & width selection across THINGS-EEG2 subjects."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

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
from src.data.things_eeg2 import _load_eeg_dict, load_things_eeg2
from src.encoders.factory import build_encoder
from src.round1 import assert_eeg_shapes
from src.round2 import (
    VALID_FAMILIES,
    atomic_write_json,
    atomic_write_text,
    checkpoint_path,
    evaluate_gate2,
    extract_window_targets,
    fit_width_sweep_transform,
    load_or_compute_ceilings,
    load_valid_checkpoint,
    render_gate2_markdown,
    render_progress_markdown,
    save_checkpoint,
    score_no_dish_subjects_fast,
)
from src.spatiotemporal import cache_patch_maps
from src.stimulus import cache_encoder_features
from src.targets import times_to_ms, window_mask_from_times
from src.vae import ConvVAE
from scripts.run_noise_wiring import _val_concepts
from scripts.run_vae_baseline import _load_resized
from scripts.run_vae_repair_score import _encode as _encode_conv_vae


def _guard_no_standins(config: dict[str, Any]) -> None:
    if config.get("dataset", {}).get("name") != "things-eeg2":
        raise RuntimeError("Round 2 must use THINGS-EEG2, not a stand-in dataset")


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
    # Propagate top-level runtime overrides (e.g. Modal setting device=cuda, batch_size).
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


def _load_or_cache_64x64(
    results_dir: Path,
    train_paths: list[Path],
    test_paths: list[Path],
) -> tuple[np.ndarray, np.ndarray]:
    cache = results_dir / "vae_cache"
    cache.mkdir(parents=True, exist_ok=True)
    train_cache = cache / "train_64.npy"
    test_cache = cache / "test_64.npy"
    if train_cache.is_file():
        train_64 = np.load(train_cache)
    else:
        print("cache 64x64 training photos", flush=True)
        train_64 = _load_resized(train_paths)
        np.save(train_cache, train_64)
    if test_cache.is_file():
        test_64 = np.load(test_cache)
    else:
        print("cache 64x64 test photos", flush=True)
        test_64 = _load_resized(test_paths)
        np.save(test_cache, test_64)
    return train_64, test_64


def _load_encoder_raw_features(
    encoder_name: str,
    spec: dict[str, Any],
    config: dict[str, Any],
    train_paths: list[Path],
    test_paths: list[Path],
) -> tuple[np.ndarray, np.ndarray]:
    """Load or extract and cache raw (train, test) 2D float32 feature matrices for one encoder."""
    kind = str(spec["kind"])
    cache_dir = resolve_path(config, "cache_dir")
    cache_dir.mkdir(parents=True, exist_ok=True)
    results_dir = resolve_path(config, "results_dir")
    n_train = len(train_paths)
    n_test = len(test_paths)

    if kind == "dinov3_mid_patch_maps":
        enc_cfg = spec["encoder"]
        pool_rows = int(enc_cfg.get("pool_rows", config["stimulus"]["pool_rows"]))
        pool_cols = int(enc_cfg.get("pool_cols", config["stimulus"]["pool_cols"]))
        layer = int(enc_cfg["mid_layer_index"])
        mid_channels = int(enc_cfg.get("mid_channels", enc_cfg["feature_dim"]))
        cache_name = str(enc_cfg["cache_filename"])
        train_path = cache_dir / f"train_{cache_name}"
        test_path = cache_dir / f"test_{cache_name}"
        expected_train = (n_train, pool_rows, pool_cols, mid_channels)
        expected_test = (n_test, pool_rows, pool_cols, mid_channels)

        if train_path.is_file() and test_path.is_file():
            train_maps = np.load(train_path)
            test_maps = np.load(test_path)
            if train_maps.shape == expected_train and test_maps.shape == expected_test:
                print(f"load cached {encoder_name} maps from {cache_dir}", flush=True)
                return (
                    train_maps.reshape(n_train, -1).astype(np.float32),
                    test_maps.reshape(n_test, -1).astype(np.float32),
                )

        print(f"encode {encoder_name} mid-layer {layer} maps", flush=True)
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
        return (
            train_maps.reshape(n_train, -1).astype(np.float32),
            test_maps.reshape(n_test, -1).astype(np.float32),
        )

    if kind == "image_encoder":
        enc_cfg = spec["encoder"]
        feature_dim = int(enc_cfg["feature_dim"])
        cache_name = str(enc_cfg["cache_filename"])
        train_path = cache_dir / f"train_{cache_name}"
        test_path = cache_dir / f"test_{cache_name}"

        if train_path.is_file() and test_path.is_file():
            train_feat = np.load(train_path)
            test_feat = np.load(test_path)
            if train_feat.shape == (n_train, feature_dim) and test_feat.shape == (n_test, feature_dim):
                print(f"load cached {encoder_name} features from {cache_dir}", flush=True)
                return train_feat.astype(np.float32), test_feat.astype(np.float32)

        print(f"encode {encoder_name} features ({enc_cfg.get('model_id', '')})", flush=True)
        sub_cfg = _sub_encoder_config(config, spec)
        encoder = build_encoder(sub_cfg)
        train_feat = cache_encoder_features(train_path, encoder, train_paths, n_train, feature_dim)
        test_feat = cache_encoder_features(test_path, encoder, test_paths, n_test, feature_dim)
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return train_feat.astype(np.float32), test_feat.astype(np.float32)

    if kind == "lab_vae":
        latent_dim = int(spec.get("latent_dim", 64))
        cache_name = str(spec.get("cache_filename", "lab_vae_repaired_mu64.npy"))
        train_path = cache_dir / f"train_{cache_name}"
        test_path = cache_dir / f"test_{cache_name}"
        if train_path.is_file() and test_path.is_file():
            train_z = np.load(train_path)
            test_z = np.load(test_path)
            if train_z.shape == (n_train, latent_dim) and test_z.shape == (n_test, latent_dim):
                print(f"load cached {encoder_name} latents from {cache_dir}", flush=True)
                return train_z.astype(np.float32), test_z.astype(np.float32)

        weights = Path(str(spec.get("weights_path", "results/vae_repaired.pt")))
        if not weights.is_absolute():
            weights = Path(config["_root"]) / weights
        if not weights.is_file():
            raise FileNotFoundError(f"Missing repaired lab VAE weights at {weights}")
        train_64, test_64 = _load_or_cache_64x64(results_dir, train_paths, test_paths)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"encode {encoder_name} latents on {device}", flush=True)
        model = ConvVAE(latent_dim).to(device)
        model.load_state_dict(torch.load(weights, map_location=device))
        train_z = _encode_conv_vae(model, train_64, device)
        test_z = _encode_conv_vae(model, test_64, device)
        np.save(train_path, train_z)
        np.save(test_path, test_z)
        del model, train_64, test_64
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return train_z.astype(np.float32), test_z.astype(np.float32)

    if kind == "pixel_pca":
        train_64, test_64 = _load_or_cache_64x64(results_dir, train_paths, test_paths)
        train_flat = (train_64.reshape(n_train, -1).astype(np.float32)) / 255.0
        test_flat = (test_64.reshape(n_test, -1).astype(np.float32)) / 255.0
        del train_64, test_64
        return train_flat, test_flat

    raise ValueError(f"Unknown Round 2 encoder kind '{kind}' for '{encoder_name}'")


def _load_subjects_windowed(
    config: dict[str, Any],
    round1_summary_path: Path,
) -> tuple[
    list[str],
    list[str],
    dict[str, tuple[np.ndarray, np.ndarray]],
    tuple[np.ndarray, np.ndarray],
    dict[str, dict[str, Any]],
    np.ndarray,
]:
    """Load extracted EEG for all subjects, compute window targets, and resolve ceilings."""
    extracted = resolve_path(config, "extracted_dir")
    raw_dir = resolve_path(config, "raw_dir")
    subjects_cfg = list(config["osf"]["subjects"])
    allow_download = bool(config["round2"].get("allow_osf_download", False))
    discovered = None

    loaded_subjects: list[str] = []
    excluded_subjects: list[str] = []
    subject_targets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ceilings_resolved: dict[str, dict[str, Any]] = {}
    window_mask: np.ndarray | None = None
    avg_train_accum: np.ndarray | None = None
    avg_test_accum: np.ndarray | None = None

    for subject in subjects_cfg:
        subj_dir = extracted / subject
        train_path = subj_dir / config["dataset"]["eeg_train_filename"]
        test_path = subj_dir / config["dataset"]["eeg_test_filename"]
        if not (train_path.is_file() and test_path.is_file()):
            if not allow_download:
                raise FileNotFoundError(
                    f"Missing extracted EEG for {subject} under {subj_dir}. "
                    "Run Round 1 data upload/download first or set round2.allow_osf_download=true."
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
        train_win = extract_window_targets(train_avg, window_mask)
        test_win = extract_window_targets(test_avg, window_mask)
        subject_targets[subject] = (train_win, test_win)
        loaded_subjects.append(subject)

        if avg_train_accum is None:
            avg_train_accum = train_win.copy()
            avg_test_accum = test_win.copy()
        else:
            avg_train_accum += train_win
            avg_test_accum += test_win

        del train_eeg, test_eeg, train_avg, test_avg

    if not loaded_subjects or window_mask is None or avg_train_accum is None or avg_test_accum is None:
        raise RuntimeError("No valid THINGS-EEG2 subjects were loaded for Round 2")

    n_loaded = float(len(loaded_subjects))
    avg_targets = (avg_train_accum / n_loaded, avg_test_accum / n_loaded)
    return (
        loaded_subjects,
        excluded_subjects,
        subject_targets,
        avg_targets,
        ceilings_resolved,
        window_mask,
    )


def run_round2_sweep(
    *,
    encoder_specs: dict[str, dict[str, Any]],
    feature_loader: Callable[[str], tuple[np.ndarray, np.ndarray]],
    loaded_subjects: list[str],
    excluded_subjects: list[str],
    subject_targets: dict[str, tuple[np.ndarray, np.ndarray]],
    avg_targets: tuple[np.ndarray, np.ndarray] | None,
    ceilings_resolved: dict[str, dict[str, Any]],
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    widths: Sequence[int],
    alpha_grid: Sequence[float],
    results_dir: Path,
    seed: int = 0,
    scale_min: float = 0.0,
    scale_max: float = 1.0,
    window_ms: list[float] | tuple[float, float] = (70, 200),
    saturation_tol: float = 0.01,
    flat_curve_threshold: float = 0.02,
    ceiling_stop_threshold: float = 1.0,
    base_round3_width: int = 64,
    rising_reference_k: int = 256,
    beyond_peak_width: int = 512,
    a10_usd_per_sec: float = 0.000275,
    on_checkpoint: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute checkpointed Round 2 width sweep and write progress/selection/GATE2 outputs."""
    started = time.time()
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = results_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    progress_path = results_dir / "progress.md"
    summary_path = results_dir / "round2_selection.json"
    gate2_path = results_dir / "GATE2.md"

    alpha_grid_f = [float(a) for a in alpha_grid]
    ceiling_floats = {s: float(ceilings_resolved[s]["ceiling"]) for s in loaded_subjects}

    encoder_families: dict[str, str] = {}
    planned_widths_by_encoder: dict[str, list[int]] = {}
    for enc_name, spec in encoder_specs.items():
        family = str(spec["family"])
        if family not in VALID_FAMILIES:
            raise ValueError(
                f"Encoder '{enc_name}' has invalid family '{family}'; expected one of {VALID_FAMILIES}"
            )
        encoder_families[enc_name] = family
        max_w = spec.get("max_width")
        enc_widths = sorted(
            {
                int(k)
                for k in widths
                if int(k) >= 1 and (max_w is None or int(k) <= int(max_w))
            }
        )
        if not enc_widths:
            raise ValueError(f"Encoder '{enc_name}' has no valid widths from {list(widths)} (max_width={max_w})")
        planned_widths_by_encoder[enc_name] = enc_widths

    total_blocks = sum(len(ws) for ws in planned_widths_by_encoder.values())
    completed_blocks: list[dict[str, Any]] = []
    computed_durations: list[float] = []

    def _build_payload(status: str, gate2_result: dict[str, Any]) -> dict[str, Any]:
        elapsed = time.time() - started
        return {
            "experiment": "round2_selection",
            "status": status,
            "round3_started": False,
            "window_ms": [float(window_ms[0]), float(window_ms[1])],
            "requested_widths": [int(k) for k in sorted({int(k) for k in widths})],
            "planned_widths_by_encoder": planned_widths_by_encoder,
            "encoder_families": encoder_families,
            "alpha_grid": alpha_grid_f,
            "loaded_subjects": list(loaded_subjects),
            "excluded_subjects": list(excluded_subjects),
            "ceilings": ceilings_resolved,
            "completed_blocks": len(completed_blocks),
            "total_blocks": total_blocks,
            "blocks": completed_blocks,
            "gate2": gate2_result,
            "seconds": elapsed,
            "gpu_cost_usd": elapsed * float(a10_usd_per_sec),
        }

    def _write_live_files(status: str, *, include_gate2: bool = True) -> dict[str, Any]:
        gate2_partial = evaluate_gate2(
            completed_blocks,
            encoder_families,
            saturation_tol=saturation_tol,
            flat_curve_threshold=flat_curve_threshold,
            ceiling_stop_threshold=ceiling_stop_threshold,
            base_round3_width=base_round3_width,
            rising_reference_k=rising_reference_k,
            beyond_peak_width=beyond_peak_width,
        )
        elapsed = time.time() - started
        remaining = max(0, total_blocks - len(completed_blocks))
        eta = (
            float(np.mean(computed_durations)) * remaining
            if computed_durations and remaining > 0
            else (0.0 if remaining == 0 else None)
        )
        atomic_write_text(
            progress_path,
            render_progress_markdown(
                status=status,
                completed_blocks=completed_blocks,
                total_blocks=total_blocks,
                elapsed_seconds=elapsed,
                loaded_subjects=loaded_subjects,
                gate2=gate2_partial if include_gate2 else None,
                eta_seconds=eta,
            ),
        )
        payload = _build_payload(status, gate2_partial)
        atomic_write_json(summary_path, payload)
        return payload

    for enc_name, spec in encoder_specs.items():
        enc_widths = planned_widths_by_encoder[enc_name]
        family = encoder_families[enc_name]

        # Check which widths already have valid checkpoints before loading encoder/features.
        cached_for_encoder: dict[int, dict[str, Any]] = {}
        missing_widths: list[int] = []
        for k in enc_widths:
            cpath = checkpoint_path(ckpt_dir, enc_name, k)
            loaded_ckpt = load_valid_checkpoint(
                cpath,
                encoder=enc_name,
                k=k,
                expected_subjects=loaded_subjects,
                expected_alpha_grid=alpha_grid_f,
            )
            if loaded_ckpt is not None:
                cached_for_encoder[k] = loaded_ckpt
            else:
                missing_widths.append(k)

        if not missing_widths:
            for k in enc_widths:
                block = cached_for_encoder[k]
                completed_blocks.append(block)
                print(
                    f"[{len(completed_blocks)}/{total_blocks}] resume {enc_name} k={k} | "
                    f"mean_r={block['mean_subject_eeg_r']:.4f} "
                    f"mean_r/ceil={block['mean_r_over_ceiling']:.4f}",
                    flush=True,
                )
            _write_live_files("in_progress")
            continue

        train_raw, test_raw = feature_loader(enc_name)
        sweep_transform = fit_width_sweep_transform(
            train_raw,
            enc_widths,
            scale_min=scale_min,
            scale_max=scale_max,
            seed=seed,
            max_width=spec.get("max_width"),
        )
        train_proj = sweep_transform.project(train_raw)
        test_proj = sweep_transform.project(test_raw)
        del train_raw, test_raw

        for k in enc_widths:
            cpath = checkpoint_path(ckpt_dir, enc_name, k)
            if k in cached_for_encoder:
                block = cached_for_encoder[k]
                completed_blocks.append(block)
                print(
                    f"[{len(completed_blocks)}/{total_blocks}] resume {enc_name} k={k} | "
                    f"mean_r={block['mean_subject_eeg_r']:.4f} "
                    f"mean_r/ceil={block['mean_r_over_ceiling']:.4f}",
                    flush=True,
                )
                continue

            if k not in sweep_transform.widths:
                raise ValueError(
                    f"Requested width k={k} exceeds available dim {sweep_transform.max_available_dim} "
                    f"for encoder '{enc_name}'"
                )

            block_t0 = time.time()
            train_xk = sweep_transform.scale_projected(train_proj, k)
            test_xk = sweep_transform.scale_projected(test_proj, k)
            scored = score_no_dish_subjects_fast(
                train_xk,
                test_xk,
                subject_targets,
                fit_idx,
                val_idx,
                alpha_grid_f,
                ceiling_floats,
                avg_targets=avg_targets,
            )
            block_sec = time.time() - block_t0
            computed_durations.append(block_sec)

            block = {
                "encoder": enc_name,
                "family": family,
                "k": int(k),
                "raw_dim": int(sweep_transform.raw_dim),
                "max_available_dim": int(sweep_transform.max_available_dim),
                "n_samples_fit": int(sweep_transform.n_samples_fit_),
                "fit_split": sweep_transform.fit_split_,
                "subjects": list(loaded_subjects),
                "alpha_grid": alpha_grid_f,
                **scored,
                "seconds": float(block_sec),
            }
            save_checkpoint(cpath, block)
            completed_blocks.append(block)

            remaining = max(0, total_blocks - len(completed_blocks))
            eta = float(np.mean(computed_durations)) * remaining if computed_durations else 0.0
            avg_r_str = (
                "n/a"
                if block["subject_average"] is None
                else f"{block['subject_average']['eeg_r']:.4f}"
            )
            print(
                f"[{len(completed_blocks)}/{total_blocks}] {enc_name} k={k} | "
                f"mean_r={block['mean_subject_eeg_r']:.4f} "
                f"mean_r/ceil={block['mean_r_over_ceiling']:.4f} "
                f"max_r/ceil={block['max_r_over_ceiling']:.4f} "
                f"avg_r={avg_r_str} | {block_sec:.2f}s (ETA {eta:.1f}s)",
                flush=True,
            )

            _write_live_files("in_progress")
            if on_checkpoint is not None:
                on_checkpoint(
                    {
                        "stage": "block",
                        "encoder": enc_name,
                        "k": int(k),
                        "completed": len(completed_blocks),
                        "total": total_blocks,
                        "checkpoint_path": str(cpath),
                    }
                )

        del train_proj, test_proj, sweep_transform

    final_summary = _write_live_files("completed")
    atomic_write_text(gate2_path, render_gate2_markdown(final_summary))
    if on_checkpoint is not None:
        on_checkpoint(
            {
                "stage": "final",
                "completed": len(completed_blocks),
                "total": total_blocks,
                "summary_path": str(summary_path),
                "gate2_path": str(gate2_path),
            }
        )
    print(
        json.dumps(
            {
                "decision": final_summary["gate2"]["decision"],
                "round3_allowed": final_summary["gate2"]["round3_allowed"],
                "finalist_a": final_summary["gate2"]["finalist_a"],
                "finalist_b": final_summary["gate2"]["finalist_b"],
                "round3_widths": final_summary["gate2"]["round3_widths"],
                "round3_started": False,
            },
            indent=2,
        ),
        flush=True,
    )
    return final_summary


def run_round2_selection(
    config_or_path: str | Path | dict[str, Any],
    *,
    on_checkpoint: Callable[[dict[str, Any]], None] | None = None,
    encoders: list[str] | None = None,
    widths: list[int] | None = None,
) -> dict[str, Any]:
    """Callable entry point for local or Modal execution of Round 2 / Gate 2."""
    config = (
        copy.deepcopy(config_or_path)
        if isinstance(config_or_path, dict)
        else load_config(config_or_path)
    )
    _guard_no_standins(config)
    r2_cfg = config["round2"]

    results_root = resolve_path(config, "results_dir")
    results_dir = results_root / str(r2_cfg.get("results_subdir", "round2"))
    round1_summary_raw = Path(str(r2_cfg.get("round1_summary_path", "results/round1/round1_subjects.json")))
    round1_summary_path = (
        round1_summary_raw
        if round1_summary_raw.is_absolute()
        else (Path(config["_root"]) / round1_summary_raw).resolve()
    )

    print("load THINGS-EEG2 photo records", flush=True)
    dataset = load_things_eeg2(config)
    train_images = dataset.train_images
    test_images = dataset.test_images
    train_paths = [record.path for record in train_images]
    test_paths = [record.path for record in test_images]

    val_concepts = _val_concepts(train_images, int(config["adapter"]["n_val_concepts"]))
    fit_idx_list, val_idx_list = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx_list, dtype=np.int64)
    val_idx = np.asarray(val_idx_list, dtype=np.int64)

    print("load THINGS-EEG2 subject EEG (window columns only) and noise ceilings", flush=True)
    (
        loaded_subjects,
        excluded_subjects,
        subject_targets,
        avg_targets,
        ceilings_resolved,
        _window_mask,
    ) = _load_subjects_windowed(config, round1_summary_path)

    configured_encoders = dict(r2_cfg["encoders"])
    if encoders is not None:
        unknown = [name for name in encoders if name not in configured_encoders]
        if unknown:
            raise ValueError(
                f"Unknown encoder(s): {unknown}. Available: {list(configured_encoders)}"
            )
        encoder_specs = {name: configured_encoders[name] for name in encoders}
    else:
        encoder_specs = configured_encoders

    sweep_widths = [int(k) for k in (widths if widths is not None else r2_cfg["widths"])]

    def _loader(enc_name: str) -> tuple[np.ndarray, np.ndarray]:
        return _load_encoder_raw_features(
            enc_name,
            encoder_specs[enc_name],
            config,
            train_paths,
            test_paths,
        )

    return run_round2_sweep(
        encoder_specs=encoder_specs,
        feature_loader=_loader,
        loaded_subjects=loaded_subjects,
        excluded_subjects=excluded_subjects,
        subject_targets=subject_targets,
        avg_targets=avg_targets,
        ceilings_resolved=ceilings_resolved,
        fit_idx=fit_idx,
        val_idx=val_idx,
        widths=sweep_widths,
        alpha_grid=config["ridge"]["alpha_grid"],
        results_dir=results_dir,
        seed=int(config["seed"]),
        scale_min=float(config["image_features"]["scale_min"]),
        scale_max=float(config["image_features"]["scale_max"]),
        window_ms=(
            float(config["eeg"]["window_start_ms"]),
            float(config["eeg"]["window_end_ms"]),
        ),
        saturation_tol=float(r2_cfg.get("saturation_tolerance", 0.01)),
        flat_curve_threshold=float(r2_cfg.get("flat_curve_threshold", 0.02)),
        ceiling_stop_threshold=float(r2_cfg.get("ceiling_stop_threshold", 1.0)),
        base_round3_width=int(r2_cfg.get("base_round3_width", 64)),
        rising_reference_k=int(r2_cfg.get("rising_reference_k", 256)),
        beyond_peak_width=int(r2_cfg.get("beyond_peak_width", 512)),
        a10_usd_per_sec=float(config["adapter"].get("a10_usd_per_sec", 0.000275)),
        on_checkpoint=on_checkpoint,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Round 2 / Gate 2 no-dish encoder-family and width selection."
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "round2_selection.yaml"),
    )
    parser.add_argument(
        "--encoders",
        nargs="+",
        default=None,
        help="Optional subset of encoder keys from configs/round2_selection.yaml.",
    )
    parser.add_argument(
        "--widths",
        nargs="+",
        type=int,
        default=None,
        help="Optional subset of widths k to evaluate.",
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.limit is not None:
        raise RuntimeError("Round 2 uses the full THINGS-EEG2 photo sets, not --limit")
    run_round2_selection(
        args.config,
        encoders=args.encoders,
        widths=args.widths,
    )


if __name__ == "__main__":
    main()
