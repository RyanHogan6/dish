#!/usr/bin/env python3
"""Round 1: score DINOv3, the lab VAE, and pixel PCA against THINGS-EEG2 subjects."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.checkpoint import CheckpointCallback, CheckpointStore, atomic_write_json, atomic_write_text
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
from src.fast_ridge import (
    EEGTargetSet,
    fast_choose_eeg_alpha_with_score,
    resolve_device,
    score_feature_matrix_targets,
)
from src.network import build_network
from src.round1 import (
    assert_eeg_shapes,
    beats_both_on_raw_r,
    choose_eeg_alpha,
    eeg_score,
    gate_count_needed,
    noise_ceiling,
    paired_win_fraction,
    trim_pulses,
)
from src.spatiotemporal import fit_site_pulse_transform
from src.targets import times_to_ms, window_mask_from_times
from src.vae import ConvVAE
from scripts.run_noise_wiring import _val_concepts
from scripts.run_vae_baseline import _load_resized
from scripts.run_vae_repair_score import SITE_PADS, _encode, _scale_pulses

ENCODERS = ("dino", "vae", "pixel_pca")


def _dish_cfg(base, wiring: int, noise_seed: int, recurrent: bool):
    cfg = copy.deepcopy(base)
    cfg["seed"] = int(wiring)
    cfg["noise_seed"] = int(noise_seed)
    cfg["dish"]["pulse_mode"] = "amplitude"
    cfg["dish"]["pulse_amplitude"] = 36.0
    cfg["dish"]["stagger_steps"] = 0
    cfg["dish"]["max_rate_hz"] = 80
    cfg["dish"]["recurrent"] = bool(recurrent)
    cfg["dish"]["membrane_noise"] = True
    cfg["dish"]["membrane_noise_scale"] = 1.0
    return cfg


def _dish_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _simulate_binned(cfg, pulses):
    dish = build_network(cfg)
    binned = dish.transform_spatiotemporal(
        pulses,
        batch_size=int(cfg["dish"]["batch_size"]),
        stim_pad_indices=np.asarray(SITE_PADS, dtype=np.int64),
        warmup_steps=int(cfg["dish"]["warmup_steps"]),
        frame_steps=int(cfg["dish"]["frame_steps"]),
        response_steps=int(cfg["dish"]["response_steps"]),
        n_bins=int(cfg["dish"]["n_bins"]),
        record_mode="both",
        device=_dish_device(),
    )
    return binned.astype(np.float16)


def _flat_from_path(path: str | Path) -> np.ndarray:
    binned = np.load(path)
    flat = binned.reshape(binned.shape[0], -1).astype(np.float32)
    del binned
    return flat


def _window(config, times_s):
    times_ms = times_to_ms(times_s, float(config["eeg"]["time_unit_seconds_if_max_abs_below"]))
    return window_mask_from_times(
        times_ms,
        float(config["eeg"]["window_start_ms"]),
        float(config["eeg"]["window_end_ms"]),
    )


def _load_or_build_pulses(config, train_images, test_images, results_dir: Path, encoders=ENCODERS):
    wanted = tuple(encoders)
    pulses = {}
    train_images_64 = None
    test_images_64 = None
    if "vae" in wanted or "pixel_pca" in wanted:
        cache = results_dir / "vae_cache"
        cache.mkdir(parents=True, exist_ok=True)
        train_cache = cache / "train_64.npy"
        test_cache = cache / "test_64.npy"
        if train_cache.exists():
            print("load cached 64x64 training photos", flush=True)
            train_images_64 = np.load(train_cache)
        else:
            print("cache 64x64 training photos", flush=True)
            train_images_64 = _load_resized([record.path for record in train_images])
            np.save(train_cache, train_images_64)
        if test_cache.exists():
            print("load cached 64x64 test photos", flush=True)
            test_images_64 = np.load(test_cache)
        else:
            print("cache 64x64 test photos", flush=True)
            test_images_64 = _load_resized([record.path for record in test_images])
            np.save(test_cache, test_images_64)

    if "vae" in wanted:
        weights = results_dir / "vae_repaired.pt"
        if not weights.is_file():
            raise FileNotFoundError(f"Missing repaired VAE weights at {weights}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"encode VAE pulses on {device}", flush=True)
        model = ConvVAE(64).to(device)
        model.load_state_dict(torch.load(weights, map_location=device))
        train_vae = _encode(model, train_images_64, device)
        test_vae = _encode(model, test_images_64, device)
        pulses["vae"] = _scale_pulses(train_vae, test_vae)
        del model, train_vae, test_vae
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "dino" in wanted:
        cache_dir = resolve_path(config, "cache_dir")
        cache_dir.mkdir(parents=True, exist_ok=True)
        train_map_path = cache_dir / f"train_{config['encoder']['cache_filename']}"
        test_map_path = cache_dir / f"test_{config['encoder']['cache_filename']}"
        if train_map_path.exists() and test_map_path.exists():
            print("load cached DINOv3 mid-layer maps", flush=True)
            train_maps = np.load(train_map_path)
            test_maps = np.load(test_map_path)
        else:
            print("encode DINOv3 mid-layer maps", flush=True)
            encoder = build_encoder(config)
            pool_rows = int(config["stimulus"]["pool_rows"])
            pool_cols = int(config["stimulus"]["pool_cols"])
            layer = int(config["encoder"]["mid_layer_index"])
            train_maps = encoder.encode_mid_patch_maps(
                [record.path for record in train_images], layer, pool_rows, pool_cols
            )
            test_maps = encoder.encode_mid_patch_maps(
                [record.path for record in test_images], layer, pool_rows, pool_cols
            )
            np.save(train_map_path, train_maps)
            np.save(test_map_path, test_maps)
        print("fit DINOv3 site pulse transform on training maps", flush=True)
        pulse_transform = fit_site_pulse_transform(train_maps, config)
        pulses["dino"] = (
            pulse_transform.transform(train_maps),
            pulse_transform.transform(test_maps),
        )
        del train_maps, test_maps

    if "pixel_pca" in wanted:
        print("fit pixel PCA on training photos", flush=True)
        pixel_pca = PCA(n_components=64, random_state=0)
        train_pix = pixel_pca.fit_transform(
            train_images_64.reshape(len(train_images_64), -1)
        ).astype(np.float32)
        test_pix = pixel_pca.transform(
            test_images_64.reshape(len(test_images_64), -1)
        ).astype(np.float32)
        pulses["pixel_pca"] = _scale_pulses(train_pix, test_pix)
    return pulses


def _ensure_subject(config, discovered, subject: str) -> dict:
    raw = resolve_path(config, "raw_dir")
    extracted = resolve_path(config, "extracted_dir")
    item = discovered[subject]
    print(
        f"resolved {subject} name={item['name']} id={item['osf_id']} size={item['size']}",
        flush=True,
    )
    zip_path = raw / item["name"]
    extracted_dir = extracted / subject
    train_path = extracted_dir / config["dataset"]["eeg_train_filename"]
    test_path = extracted_dir / config["dataset"]["eeg_test_filename"]
    if not (train_path.is_file() and test_path.is_file()):
        download_discovered_file(item, zip_path)
        extract_subject_zip(zip_path, extracted, subject)
        zip_path.unlink(missing_ok=True)
    train = _load_eeg_dict(train_path)
    test = _load_eeg_dict(test_path)
    shapes = assert_eeg_shapes(
        train.data,
        test.data,
        config["dataset"]["expected_train_shape"],
        config["dataset"]["expected_test_shape"],
    )
    return {
        "subject": subject,
        "osf_name": item["name"],
        "osf_id": item["osf_id"],
        "osf_size": item["size"],
        "shapes": shapes,
        "train": train,
        "test": test,
    }


def _score_no_dish(train_p, test_p, train_avg, test_avg, window, fit_idx, val_idx, config):
    train_x = train_p.reshape(len(train_p), -1)
    test_x = test_p.reshape(len(test_p), -1)
    alpha = choose_eeg_alpha(
        train_x[fit_idx], train_x[val_idx], train_avg[fit_idx], train_avg[val_idx], window, config
    )
    score = eeg_score(train_x, test_x, train_avg, test_avg, window, alpha, int(config["seed"]))
    return score, alpha, train_x, test_x


def _score_features(train_x, test_x, train_avg, test_avg, window, fit_idx, val_idx, config):
    alpha = choose_eeg_alpha(
        train_x[fit_idx], train_x[val_idx], train_avg[fit_idx], train_avg[val_idx], window, config
    )
    score = eeg_score(train_x, test_x, train_avg, test_avg, window, alpha, int(config["seed"]))
    return score, alpha


def _choose_matched_k(
    pulses,
    train_window,
    fit_idx,
    val_idx,
    config,
    tolerance,
    *,
    device: str = "auto",
):
    alpha_grid = [float(a) for a in config["ridge"]["alpha_grid"]]
    default_alpha = float(config["ridge"]["alpha"])
    fit_y = train_window[fit_idx]
    val_y = train_window[val_idx]
    full_scores = {}
    scans = {}
    for name, (train_p, _) in pulses.items():
        train_x = train_p.reshape(len(train_p), -1)
        _, full_r = fast_choose_eeg_alpha_with_score(
            train_x[fit_idx],
            train_x[val_idx],
            fit_y,
            val_y,
            None,
            alpha_grid,
            default_alpha=default_alpha,
            device=device,
        )
        full_scores[name] = float(full_r)
        scans[name] = []
        for k in range(1, 65):
            train_trim, _ = trim_pulses(train_p, train_p, fit_idx, k)
            trim_x = train_trim.reshape(len(train_trim), -1)
            alpha_k, val_r = fast_choose_eeg_alpha_with_score(
                trim_x[fit_idx],
                trim_x[val_idx],
                fit_y,
                val_y,
                None,
                alpha_grid,
                default_alpha=default_alpha,
                device=device,
            )
            scans[name].append({"k": k, "val_eeg_r": float(val_r), "alpha": float(alpha_k)})
    target = float(min(full_scores.values()))
    chosen = {}
    for name in ENCODERS:
        best = min(scans[name], key=lambda row: (abs(row["val_eeg_r"] - target), row["k"]))
        chosen[name] = best
    matched_scores = [chosen[name]["val_eeg_r"] for name in ENCODERS]
    return {
        "target_val_eeg_r": target,
        "full_val_eeg_r": full_scores,
        "chosen": chosen,
        "matched_span": float(max(matched_scores) - min(matched_scores)),
        "within_tolerance": float(max(matched_scores) - min(matched_scores)) <= float(tolerance) + 1e-9,
        "scans": scans,
    }


def _run_dish_grid(
    config,
    pulses,
    setting,
    spike_dir: Path,
    encoders=None,
    conditions=None,
):
    spike_dir.mkdir(parents=True, exist_ok=True)
    records = []
    wirings = [int(v) for v in config["noise_wiring"]["seeds"]]
    noises = [int(v) for v in config["adapter"]["audit_noise_seeds"]]
    wanted_encoders = tuple(encoders) if encoders is not None else tuple(pulses)
    wanted_conditions = (
        tuple(conditions)
        if conditions is not None
        else ("connections_on", "connections_off")
    )
    print(
        f"dish grid {setting} on {_dish_device()} "
        f"encoders={','.join(wanted_encoders)} conditions={','.join(wanted_conditions)}",
        flush=True,
    )
    for recurrent, condition in ((True, "connections_on"), (False, "connections_off")):
        if condition not in wanted_conditions:
            continue
        for name in wanted_encoders:
            train_p, test_p = pulses[name]
            for wiring in wirings:
                for noise_seed in noises:
                    stem = f"{setting}_{condition}_{name}_w{wiring}_n{noise_seed}"
                    train_path = spike_dir / f"{stem}_train.npy"
                    test_path = spike_dir / f"{stem}_test.npy"
                    if train_path.exists() and test_path.exists():
                        print(f"reuse spikes {stem}", flush=True)
                    else:
                        print(f"simulate {stem} on {_dish_device()}", flush=True)
                        cfg = _dish_cfg(config, wiring, noise_seed, recurrent)
                        train_binned = _simulate_binned(cfg, train_p)
                        test_binned = _simulate_binned(cfg, test_p)
                        np.save(train_path, train_binned)
                        np.save(test_path, test_binned)
                        del train_binned, test_binned
                    records.append(
                        {
                            "setting": setting,
                            "condition": condition,
                            "encoder": name,
                            "wiring_seed": wiring,
                            "noise_seed": noise_seed,
                            "train_path": str(train_path),
                            "test_path": str(test_path),
                        }
                    )
    return records


def _subject_window_and_ceiling(subject_pack, window, ceiling_cfg, cached_ceiling=None):
    train_avg = averaged_eeg(subject_pack["train"])
    test_avg = averaged_eeg(subject_pack["test"])
    train_win = np.ascontiguousarray(train_avg[:, :, window])
    test_win = np.ascontiguousarray(test_avg[:, :, window])
    del train_avg, test_avg
    if cached_ceiling is not None:
        ceiling = cached_ceiling
    else:
        ceiling = noise_ceiling(
            subject_pack["test"].data,
            window,
            int(ceiling_cfg["ceiling_splits"]),
            int(ceiling_cfg["ceiling_seed"]),
        )
    return train_win, test_win, ceiling


def _normalized(score, ceiling):
    if ceiling is None or ceiling <= 0:
        return None
    return float(score) / float(ceiling)


def _build_target_sets(
    loaded_subjects: list[str],
    train_windows: dict[str, np.ndarray],
    test_windows: dict[str, np.ndarray],
) -> tuple[list[EEGTargetSet], list[EEGTargetSet]]:
    subject_targets = [
        EEGTargetSet(name=s, train_window=train_windows[s], test_window=test_windows[s])
        for s in loaded_subjects
    ]
    avg_target = EEGTargetSet(
        name="average",
        train_window=np.mean([train_windows[s] for s in loaded_subjects], axis=0),
        test_window=np.mean([test_windows[s] for s in loaded_subjects], axis=0),
    )
    loso_targets: list[EEGTargetSet] = []
    if len(loaded_subjects) > 1:
        for held in loaded_subjects:
            others = [s for s in loaded_subjects if s != held]
            loso_targets.append(
                EEGTargetSet(
                    name=f"loso:{held}",
                    train_window=np.mean([train_windows[s] for s in others], axis=0),
                    test_window=test_windows[held],
                )
            )
    all_targets = [*subject_targets, avg_target, *loso_targets]
    return subject_targets, all_targets


def _score_no_dish_block(
    *,
    key: str,
    train_p: np.ndarray,
    test_p: np.ndarray,
    targets: list[EEGTargetSet],
    loaded_subjects: list[str],
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    alpha_grid: list[float],
    default_alpha: float,
    checkpoint_store: CheckpointStore,
    device: str,
) -> dict[str, dict[str, float]]:
    cached = checkpoint_store.load(key)
    if cached is not None:
        if not checkpoint_store.is_recorded(key):
            subj_mean = float(np.mean([cached[s]["eeg_r"] for s in loaded_subjects]))
            summary = f"mean_r={subj_mean:.4f}"
            if "average" in cached:
                summary += f" avg_r={cached['average']['eeg_r']:.4f}"
            checkpoint_store.update_running_score(key, summary)
            checkpoint_store.mark_resumed(key, progress_summary=summary)
        return cached

    train_x = train_p.reshape(len(train_p), -1)
    test_x = test_p.reshape(len(test_p), -1)
    scored = score_feature_matrix_targets(
        train_x,
        test_x,
        targets,
        fit_idx,
        val_idx,
        alpha_grid,
        default_alpha=default_alpha,
        device=device,
        shuffled_target_names=loaded_subjects,
        shuffle_seed=0,
    )
    subj_mean = float(np.mean([scored[s]["eeg_r"] for s in loaded_subjects]))
    summary = f"mean_r={subj_mean:.4f}"
    if "average" in scored:
        summary += f" avg_r={scored['average']['eeg_r']:.4f}"
    checkpoint_store.update_running_score(key, summary)
    checkpoint_store.save(key, scored, progress_summary=summary)
    return scored


def _score_dish_wiring_block(
    *,
    key: str,
    block_records: list[dict[str, Any]],
    targets: list[EEGTargetSet],
    loaded_subjects: list[str],
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    alpha_grid: list[float],
    default_alpha: float,
    checkpoint_store: CheckpointStore,
    device: str,
) -> list[dict[str, Any]]:
    cached = checkpoint_store.load(key)
    if cached is not None:
        if not checkpoint_store.is_recorded(key):
            subj_vals = [row["targets"][s]["eeg_r"] for row in cached for s in loaded_subjects]
            summary = f"mean_r={float(np.mean(subj_vals)):.4f} ({len(cached)} seeds)"
            checkpoint_store.update_running_score(key, summary)
            checkpoint_store.mark_resumed(key, progress_summary=summary)
        return cached

    block_rows: list[dict[str, Any]] = []
    for record in block_records:
        train_x = _flat_from_path(record["train_path"])
        test_x = _flat_from_path(record["test_path"])
        scored = score_feature_matrix_targets(
            train_x,
            test_x,
            targets,
            fit_idx,
            val_idx,
            alpha_grid,
            default_alpha=default_alpha,
            device=device,
        )
        del train_x, test_x
        block_rows.append(
            {
                "wiring_seed": int(record["wiring_seed"]),
                "noise_seed": int(record["noise_seed"]),
                "targets": scored,
            }
        )
    subj_vals = [row["targets"][s]["eeg_r"] for row in block_rows for s in loaded_subjects]
    summary = f"mean_r={float(np.mean(subj_vals)):.4f} ({len(block_rows)} seeds)"
    checkpoint_store.update_running_score(key, summary)
    checkpoint_store.save(key, block_rows, progress_summary=summary)
    return block_rows


def _wiring_groups(
    records: list[dict[str, Any]],
    condition: str,
    encoder: str,
) -> list[tuple[int, list[dict[str, Any]]]]:
    by_wiring: dict[int, list[dict[str, Any]]] = {}
    order: list[int] = []
    for record in records:
        if record["condition"] != condition or record["encoder"] != encoder:
            continue
        wiring = int(record["wiring_seed"])
        if wiring not in by_wiring:
            by_wiring[wiring] = []
            order.append(wiring)
        by_wiring[wiring].append(record)
    return [(w, by_wiring[w]) for w in order]


def score_round1_blocks(
    *,
    loaded_subjects: list[str],
    train_windows: dict[str, np.ndarray],
    test_windows: dict[str, np.ndarray],
    ceilings: dict[str, dict[str, Any]],
    settings: dict[str, tuple[dict[str, tuple[np.ndarray, np.ndarray]], list[dict[str, Any]]]],
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    config: dict[str, Any],
    checkpoint_store: CheckpointStore,
    encoders: tuple[str, ...] = ENCODERS,
    device: str = "auto",
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Score all Round 1 no-dish and dish blocks with single-load inversion and checkpointing."""
    alpha_grid = [float(a) for a in config["ridge"]["alpha_grid"]]
    default_alpha = float(config["ridge"]["alpha"])
    subject_targets, all_targets = _build_target_sets(loaded_subjects, train_windows, test_windows)

    # Count total blocks when not pre-configured so stdout displays accurate [k/N] and ETA.
    total_blocks = 0
    for _, (_, records) in settings.items():
        total_blocks += len(encoders)
        for condition in ("connections_on", "connections_off"):
            for encoder in encoders:
                total_blocks += len(_wiring_groups(records, condition, encoder))
    if checkpoint_store.total_units < total_blocks:
        checkpoint_store.set_total(total_blocks)

    no_dish_results: dict[tuple[str, str], dict[str, dict[str, float]]] = {}
    dish_results: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

    for setting, (pulse_map, records) in settings.items():
        for encoder in encoders:
            no_dish_key = f"no_dish_{setting}_{encoder}"
            no_dish_results[(setting, encoder)] = _score_no_dish_block(
                key=no_dish_key,
                train_p=pulse_map[encoder][0],
                test_p=pulse_map[encoder][1],
                targets=all_targets,
                loaded_subjects=loaded_subjects,
                fit_idx=fit_idx,
                val_idx=val_idx,
                alpha_grid=alpha_grid,
                default_alpha=default_alpha,
                checkpoint_store=checkpoint_store,
                device=device,
            )

        for condition in ("connections_on", "connections_off"):
            targets = all_targets if condition == "connections_on" else subject_targets
            for encoder in encoders:
                combined_rows: list[dict[str, Any]] = []
                for wiring, block_records in _wiring_groups(records, condition, encoder):
                    block_key = f"dish_{setting}_{condition}_{encoder}_w{wiring}"
                    block_rows = _score_dish_wiring_block(
                        key=block_key,
                        block_records=block_records,
                        targets=targets,
                        loaded_subjects=loaded_subjects,
                        fit_idx=fit_idx,
                        val_idx=val_idx,
                        alpha_grid=alpha_grid,
                        default_alpha=default_alpha,
                        checkpoint_store=checkpoint_store,
                        device=device,
                    )
                    combined_rows.extend(block_rows)
                dish_results[(setting, condition, encoder)] = combined_rows

    per_subject: dict[str, Any] = {}
    score_table: list[dict[str, Any]] = []
    for subject in loaded_subjects:
        ceiling_val = ceilings[subject]["ceiling"]
        per_subject[subject] = {}
        for setting in settings:
            per_subject[subject][setting] = {}
            for encoder in encoders:
                nd = no_dish_results[(setting, encoder)][subject]
                no_dish = float(nd["eeg_r"])
                alpha = float(nd["alpha"])
                shuffled = float(nd["shuffled_eeg_r"])
                on_rows = [
                    {
                        "wiring_seed": int(row["wiring_seed"]),
                        "noise_seed": int(row["noise_seed"]),
                        "eeg_r": float(row["targets"][subject]["eeg_r"]),
                        "alpha": float(row["targets"][subject]["alpha"]),
                    }
                    for row in dish_results[(setting, "connections_on", encoder)]
                ]
                off_rows = [
                    {
                        "wiring_seed": int(row["wiring_seed"]),
                        "noise_seed": int(row["noise_seed"]),
                        "eeg_r": float(row["targets"][subject]["eeg_r"]),
                        "alpha": float(row["targets"][subject]["alpha"]),
                    }
                    for row in dish_results[(setting, "connections_off", encoder)]
                ]
                dish_mean = float(np.mean([row["eeg_r"] for row in on_rows]))
                off_mean = float(np.mean([row["eeg_r"] for row in off_rows])) if off_rows else 0.0
                kept = dish_mean / no_dish if no_dish else None
                block = {
                    "no_dish_eeg_r": no_dish,
                    "no_dish_alpha": alpha,
                    "dish_eeg_r": dish_mean,
                    "dish_rows": on_rows,
                    "connections_off_rows": off_rows,
                    "connections_off_eeg_r": off_mean,
                    "kept_fraction": kept,
                    "shuffled_eeg_r": shuffled,
                    "no_dish_over_ceiling": _normalized(no_dish, ceiling_val),
                    "dish_over_ceiling": _normalized(dish_mean, ceiling_val),
                }
                per_subject[subject][setting][encoder] = block
                score_table.append(
                    {
                        "setting": setting,
                        "subject": subject,
                        "encoder": encoder,
                        "no_dish_eeg_r": no_dish,
                        "dish_eeg_r": dish_mean,
                        "kept_fraction": kept,
                        "no_dish_over_ceiling": block["no_dish_over_ceiling"],
                        "dish_over_ceiling": block["dish_over_ceiling"],
                    }
                )

    average_scores: dict[str, Any] = {}
    loso: dict[str, Any] = {}
    for setting in settings:
        average_scores[setting] = {}
        loso[setting] = {}
        for encoder in encoders:
            avg_nd = float(no_dish_results[(setting, encoder)]["average"]["eeg_r"])
            avg_on_rows = [
                {
                    "wiring_seed": int(row["wiring_seed"]),
                    "noise_seed": int(row["noise_seed"]),
                    "eeg_r": float(row["targets"]["average"]["eeg_r"]),
                    "alpha": float(row["targets"]["average"]["alpha"]),
                }
                for row in dish_results[(setting, "connections_on", encoder)]
            ]
            average_scores[setting][encoder] = {
                "no_dish_eeg_r": avg_nd,
                "dish_eeg_r": float(np.mean([row["eeg_r"] for row in avg_on_rows])),
                "dish_rows": avg_on_rows,
            }
        if len(loaded_subjects) > 1:
            for held in loaded_subjects:
                loso_key = f"loso:{held}"
                loso[setting][held] = {}
                for encoder in encoders:
                    held_nd = float(no_dish_results[(setting, encoder)][loso_key]["eeg_r"])
                    held_on_scores = [
                        float(row["targets"][loso_key]["eeg_r"])
                        for row in dish_results[(setting, "connections_on", encoder)]
                    ]
                    loso[setting][held][encoder] = {
                        "no_dish_eeg_r": held_nd,
                        "dish_eeg_r": float(np.mean(held_on_scores)),
                    }

    return per_subject, score_table, average_scores, loso


def _write_gate_markdown(path: Path, summary: dict) -> None:
    lines = [
        "# Round 1 gate",
        "",
        "Round 2 was not started.",
        "",
        "## sub-01 reproduction",
        "",
    ]
    repro = summary["sub01_reproduction"]
    lines.append(
        f"- no-dish DINOv3: {repro['no_dish_eeg_r']:.4f} against 0.490 "
        f"({'pass' if repro['no_dish_ok'] else 'fail'})"
    )
    lines.append(
        f"- after-dish DINOv3: {repro['dish_eeg_r']:.4f} against 0.325 "
        f"({'pass' if repro['dish_ok'] else 'fail'})"
    )
    lines.append(f"- reproduction: {'pass' if repro['passed'] else 'fail'}")
    lines.extend(["", "## Downloaded subjects", ""])
    for row in summary["downloads"]:
        lines.append(
            f"- {row['subject']}: {row['osf_name']} id={row['osf_id']} "
            f"size={row['osf_size']} shapes_ok={row['shapes']['ok']}"
        )
        if not row["shapes"]["ok"]:
            lines.append(
                f"  excluded: train {row['shapes']['train_shape']} "
                f"test {row['shapes']['test_shape']}"
            )
    lines.extend(["", "## Noise ceilings", ""])
    for subject, ceiling in summary["ceilings"].items():
        lines.append(f"- {subject}: {ceiling['ceiling']:.4f}")
    lines.extend(["", "## Scores", ""])
    lines.append(
        "| setting | subject | encoder | no-dish r | after-dish r | kept | no-dish / ceiling | after-dish / ceiling |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in summary["score_table"]:
        lines.append(
            "| {setting} | {subject} | {encoder} | {no_dish:.4f} | {dish:.4f} | {kept:.4f} | {ndc} | {dc} |".format(
                setting=row["setting"],
                subject=row["subject"],
                encoder=row["encoder"],
                no_dish=row["no_dish_eeg_r"],
                dish=row["dish_eeg_r"],
                kept=row["kept_fraction"],
                ndc=("" if row["no_dish_over_ceiling"] is None else f"{row['no_dish_over_ceiling']:.4f}"),
                dc=("" if row["dish_over_ceiling"] is None else f"{row['dish_over_ceiling']:.4f}"),
            )
        )
    lines.extend(
        [
            "",
            "## Gate 1a",
            "",
            "Full-setting raw EEG r: DINOv3 must beat both the repaired VAE and pixel PCA.",
            "",
            summary["gate_1a"]["decision"],
            "",
            summary["gate_1a"]["reason"],
            "",
        ]
    )
    lines.extend(["## Gate 1b", "", summary["gate_1b"]["decision"], "", summary["gate_1b"]["reason"], ""])
    atomic_write_text(path, "\n".join(lines) + "\n")


def run_round1(
    *,
    config_path: str | Path,
    stage: str = "full",
    limit: int | None = None,
    on_checkpoint: CheckpointCallback | None = None,
    device: str = "auto",
    encoders: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    if limit is not None:
        raise RuntimeError("Round 1 uses the full photo sets, not --limit")
    config = load_config(config_path)
    started = time.time()
    ridge_device = resolve_device(device)
    results_dir = resolve_path(config, "results_dir") / "round1"
    results_dir.mkdir(parents=True, exist_ok=True)
    spike_dir = results_dir / "spikes"
    ckpt_dir = results_dir / "checkpoints"
    progress_path = results_dir / "progress.md"

    discovered = discover_subject_archives(
        list(config["osf"]["subjects"]),
        str(config["osf"]["list_url"]),
    )
    for subject, item in discovered.items():
        print(
            f"discovered {subject} name={item['name']} id={item['osf_id']} size={item['size']}",
            flush=True,
        )

    print("load THINGS-EEG2 photo records and sub-01 EEG", flush=True)
    dataset = load_things_eeg2(config)
    train_images = dataset.train_images
    test_images = dataset.test_images
    val_concepts = _val_concepts(train_images, int(config["adapter"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)

    stage_encoders = encoders if encoders is not None else (("dino",) if stage == "sub01" else ENCODERS)
    pulses = _load_or_build_pulses(
        config,
        train_images,
        test_images,
        resolve_path(config, "results_dir"),
        encoders=stage_encoders,
    )
    downloads = []
    loaded_subjects: list[str] = []
    excluded = []
    train_windows: dict[str, np.ndarray] = {}
    test_windows: dict[str, np.ndarray] = {}
    ceilings: dict[str, dict[str, Any]] = {}

    subjects_now = ["sub-01"] if stage == "sub01" else list(config["osf"]["subjects"])
    if stage == "full":
        repro_path = results_dir / "sub01_reproduction.json"
        if not repro_path.is_file():
            raise RuntimeError("Run --stage sub01 and pass the reproduction check first")
        repro = json.loads(repro_path.read_text(encoding="utf-8"))
        if not repro.get("passed"):
            raise RuntimeError("sub-01 reproduction failed; not fetching the other subjects")

    wirings = [int(v) for v in config["noise_wiring"]["seeds"]]
    expected_units = (
        1 + len(wirings)
        if stage == "sub01"
        else 1 + 2 * len(ENCODERS) + 2 * 2 * len(ENCODERS) * len(wirings)
    )
    checkpoint_store = CheckpointStore(
        ckpt_dir,
        progress_path=progress_path,
        title=f"Round 1 scoring ({stage})",
        total_units=expected_units,
        on_checkpoint=on_checkpoint,
        metadata={"stage": stage, "ridge_device": ridge_device},
    )
    cached_ceilings = checkpoint_store.load("ceilings") or {}

    window: np.ndarray | None = None
    for subject in subjects_now:
        pack = _ensure_subject(config, discovered, subject)
        downloads.append(
            {
                "subject": subject,
                "osf_name": pack["osf_name"],
                "osf_id": pack["osf_id"],
                "osf_size": pack["osf_size"],
                "shapes": pack["shapes"],
            }
        )
        if not pack["shapes"]["ok"]:
            excluded.append(subject)
            print(f"excluding {subject}: shapes {pack['shapes']}", flush=True)
            continue
        if window is None:
            window = _window(config, pack["train"].times_s)
        print(f"window {subject} EEG and estimate noise ceiling", flush=True)
        train_win, test_win, ceiling = _subject_window_and_ceiling(
            pack,
            window,
            config["round1"],
            cached_ceiling=cached_ceilings.get(subject),
        )
        train_windows[subject] = train_win
        test_windows[subject] = test_win
        ceilings[subject] = ceiling
        loaded_subjects.append(subject)
        del pack
    gc.collect()

    if "sub-01" not in train_windows or window is None:
        raise RuntimeError("sub-01 failed the shape assertion")

    if stage == "full" and set(ceilings) != set(cached_ceilings):
        checkpoint_store.save(
            "ceilings",
            ceilings,
            progress_summary=f"{len(ceilings)} subjects",
            advance=False,
        )

    # Full-setting dish recordings, reused for every subject.
    # sub-01 reproduction only needs DINOv3 with connections on.
    if stage == "sub01":
        full_records = _run_dish_grid(
            config,
            pulses,
            "full",
            spike_dir,
            encoders=("dino",),
            conditions=("connections_on",),
        )
    else:
        full_records = _run_dish_grid(config, pulses, "full", spike_dir)

    alpha_grid = [float(a) for a in config["ridge"]["alpha_grid"]]
    default_alpha = float(config["ridge"]["alpha"])

    # sub-01 reproduction on the full setting (single-load batched across all loaded targets).
    _, repro_targets = _build_target_sets(loaded_subjects, train_windows, test_windows)
    repro_prefix = "sub01_" if stage == "sub01" else ""
    print(f"score DINOv3 no-dish EEG r on {ridge_device}", flush=True)
    dino_no_dish_scored = _score_no_dish_block(
        key=f"{repro_prefix}no_dish_full_dino",
        train_p=pulses["dino"][0],
        test_p=pulses["dino"][1],
        targets=repro_targets if stage == "full" else [repro_targets[0]],
        loaded_subjects=loaded_subjects,
        fit_idx=fit_idx,
        val_idx=val_idx,
        alpha_grid=alpha_grid,
        default_alpha=default_alpha,
        checkpoint_store=checkpoint_store,
        device=ridge_device,
    )
    dino_no_dish = float(dino_no_dish_scored["sub-01"]["eeg_r"])

    print(f"score DINOv3 dish EEG r from saved spikes on {ridge_device}", flush=True)
    dino_dish_rows = []
    for wiring, block_records in _wiring_groups(full_records, "connections_on", "dino"):
        block_rows = _score_dish_wiring_block(
            key=f"{repro_prefix}dish_full_connections_on_dino_w{wiring}",
            block_records=block_records,
            targets=repro_targets if stage == "full" else [repro_targets[0]],
            loaded_subjects=loaded_subjects,
            fit_idx=fit_idx,
            val_idx=val_idx,
            alpha_grid=alpha_grid,
            default_alpha=default_alpha,
            checkpoint_store=checkpoint_store,
            device=ridge_device,
        )
        for row in block_rows:
            dino_dish_rows.append(
                {
                    "wiring_seed": int(row["wiring_seed"]),
                    "noise_seed": int(row["noise_seed"]),
                    "eeg_r": float(row["targets"]["sub-01"]["eeg_r"]),
                    "alpha": float(row["targets"]["sub-01"]["alpha"]),
                }
            )

    dino_dish = float(np.mean([row["eeg_r"] for row in dino_dish_rows]))
    no_dish_ok = abs(dino_no_dish - float(config["round1"]["reproduce_no_dish"])) <= float(
        config["round1"]["reproduce_no_dish_tol"]
    )
    dish_ok = float(config["round1"]["weekend_dish_min"]) <= dino_dish <= float(
        config["round1"]["weekend_dish_max"]
    )
    repro = {
        "no_dish_eeg_r": dino_no_dish,
        "dish_eeg_r": dino_dish,
        "no_dish_ok": no_dish_ok,
        "dish_ok": dish_ok,
        "passed": bool(no_dish_ok and dish_ok),
        "dish_rows": dino_dish_rows,
    }
    atomic_write_json(results_dir / "sub01_reproduction.json", repro)
    print(json.dumps({k: repro[k] for k in repro if k != "dish_rows"}, indent=2), flush=True)
    if stage == "sub01":
        checkpoint_store.finish()
        if not repro["passed"]:
            raise RuntimeError("sub-01 did not reproduce the weekend DINOv3 EEG scores")
        return repro
    if not repro["passed"]:
        raise RuntimeError("sub-01 did not reproduce the weekend DINOv3 EEG scores")

    cached_match = checkpoint_store.load("matched_trim")
    if cached_match is not None:
        match = cached_match
        checkpoint_store.mark_resumed(
            "matched_trim",
            progress_summary=f"target={match['target_val_eeg_r']:.4f} span={match['matched_span']:.4f}",
        )
    else:
        match = _choose_matched_k(
            pulses,
            train_windows["sub-01"],
            fit_idx,
            val_idx,
            config,
            config["round1"]["match_tolerance"],
            device=ridge_device,
        )
        checkpoint_store.save(
            "matched_trim",
            match,
            progress_summary=f"target={match['target_val_eeg_r']:.4f} span={match['matched_span']:.4f}",
        )

    matched_pulses = {}
    for name, (train_p, test_p) in pulses.items():
        k = int(match["chosen"][name]["k"])
        matched_pulses[name] = trim_pulses(train_p, test_p, fit_idx, k)
    matched_records = _run_dish_grid(config, matched_pulses, "matched", spike_dir)

    settings = {
        "full": (pulses, full_records),
        "matched": (matched_pulses, matched_records),
    }
    per_subject, score_table, average_scores, loso = score_round1_blocks(
        loaded_subjects=loaded_subjects,
        train_windows=train_windows,
        test_windows=test_windows,
        ceilings=ceilings,
        settings=settings,
        fit_idx=fit_idx,
        val_idx=val_idx,
        config=config,
        checkpoint_store=checkpoint_store,
        encoders=ENCODERS,
        device=ridge_device,
    )

    need = gate_count_needed(len(loaded_subjects), int(config["round1"]["gate_subjects"]))

    def raw_r_wins(setting, opponents=("vae", "pixel_pca")):
        wins = []
        details = {}
        for subject in loaded_subjects:
            dino_r = float(per_subject[subject][setting]["dino"]["no_dish_eeg_r"])
            detail = {"dino_raw_r": dino_r}
            subject_win = True
            for opponent in opponents:
                other_r = float(per_subject[subject][setting][opponent]["no_dish_eeg_r"])
                detail[f"{opponent}_raw_r"] = other_r
                if not (dino_r > other_r):
                    subject_win = False
            detail["win"] = subject_win
            details[subject] = detail
            if subject_win:
                wins.append(subject)
        return wins, details

    def kept_fraction_wins(setting, opponents=("vae", "pixel_pca")):
        wins = []
        details = {}
        for subject in loaded_subjects:
            detail = {}
            subject_win = True
            for opponent in opponents:
                dino_kept = per_subject[subject][setting]["dino"]["kept_fraction"]
                other_kept = per_subject[subject][setting][opponent]["kept_fraction"]
                # Pair kept fractions by applying each run's after-dish score over the same no-dish score.
                dino_rows = [
                    {
                        **row,
                        "kept": row["eeg_r"] / per_subject[subject][setting]["dino"]["no_dish_eeg_r"],
                    }
                    for row in per_subject[subject][setting]["dino"]["dish_rows"]
                ]
                other_rows = [
                    {
                        **row,
                        "kept": row["eeg_r"] / per_subject[subject][setting][opponent]["no_dish_eeg_r"],
                    }
                    for row in per_subject[subject][setting][opponent]["dish_rows"]
                ]
                paired = paired_win_fraction(dino_rows, other_rows, key="kept")
                paired["dino_kept"] = dino_kept
                paired["opponent_kept"] = other_kept
                detail[opponent] = paired
                if not paired["majority"]:
                    subject_win = False
            details[subject] = detail
            if subject_win:
                wins.append(subject)
        return wins, details

    wins_1a, details_1a = raw_r_wins("full")
    avg_1a = beats_both_on_raw_r(
        average_scores["full"]["dino"]["no_dish_eeg_r"],
        average_scores["full"]["vae"]["no_dish_eeg_r"],
        average_scores["full"]["pixel_pca"]["no_dish_eeg_r"],
    )
    gate_1a_pass = len(wins_1a) >= need and avg_1a
    gate_1a = {
        "decision": "pass" if gate_1a_pass else "fail",
        "metric": "full_setting_raw_eeg_r",
        "wins": wins_1a,
        "n_wins": len(wins_1a),
        "needed": need,
        "average_win": avg_1a,
        "details": details_1a,
        "reason": (
            "DINOv3 beat both opponents on full-setting raw EEG r "
            f"for {len(wins_1a)} of {len(loaded_subjects)} loaded subjects"
            + (" and on the subject-average response." if avg_1a else ", but not on the subject-average response.")
        ),
    }

    wins_1b, details_1b = kept_fraction_wins("matched")
    gate_1b_pass = gate_1a_pass and len(wins_1b) >= need
    if not gate_1a_pass:
        gate_1b_decision = "fail"
        gate_1b_reason = "Gate 1a failed, so Round 1 stops as a pipeline failure."
    elif gate_1b_pass:
        gate_1b_decision = "pass"
        gate_1b_reason = (
            "At matched no-dish scores, DINOv3 kept a larger fraction than both opponents "
            f"on {len(wins_1b)} of {len(loaded_subjects)} loaded subjects."
        )
    else:
        gate_1b_decision = "fail"
        gate_1b_reason = (
            "DINOv3 is a better description of an image, but it is not better packaged "
            "for the channel, and the weekend 86% was a sub-01 artifact."
            if len(wins_1b) <= 1
            else (
                "At matched no-dish scores, DINOv3 did not keep more than both opponents "
                f"on at least {need} loaded subjects."
            )
        )
    gate_1b = {
        "decision": gate_1b_decision,
        "wins": wins_1b,
        "n_wins": len(wins_1b),
        "needed": need,
        "details": details_1b,
        "reason": gate_1b_reason,
        "round2_allowed": bool(gate_1b_pass),
    }

    elapsed = time.time() - started
    summary = {
        "experiment": "round1_subjects",
        "stage": stage,
        "window_ms": [config["eeg"]["window_start_ms"], config["eeg"]["window_end_ms"]],
        "discovered": discovered,
        "downloads": downloads,
        "loaded_subjects": loaded_subjects,
        "excluded_subjects": excluded,
        "sub01_reproduction": repro,
        "matched_trim": {
            "target_val_eeg_r": match["target_val_eeg_r"],
            "full_val_eeg_r": match["full_val_eeg_r"],
            "chosen": match["chosen"],
            "matched_span": match["matched_span"],
            "within_tolerance": match["within_tolerance"],
        },
        "ceilings": ceilings,
        "score_table": score_table,
        "per_subject": per_subject,
        "average_scores": average_scores,
        "leave_one_subject_out": loso,
        "gate_1a": gate_1a,
        "gate_1b": gate_1b,
        "seconds": elapsed,
        "gpu_cost_usd": elapsed * float(config["adapter"]["a10_usd_per_sec"]),
    }
    atomic_write_json(results_dir / "round1_subjects.json", summary)
    _write_gate_markdown(results_dir / "GATE1.md", summary)
    checkpoint_store.finish(
        extra_sections=[
            "## Gate summary",
            "",
            f"- Gate 1a: **{gate_1a['decision']}** ({gate_1a['n_wins']}/{len(loaded_subjects)} subjects)",
            f"- Gate 1b: **{gate_1b['decision']}** ({gate_1b['n_wins']}/{len(loaded_subjects)} subjects)",
        ]
    )
    print(json.dumps({"gate_1a": gate_1a["decision"], "gate_1b": gate_1b["decision"]}, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "round1_subjects.yaml"))
    parser.add_argument("--stage", choices=["sub01", "full"], default="full")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    stage_encoders = ("dino",) if args.stage == "sub01" else ENCODERS
    run_round1(
        config_path=args.config,
        stage=args.stage,
        limit=args.limit,
        device=args.device,
        encoders=stage_encoders,
    )


if __name__ == "__main__":
    main()
