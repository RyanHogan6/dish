#!/usr/bin/env python3
"""Keep the VAE's first PCA component and score EEG before and after the dish."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data.pairing import averaged_eeg, pair_images_with_eeg
from src.data.splits import held_out_concepts_from_training, official_split
from src.data.things_eeg2 import load_things_eeg2
from src.metrics import accuracy_over_time, window_mean
from src.network import build_network
from src.targets import fit_standardizer_on_training, times_to_ms, window_mask_from_times
from src.vae import ConvVAE
from scripts.run_noise_wiring import _val_concepts
from scripts.run_vae_baseline import PhotoDataset, _load_resized
from scripts.run_vae_repair_score import SITE_PADS, _encode, _scale_pulses

TRIM_K = 1
BUDGET_USD = 0.50


def _dish_cfg(base, wiring: int, noise_seed: int):
    cfg = copy.deepcopy(base)
    cfg["seed"] = int(wiring)
    cfg["noise_seed"] = int(noise_seed)
    cfg["dish"]["pulse_mode"] = "amplitude"
    cfg["dish"]["pulse_amplitude"] = 36.0
    cfg["dish"]["stagger_steps"] = 0
    cfg["dish"]["max_rate_hz"] = 80
    cfg["dish"]["recurrent"] = True
    cfg["dish"]["membrane_noise"] = True
    cfg["dish"]["membrane_noise_scale"] = 1.0
    return cfg


def _simulate(cfg, pulses):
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
    )
    firing = float(np.mean(binned))
    return binned.reshape(binned.shape[0], -1).astype(np.float32), firing


def _eeg_score(train_x, test_x, train_avg, test_avg, window_mask, alpha, config):
    flat = train_avg.reshape(train_avg.shape[0], -1)
    standardizer = fit_standardizer_on_training(flat)
    model = Ridge(alpha=float(alpha), fit_intercept=True, random_state=int(config["seed"]))
    model.fit(train_x, standardizer.transform(flat))
    pred = model.predict(test_x) * standardizer.scale_ + standardizer.mean_
    pred = pred.reshape(test_x.shape[0], train_avg.shape[1], train_avg.shape[2])
    return float(window_mean(accuracy_over_time(pred, test_avg), window_mask))


def _choose_eeg_alpha(train_x, val_x, train_avg, val_avg, window_mask, config):
    best_alpha = float(config["ridge"]["alpha"])
    best = -1e9
    for alpha in config["ridge"]["alpha_grid"]:
        score = _eeg_score(train_x, val_x, train_avg, val_avg, window_mask, alpha, config)
        if score > best:
            best = score
            best_alpha = float(alpha)
    return best_alpha


def _load_images(results_dir: Path, train_images, test_images):
    cache = results_dir / "vae_cache"
    train_path = cache / "train_64.npy"
    test_path = cache / "test_64.npy"
    if train_path.exists() and test_path.exists():
        return np.load(train_path), np.load(test_path)
    train = _load_resized([record.path for record in train_images])
    test = _load_resized([record.path for record in test_images])
    return train, test


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "adapter.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.limit is not None:
        raise RuntimeError("This control uses the full photo sets, not --limit")
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = resolve_path(config, "results_dir")

    dataset = load_things_eeg2(config)
    paired = pair_images_with_eeg(dataset)
    train_images, test_images = official_split(dataset)
    val_concepts = _val_concepts(train_images, int(config["adapter"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)

    train_images_64, test_images_64 = _load_images(results_dir, train_images, test_images)
    model = ConvVAE(64).to(device)
    model.load_state_dict(torch.load(results_dir / "vae_repaired.pt", map_location=device))
    model.eval()
    train_vae = _encode(model, train_images_64, device)
    test_vae = _encode(model, test_images_64, device)

    pca = PCA(random_state=0).fit(train_vae[fit_idx])
    train_z = pca.transform(train_vae)
    test_z = pca.transform(test_vae)
    train_z[:, TRIM_K:] = 0.0
    test_z[:, TRIM_K:] = 0.0
    train_trim = pca.inverse_transform(train_z).astype(np.float32)
    test_trim = pca.inverse_transform(test_z).astype(np.float32)
    train_pulses, test_pulses = _scale_pulses(train_trim, test_trim)
    print(
        f"vae trim k={TRIM_K} explained {float(pca.explained_variance_ratio_[:TRIM_K].sum()):.4f} "
        f"pulse range [{train_pulses.min():.3f}, {train_pulses.max():.3f}]",
        flush=True,
    )

    train_avg = averaged_eeg(paired.train.eeg)
    test_avg = averaged_eeg(paired.test.eeg)
    times_ms = times_to_ms(paired.train.eeg.times_s, float(config["eeg"]["time_unit_seconds_if_max_abs_below"]))
    window_mask = window_mask_from_times(times_ms, float(config["eeg"]["window_start_ms"]), float(config["eeg"]["window_end_ms"]))

    train_x = train_pulses.reshape(len(train_pulses), -1)
    test_x = test_pulses.reshape(len(test_pulses), -1)
    eeg_alpha = _choose_eeg_alpha(train_x[fit_idx], train_x[val_idx], train_avg[fit_idx], train_avg[val_idx], window_mask, config)
    no_dish = _eeg_score(train_x, test_x, train_avg, test_avg, window_mask, eeg_alpha, config)
    print(f"no dish trimmed vae eeg {no_dish:.4f}", flush=True)

    dish_rows = []
    rate = float(config["adapter"]["a10_usd_per_sec"])
    for wiring in config["noise_wiring"]["seeds"]:
        for noise_seed in config["adapter"]["audit_noise_seeds"]:
            elapsed = time.time() - started
            if elapsed * rate > BUDGET_USD:
                raise RuntimeError(f"Stopping before budget overrun: spent estimate ${elapsed * rate:.3f}")
            print(f"dish trimmed vae wiring {wiring} noise {noise_seed}", flush=True)
            cfg = _dish_cfg(config, int(wiring), int(noise_seed))
            train_spikes, train_fire = _simulate(cfg, train_pulses)
            test_spikes, test_fire = _simulate(cfg, test_pulses)
            eeg_alpha = _choose_eeg_alpha(
                train_spikes[fit_idx], train_spikes[val_idx], train_avg[fit_idx], train_avg[val_idx], window_mask, cfg
            )
            row = {
                "wiring_seed": int(wiring),
                "noise_seed": int(noise_seed),
                "eeg_r": _eeg_score(train_spikes, test_spikes, train_avg, test_avg, window_mask, eeg_alpha, cfg),
                "firing_rate": 0.5 * (train_fire + test_fire),
            }
            dish_rows.append(row)
            print(f"  eeg {row['eeg_r']:.4f} firing {row['firing_rate']:.3f}", flush=True)

    elapsed = time.time() - started
    dish_eeg = float(np.mean([row["eeg_r"] for row in dish_rows]))
    summary = {
        "experiment": "vae_trim_control",
        "trim_k": TRIM_K,
        "trim_fit": "fit_photo_vae_latents_pca",
        "k_chosen_on": "matched_to_dino_trim_k1",
        "no_dish_eeg_r": no_dish,
        "dish_eeg_r": dish_eeg,
        "eeg_share_kept": dish_eeg / no_dish if no_dish else None,
        "untrimmed_vae_no_dish_eeg_r": 0.17489511941186928,
        "untrimmed_vae_dish_eeg_r": 0.07714563193459026,
        "pulse_pca_explained": float(pca.explained_variance_ratio_[:TRIM_K].sum()),
        "dish_rows": dish_rows,
        "seconds": elapsed,
        "gpu_cost_usd": elapsed * rate,
    }
    (results_dir / "vae_trim_control_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k != "dish_rows"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
