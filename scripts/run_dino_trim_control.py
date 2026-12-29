#!/usr/bin/env python3
"""Trim DINOv3 pulses to the VAE's no-dish EEG level, then score the dish."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data.pairing import averaged_eeg, pair_images_with_eeg
from src.data.splits import held_out_concepts_from_training, official_split
from src.data.things_eeg2 import load_things_eeg2
from src.metrics import accuracy_over_time, window_mean
from src.network import build_network
from src.spatiotemporal import fit_site_pulse_transform
from src.targets import fit_standardizer_on_training, times_to_ms, window_mask_from_times
from scripts.run_noise_wiring import _val_concepts

SITE_PADS = [9, 12, 14, 17, 41, 44, 46, 49]
TRIM_K = 1
VAE_NO_DISH_EEG = 0.17489511941186928
BUDGET_USD = 0.50


def _concept_key(concept: str) -> str:
    return concept.split("_", 1)[-1]


def _load_categories(path: Path) -> dict[str, str]:
    mapping = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            label = (row.get("Top-down Category (manual selection)") or "").split(",")[0].strip()
            mapping[row["uniqueID"]] = label or "other"
    return mapping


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


def _choose_alpha(train_x, val_x, train_y, val_y, config):
    best_alpha = float(config["ridge"]["alpha"])
    best = -1e9
    for alpha in config["ridge"]["alpha_grid"]:
        model = Ridge(alpha=float(alpha), fit_intercept=True, random_state=int(config["seed"]))
        model.fit(train_x, train_y)
        pred = np.argmax(model.predict(val_x), axis=1)
        score = float(balanced_accuracy_score(np.argmax(val_y, axis=1), pred))
        if score > best:
            best = score
            best_alpha = float(alpha)
    return best_alpha


def _balanced_accuracy(train_x, test_x, train_y, test_y, alpha, config):
    model = Ridge(alpha=float(alpha), fit_intercept=True, random_state=int(config["seed"]))
    model.fit(train_x, train_y)
    pred = np.argmax(model.predict(test_x), axis=1)
    return float(balanced_accuracy_score(np.argmax(test_y, axis=1), pred))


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


def _trim_pulses(train_pulses, test_pulses, fit_idx, k: int):
    train_flat = train_pulses.reshape(len(train_pulses), -1)
    test_flat = test_pulses.reshape(len(test_pulses), -1)
    pca = PCA(random_state=0).fit(train_flat[fit_idx])
    train_z = pca.transform(train_flat)
    test_z = pca.transform(test_flat)
    train_z[:, k:] = 0.0
    test_z[:, k:] = 0.0
    train_rec = pca.inverse_transform(train_z).reshape(train_pulses.shape).astype(np.float32)
    test_rec = pca.inverse_transform(test_z).reshape(test_pulses.shape).astype(np.float32)
    return train_rec, test_rec, pca


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "adapter.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.limit is not None:
        raise RuntimeError("This control uses the full photo sets, not --limit")
    started = time.time()
    results_dir = resolve_path(config, "results_dir")
    raw_dir = resolve_path(config, "raw_dir")

    dataset = load_things_eeg2(config)
    paired = pair_images_with_eeg(dataset)
    train_images, test_images = official_split(dataset)
    val_concepts = _val_concepts(train_images, int(config["adapter"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)

    train_maps = np.load(resolve_path(config, "cache_dir") / f"train_{config['encoder']['cache_filename']}")
    test_maps = np.load(resolve_path(config, "cache_dir") / f"test_{config['encoder']['cache_filename']}")
    pulse_transform = fit_site_pulse_transform(train_maps, config)
    train_pulses = pulse_transform.transform(train_maps)
    test_pulses = pulse_transform.transform(test_maps)
    train_trim, test_trim, pca = _trim_pulses(train_pulses, test_pulses, fit_idx, TRIM_K)
    print(
        f"trimmed k={TRIM_K} pulse range train [{train_trim.min():.3f}, {train_trim.max():.3f}] "
        f"test [{test_trim.min():.3f}, {test_trim.max():.3f}]",
        flush=True,
    )

    categories = _load_categories(raw_dir / "things_concepts.tsv")
    train_labels = [categories.get(_concept_key(record.concept), "other") for record in train_images]
    test_labels = [categories.get(_concept_key(record.concept), "other") for record in test_images]
    counts = {}
    for label in train_labels:
        counts[label] = counts.get(label, 0) + 1
    top10 = [name for name, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0])) if name != "other"][:10]
    label_index = {name: i for i, name in enumerate(top10)}

    def one_hot(labels):
        keep = np.asarray([label in label_index for label in labels])
        y = np.zeros((len(labels), len(top10)), dtype=np.float32)
        for i, label in enumerate(labels):
            if label in label_index:
                y[i, label_index[label]] = 1.0
        return y, keep

    train_y, train_keep = one_hot(train_labels)
    test_y, test_keep = one_hot(test_labels)
    fit_keep = fit_idx[train_keep[fit_idx]]
    val_keep = val_idx[train_keep[val_idx]]

    train_avg = averaged_eeg(paired.train.eeg)
    test_avg = averaged_eeg(paired.test.eeg)
    times_ms = times_to_ms(paired.train.eeg.times_s, float(config["eeg"]["time_unit_seconds_if_max_abs_below"]))
    window_mask = window_mask_from_times(times_ms, float(config["eeg"]["window_start_ms"]), float(config["eeg"]["window_end_ms"]))

    train_x = train_trim.reshape(len(train_trim), -1)
    test_x = test_trim.reshape(len(test_trim), -1)
    eeg_alpha = _choose_eeg_alpha(train_x[fit_idx], train_x[val_idx], train_avg[fit_idx], train_avg[val_idx], window_mask, config)
    cat_alpha = _choose_alpha(train_x[fit_keep], train_x[val_keep], train_y[fit_keep], train_y[val_keep], config)
    no_dish = {
        "eeg_r": _eeg_score(train_x, test_x, train_avg, test_avg, window_mask, eeg_alpha, config),
        "balanced_accuracy": _balanced_accuracy(
            train_x[train_keep], test_x[test_keep], train_y[train_keep], test_y[test_keep], cat_alpha, config
        ),
        "eeg_alpha": eeg_alpha,
        "category_alpha": cat_alpha,
    }
    print(
        f"no dish trimmed eeg {no_dish['eeg_r']:.4f} balanced {no_dish['balanced_accuracy']:.4f} "
        f"target vae {VAE_NO_DISH_EEG:.4f}",
        flush=True,
    )

    dish_rows = []
    rate = float(config["adapter"]["a10_usd_per_sec"])
    for wiring in config["noise_wiring"]["seeds"]:
        for noise_seed in config["adapter"]["audit_noise_seeds"]:
            elapsed = time.time() - started
            if elapsed * rate > BUDGET_USD:
                raise RuntimeError(f"Stopping before budget overrun: spent estimate ${elapsed * rate:.3f}")
            print(f"dish trimmed wiring {wiring} noise {noise_seed}", flush=True)
            cfg = _dish_cfg(config, int(wiring), int(noise_seed))
            train_spikes, train_fire = _simulate(cfg, train_trim)
            test_spikes, test_fire = _simulate(cfg, test_trim)
            eeg_alpha = _choose_eeg_alpha(
                train_spikes[fit_idx], train_spikes[val_idx], train_avg[fit_idx], train_avg[val_idx], window_mask, cfg
            )
            cat_alpha = _choose_alpha(
                train_spikes[fit_keep], train_spikes[val_keep], train_y[fit_keep], train_y[val_keep], cfg
            )
            row = {
                "wiring_seed": int(wiring),
                "noise_seed": int(noise_seed),
                "eeg_r": _eeg_score(train_spikes, test_spikes, train_avg, test_avg, window_mask, eeg_alpha, cfg),
                "balanced_accuracy": _balanced_accuracy(
                    train_spikes[train_keep], test_spikes[test_keep], train_y[train_keep], test_y[test_keep], cat_alpha, cfg
                ),
                "firing_rate": 0.5 * (train_fire + test_fire),
            }
            dish_rows.append(row)
            print(
                f"  eeg {row['eeg_r']:.4f} balanced {row['balanced_accuracy']:.4f} firing {row['firing_rate']:.3f}",
                flush=True,
            )

    elapsed = time.time() - started
    dish_eeg = float(np.mean([row["eeg_r"] for row in dish_rows]))
    dish_bal = float(np.mean([row["balanced_accuracy"] for row in dish_rows]))
    summary = {
        "experiment": "dino_trim_control",
        "trim_k": TRIM_K,
        "trim_fit": "training_pulses_pca",
        "vae_no_dish_eeg_r": VAE_NO_DISH_EEG,
        "no_dish_eeg_r": no_dish["eeg_r"],
        "no_dish_balanced_accuracy": no_dish["balanced_accuracy"],
        "dish_eeg_r": dish_eeg,
        "dish_balanced_accuracy": dish_bal,
        "eeg_share_kept": dish_eeg / no_dish["eeg_r"] if no_dish["eeg_r"] else None,
        "balanced_share_kept": (
            (dish_bal - 0.10) / (no_dish["balanced_accuracy"] - 0.10)
            if no_dish["balanced_accuracy"] > 0.10
            else None
        ),
        "pulse_pca_explained": float(pca.explained_variance_ratio_[:TRIM_K].sum()),
        "categories": top10,
        "n_test_category_photos": int(test_keep.sum()),
        "dish_rows": dish_rows,
        "seconds": elapsed,
        "gpu_cost_usd": elapsed * rate,
    }
    (results_dir / "dino_trim_control_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k != "dish_rows"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
