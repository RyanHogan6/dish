#!/usr/bin/env python3
"""Untaught distillation baseline. Pixel pulses in, DINOv3 code out. Teaching stays paused."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data.splits import held_out_concepts_from_training, official_split
from src.data.things_eeg2 import load_things_eeg2
from src.metrics import mean_feature_r
from src.network import build_network
from src.pixel_pulses import cache_thumbnails, fit_pixel_pulse_transform
from src.pulse_codes import deliver_amplitude
from src.spatiotemporal import (
    fit_dino_code_transform,
    flatten_binned_spikes,
    flatten_pulses,
)
from scripts.run_noise_wiring import _val_concepts


def _guard_no_standins(config: dict) -> None:
    if config["dataset"]["name"] != "things-eeg2":
        raise RuntimeError("Distillation must use THINGS-EEG2, not a stand-in dataset")
    if config["encoder"]["name"] != "dinov3":
        raise RuntimeError("Distillation target must stay DINOv3")


def _cfg(base, seed):
    cfg = copy.deepcopy(base)
    cfg["seed"] = int(seed)
    cfg["dish"]["recurrent"] = True
    cfg["dish"]["pulse_mode"] = "amplitude"
    cfg["dish"]["pulse_amplitude"] = 36.0
    cfg["dish"]["stagger_steps"] = 0
    cfg["dish"]["max_rate_hz"] = 80
    cfg["dish"]["membrane_noise"] = True
    cfg["dish"]["membrane_noise_scale"] = 1.0
    cfg["dish"]["response_delay_steps"] = 0
    cfg["record_mode"] = "both"
    return cfg


def _simulate(cfg, pulses):
    dish = build_network(cfg)
    binned = dish.transform_spatiotemporal(
        pulses,
        batch_size=int(cfg["dish"]["batch_size"]),
        stim_pad_indices=np.asarray(cfg["stimulus"]["stim_pad_indices"], dtype=np.int64),
        warmup_steps=int(cfg["dish"]["warmup_steps"]),
        frame_steps=int(cfg["dish"]["frame_steps"]),
        response_steps=int(cfg["dish"]["response_steps"]),
        n_bins=int(cfg["dish"]["n_bins"]),
        record_mode="both",
    )
    return flatten_binned_spikes(binned), float(binned.mean())


def _choose_alpha(train_x, val_x, train_y, val_y, fit_idx, val_idx, config):
    best_alpha = float(config["ridge"]["alpha"])
    best = -1e9
    for alpha in config["ridge"]["alpha_grid"]:
        model = Ridge(alpha=float(alpha), fit_intercept=True, random_state=int(config["seed"]))
        model.fit(train_x[fit_idx], train_y[fit_idx])
        score = mean_feature_r(model.predict(val_x[val_idx]), val_y[val_idx])
        if score > best:
            best = score
            best_alpha = float(alpha)
    return best_alpha, best


def _score_test(train_x, test_x, train_y, test_y, alpha):
    model = Ridge(alpha=float(alpha), fit_intercept=True, random_state=0)
    model.fit(train_x, train_y)
    return float(mean_feature_r(model.predict(test_x), test_y))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "distill.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    _guard_no_standins(config)

    dataset = load_things_eeg2(config)
    train_images, test_images = official_split(dataset)
    cache_dir = resolve_path(config, "cache_dir")
    train_maps = np.load(cache_dir / f"train_{config['encoder']['cache_filename']}")
    test_maps = np.load(cache_dir / f"test_{config['encoder']['cache_filename']}")
    if args.limit is not None:
        train_images = train_images[: args.limit]
        train_maps = train_maps[: args.limit]

    train_thumbs = cache_thumbnails(
        cache_dir / config["distill"]["thumb_cache_train"],
        [record.path for record in train_images],
    )
    test_thumbs = cache_thumbnails(
        cache_dir / config["distill"]["thumb_cache_test"],
        [record.path for record in test_images],
    )
    pixel_transform = fit_pixel_pulse_transform(train_thumbs, config)
    dino_transform = fit_dino_code_transform(train_maps, config)
    train_rates = pixel_transform.transform(train_thumbs)
    test_rates = pixel_transform.transform(test_thumbs)
    train_dino = dino_transform.transform(train_maps)
    test_dino = dino_transform.transform(test_maps)
    train_amp = flatten_pulses(deliver_amplitude(train_rates))
    test_amp = flatten_pulses(deliver_amplitude(test_rates))

    val_concepts = _val_concepts(train_images, int(config["distill"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)

    pulse_alpha, pulse_val = _choose_alpha(
        train_amp, train_amp, train_dino, train_dino, fit_idx, val_idx, config
    )
    pulse_test = _score_test(train_amp, test_amp, train_dino, test_dino, pulse_alpha)
    print(
        f"pixel pulses no dish val {pulse_val:.4f} test {pulse_test:.4f} alpha {pulse_alpha}",
        flush=True,
    )

    seeds = []
    for seed in config["distill"]["seeds"]:
        print(f"untaught dish seed {seed}", flush=True)
        cfg = _cfg(config, int(seed))
        train_spikes, firing = _simulate(cfg, train_rates)
        test_spikes, _ = _simulate(cfg, test_rates)
        alpha, val_score = _choose_alpha(
            train_spikes, train_spikes, train_dino, train_dino, fit_idx, val_idx, cfg
        )
        test_score = _score_test(train_spikes, test_spikes, train_dino, test_dino, alpha)
        seeds.append(
            {
                "seed": int(seed),
                "val_dino_r": val_score,
                "test_dino_r": test_score,
                "alpha": alpha,
                "firing_rate": firing,
            }
        )
        print(
            f"  seed {seed} val {val_score:.4f} test {test_score:.4f} fire {firing:.3f}",
            flush=True,
        )

    summary = {
        "teaching_paused": True,
        "goal": "distillation",
        "input": "untrained grayscale 8x8, 8 sites x 8 frames, amplitude code",
        "target": "DINOv3 mid-layer pooled code, train-only PCA to 64",
        "frozen_dish": {
            "pulse_mode": "amplitude",
            "pulse_amplitude": 36.0,
            "timing": "together",
            "max_rate_hz": 80,
            "record_mode": "both",
            "recurrent": True,
            "membrane_noise_scale": 1.0,
        },
        "pixel_pulses_no_dish_val_dino_r": pulse_val,
        "pixel_pulses_no_dish_test_dino_r": pulse_test,
        "pixel_pulses_no_dish_alpha": pulse_alpha,
        "untaught_dish": seeds,
        "untaught_mean_test_dino_r": float(np.mean([row["test_dino_r"] for row in seeds])),
        "dino_input_reference_test_dino_r": 0.2725,
        "dino_pulses_reference_test_dino_r": 0.3457,
    }
    results_dir = resolve_path(config, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "distill_baseline_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
