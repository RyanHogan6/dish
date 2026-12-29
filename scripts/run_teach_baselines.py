#!/usr/bin/env python3
"""Frozen amplitude-dish baselines. Teaching stays paused."""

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
from src.data.pairing import pair_images_with_eeg
from src.data.splits import held_out_concepts_from_training, official_split
from src.data.things_eeg2 import load_things_eeg2
from src.metrics import accuracy_over_time, mean_feature_r, window_mean
from src.network import build_network
from src.pulse_codes import deliver_amplitude
from src.spatiotemporal import (
    fit_dino_code_transform,
    fit_site_pulse_transform,
    flatten_binned_spikes,
    flatten_pulses,
)
from src.targets import (
    fit_eeg_transform,
    fit_standardizer_on_training,
    times_to_ms,
    transform_eeg_split,
    window_mask_from_times,
)
from scripts.run_noise_wiring import _val_concepts


def _guard_no_standins(config: dict) -> None:
    if config["dataset"]["name"] != "things-eeg2":
        raise RuntimeError("Teaching baselines must use THINGS-EEG2, not a stand-in dataset")


def _cfg(base, seed, recurrent=True, delay=0, record_mode="both"):
    cfg = copy.deepcopy(base)
    cfg["seed"] = int(seed)
    cfg["dish"]["recurrent"] = bool(recurrent)
    cfg["dish"]["pulse_mode"] = "amplitude"
    cfg["dish"]["pulse_amplitude"] = 36.0
    cfg["dish"]["stagger_steps"] = 0
    cfg["dish"]["max_rate_hz"] = 80
    cfg["dish"]["membrane_noise"] = True
    cfg["dish"]["membrane_noise_scale"] = 1.0
    cfg["dish"]["response_delay_steps"] = int(delay)
    cfg["record_mode"] = record_mode
    return cfg


def _simulate_binned(cfg, pulses):
    dish = build_network(cfg)
    binned = dish.transform_spatiotemporal(
        pulses,
        batch_size=int(cfg["dish"]["batch_size"]),
        stim_pad_indices=np.asarray(cfg["stimulus"]["stim_pad_indices"], dtype=np.int64),
        warmup_steps=int(cfg["dish"]["warmup_steps"]),
        frame_steps=int(cfg["dish"]["frame_steps"]),
        response_steps=int(cfg["dish"]["response_steps"]),
        n_bins=int(cfg["dish"]["n_bins"]),
        record_mode=str(cfg.get("record_mode", "both")),
    )
    return binned, float(binned.mean())


def _simulate(cfg, pulses):
    binned, firing = _simulate_binned(cfg, pulses)
    return flatten_binned_spikes(binned), firing


def _choose_alpha_dino(train_x, val_x, train_y, val_y, fit_idx, val_idx, config):
    best_alpha = float(config["ridge"]["alpha"])
    best = -1e9
    for alpha in config["ridge"]["alpha_grid"]:
        model = Ridge(alpha=float(alpha), fit_intercept=True, random_state=int(config["seed"]))
        model.fit(train_x[fit_idx], train_y[fit_idx])
        score = mean_feature_r(model.predict(val_x[val_idx]), val_y[val_idx])
        if score > best:
            best = score
            best_alpha = float(alpha)
    return best_alpha


def _eeg_window(train_x, test_x, train_avg, test_avg, window_mask, alpha, config):
    n_images, n_channels, n_times = train_avg.shape
    flat = train_avg.reshape(n_images, n_channels * n_times)
    standardizer = fit_standardizer_on_training(flat)
    model = Ridge(alpha=float(alpha), fit_intercept=True, random_state=int(config["seed"]))
    model.fit(train_x, standardizer.transform(flat))
    pred_std = model.predict(test_x)
    pred = pred_std * standardizer.scale_ + standardizer.mean_
    pred = pred.reshape(test_x.shape[0], n_channels, n_times)
    scores = accuracy_over_time(pred, test_avg)
    return float(window_mean(scores, window_mask))


def _choose_alpha_eeg(train_x, val_x, train_avg, val_avg, window_mask, fit_idx, val_idx, config):
    best_alpha = float(config["ridge"]["alpha"])
    best = -1e9
    for alpha in config["ridge"]["alpha_grid"]:
        score = _eeg_window(
            train_x[fit_idx],
            val_x[val_idx],
            train_avg[fit_idx],
            val_avg[val_idx],
            window_mask,
            alpha,
            config,
        )
        if score > best:
            best = score
            best_alpha = float(alpha)
    return best_alpha


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "teach_baselines.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    _guard_no_standins(config)

    dataset = load_things_eeg2(config)
    paired = pair_images_with_eeg(dataset)
    train_images, _ = official_split(dataset)
    cache_dir = resolve_path(config, "cache_dir")
    train_maps = np.load(cache_dir / f"train_{config['encoder']['cache_filename']}")
    test_maps = np.load(cache_dir / f"test_{config['encoder']['cache_filename']}")
    if args.limit is not None:
        train_maps = train_maps[: args.limit]
        train_images = train_images[: args.limit]

    pulse_transform = fit_site_pulse_transform(train_maps, config)
    dino_transform = fit_dino_code_transform(train_maps, config)
    train_rates = pulse_transform.transform(train_maps)
    test_rates = pulse_transform.transform(test_maps)
    train_dino = dino_transform.transform(train_maps)
    test_dino = dino_transform.transform(test_maps)
    train_amp = flatten_pulses(deliver_amplitude(train_rates))
    test_amp = flatten_pulses(deliver_amplitude(test_rates))

    train_avg, _, eeg_transform = fit_eeg_transform(paired.train.eeg, config)
    test_avg, _ = transform_eeg_split(paired.test.eeg, eeg_transform)
    if args.limit is not None:
        train_avg = train_avg[: args.limit]
    times_ms = times_to_ms(
        paired.train.eeg.times_s,
        float(config["eeg"]["time_unit_seconds_if_max_abs_below"]),
    )
    window_mask = window_mask_from_times(
        times_ms,
        float(config["eeg"]["window_start_ms"]),
        float(config["eeg"]["window_end_ms"]),
    )
    val_concepts = _val_concepts(train_images, int(config["noise_wiring"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)

    pulse_eeg_alpha = _choose_alpha_eeg(
        train_amp, train_amp, train_avg, train_avg, window_mask, fit_idx, val_idx, config
    )
    pulse_eeg = _eeg_window(
        train_amp, test_amp, train_avg, test_avg, window_mask, pulse_eeg_alpha, config
    )
    pulse_dino_alpha = _choose_alpha_dino(
        train_amp, train_amp, train_dino, train_dino, fit_idx, val_idx, config
    )
    pulse_model = Ridge(alpha=pulse_dino_alpha, fit_intercept=True, random_state=0)
    pulse_model.fit(train_amp, train_dino)
    pulse_dino = mean_feature_r(pulse_model.predict(test_amp), test_dino)
    print(f"pulses no dish eeg {pulse_eeg:.4f} dino {pulse_dino:.4f}", flush=True)

    connected = []
    for seed in config["teach_baselines"]["seeds"]:
        print(f"connections on seed {seed}", flush=True)
        cfg = _cfg(config, int(seed), recurrent=True, delay=0, record_mode="both")
        train_spikes, firing = _simulate(cfg, train_rates)
        test_spikes, _ = _simulate(cfg, test_rates)
        eeg_alpha = _choose_alpha_eeg(
            train_spikes, train_spikes, train_avg, train_avg, window_mask, fit_idx, val_idx, cfg
        )
        dino_alpha = _choose_alpha_dino(
            train_spikes, train_spikes, train_dino, train_dino, fit_idx, val_idx, cfg
        )
        dino_model = Ridge(alpha=dino_alpha, fit_intercept=True, random_state=0)
        dino_model.fit(train_spikes, train_dino)
        connected.append(
            {
                "seed": int(seed),
                "eeg_r": _eeg_window(
                    train_spikes, test_spikes, train_avg, test_avg, window_mask, eeg_alpha, cfg
                ),
                "dino_r": mean_feature_r(dino_model.predict(test_spikes), test_dino),
                "firing_rate": firing,
                "eeg_alpha": eeg_alpha,
                "dino_alpha": dino_alpha,
            }
        )

    disconnected = []
    for seed in config["teach_baselines"]["seeds"]:
        print(f"connections off seed {seed}", flush=True)
        cfg = _cfg(config, int(seed), recurrent=False, delay=0, record_mode="both")
        train_spikes, firing = _simulate(cfg, train_rates)
        test_spikes, _ = _simulate(cfg, test_rates)
        eeg_alpha = _choose_alpha_eeg(
            train_spikes, train_spikes, train_avg, train_avg, window_mask, fit_idx, val_idx, cfg
        )
        dino_alpha = _choose_alpha_dino(
            train_spikes, train_spikes, train_dino, train_dino, fit_idx, val_idx, cfg
        )
        dino_model = Ridge(alpha=dino_alpha, fit_intercept=True, random_state=0)
        dino_model.fit(train_spikes, train_dino)
        disconnected.append(
            {
                "seed": int(seed),
                "eeg_r": _eeg_window(
                    train_spikes, test_spikes, train_avg, test_avg, window_mask, eeg_alpha, cfg
                ),
                "dino_r": mean_feature_r(dino_model.predict(test_spikes), test_dino),
                "firing_rate": firing,
                "eeg_alpha": eeg_alpha,
                "dino_alpha": dino_alpha,
            }
        )

    delays = []
    delay_window = int(config["teach_baselines"]["delay_window_ms"])
    delay_bins = int(config["teach_baselines"]["delay_bins"])
    bin_ms = delay_window // delay_bins
    max_delay = max(int(value) for value in config["teach_baselines"]["delays_ms"])
    long_steps = max_delay + delay_window
    long_bins = long_steps // bin_ms
    delayed_by_seed = []
    for seed in config["teach_baselines"]["seeds"]:
        print(f"long post-stim record seed {seed}", flush=True)
        cfg = _cfg(config, int(seed), recurrent=True, delay=0, record_mode="response")
        cfg["dish"]["response_steps"] = long_steps
        cfg["dish"]["n_bins"] = long_bins
        train_long, firing = _simulate_binned(cfg, train_rates)
        test_long, _ = _simulate_binned(cfg, test_rates)
        delayed_by_seed.append((int(seed), train_long, test_long, firing))

    for delay in config["teach_baselines"]["delays_ms"]:
        start_bin = int(delay) // bin_ms
        end_bin = start_bin + delay_bins
        seed_rows = []
        for seed, train_long, test_long, firing in delayed_by_seed:
            print(f"delay {delay} ms seed {seed}", flush=True)
            train_spikes = flatten_binned_spikes(train_long[:, start_bin:end_bin, :])
            test_spikes = flatten_binned_spikes(test_long[:, start_bin:end_bin, :])
            eeg_alpha = _choose_alpha_eeg(
                train_spikes, train_spikes, train_avg, train_avg, window_mask, fit_idx, val_idx, config
            )
            dino_alpha = _choose_alpha_dino(
                train_spikes, train_spikes, train_dino, train_dino, fit_idx, val_idx, config
            )
            dino_model = Ridge(alpha=dino_alpha, fit_intercept=True, random_state=0)
            dino_model.fit(train_spikes, train_dino)
            seed_rows.append(
                {
                    "seed": int(seed),
                    "eeg_r": _eeg_window(
                        train_spikes,
                        test_spikes,
                        train_avg,
                        test_avg,
                        window_mask,
                        eeg_alpha,
                        config,
                    ),
                    "dino_r": mean_feature_r(dino_model.predict(test_spikes), test_dino),
                    "firing_rate": firing,
                    "eeg_alpha": eeg_alpha,
                    "dino_alpha": dino_alpha,
                }
            )
        delays.append(
            {
                "delay_ms": int(delay),
                "window_ms": delay_window,
                "record_mode": "response",
                "seeds": seed_rows,
                "mean_eeg_r": float(np.mean([row["eeg_r"] for row in seed_rows])),
                "mean_dino_r": float(np.mean([row["dino_r"] for row in seed_rows])),
            }
        )

    summary = {
        "teaching_paused": True,
        "frozen": {
            "pulse_mode": "amplitude",
            "pulse_amplitude": 36.0,
            "timing": "together",
            "max_rate_hz": 80,
            "record_mode": "both",
            "membrane_noise_scale": 1.0,
        },
        "pulses_no_dish_eeg_r": pulse_eeg,
        "pulses_no_dish_dino_r": pulse_dino,
        "connections_on": connected,
        "connections_off": disconnected,
        "delays": delays,
        "connections_on_mean_eeg_r": float(np.mean([row["eeg_r"] for row in connected])),
        "connections_on_mean_dino_r": float(np.mean([row["dino_r"] for row in connected])),
        "connections_off_mean_eeg_r": float(np.mean([row["eeg_r"] for row in disconnected])),
        "connections_off_mean_dino_r": float(np.mean([row["dino_r"] for row in disconnected])),
    }
    results_dir = resolve_path(config, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "teach_baselines_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
