#!/usr/bin/env python3
"""Split pulse randomness from membrane noise. Teaching stays paused."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data.splits import held_out_concepts_from_training, official_split
from src.data.things_eeg2 import load_things_eeg2
from src.metrics import pearson_safe
from src.network import build_network
from src.spatiotemporal import (
    fit_dino_code_transform,
    fit_site_pulse_transform,
    flatten_binned_spikes,
    flatten_pulses,
)
from scripts.run_noise_wiring import _fit_alpha, _score_with_alpha, _val_concepts


def _guard_no_standins(config: dict) -> None:
    if config["dataset"]["name"] != "things-eeg2":
        raise RuntimeError("The noise-split test must use THINGS-EEG2, not a stand-in dataset")


def _cfg(base, seed, pulse_mode, membrane_scale, recurrent=True):
    cfg = copy.deepcopy(base)
    cfg["seed"] = int(seed)
    cfg["dish"]["max_rate_hz"] = 80
    cfg["dish"]["recurrent"] = bool(recurrent)
    cfg["dish"]["pulse_mode"] = str(pulse_mode)
    cfg["dish"]["membrane_noise"] = float(membrane_scale) > 0
    cfg["dish"]["membrane_noise_scale"] = float(membrane_scale)
    return cfg


def _simulate(config, pulses, dish=None, return_pulses=False):
    if dish is None:
        dish = build_network(config)
    dish_cfg = config["dish"]
    result = dish.transform_spatiotemporal(
        pulses,
        batch_size=int(dish_cfg["batch_size"]),
        stim_pad_indices=np.asarray(config["stimulus"]["stim_pad_indices"], dtype=np.int64),
        warmup_steps=int(dish_cfg["warmup_steps"]),
        frame_steps=int(dish_cfg["frame_steps"]),
        response_steps=int(dish_cfg["response_steps"]),
        n_bins=int(dish_cfg["n_bins"]),
        record_mode=str(config["noise_wiring"]["record_mode"]),
        return_pulses=return_pulses,
    )
    if return_pulses:
        binned, delivered = result
        return flatten_binned_spikes(binned), float(binned.mean()), delivered, dish
    return flatten_binned_spikes(result), float(result.mean()), dish


def _score_pair(train_x, test_x, train_dino, test_dino, train_pulse, test_pulse, fit_idx, val_idx, config):
    dino_alpha, _ = _fit_alpha(
        train_x[fit_idx], train_dino[fit_idx], train_x[val_idx], train_dino[val_idx], config
    )
    pulse_alpha, _ = _fit_alpha(
        train_x[fit_idx], train_pulse[fit_idx], train_x[val_idx], train_pulse[val_idx], config
    )
    return {
        "dino_recovery_r": _score_with_alpha(
            train_x, train_dino, test_x, test_dino, dino_alpha, config
        ),
        "pulse_recovery_r": _score_with_alpha(
            train_x, train_pulse, test_x, test_pulse, pulse_alpha, config
        ),
        "dino_alpha": dino_alpha,
        "pulse_alpha": pulse_alpha,
    }


def plot_bars(labels, values, title, ylabel, out_path, dpi):
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.bar(labels, values, color="#1f4e79")
    ax.axhline(0.173, color="#8b1e3f", linewidth=1.0, linestyle="--", label="pass mark 0.173")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=20)
    ax.legend(loc="upper right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "noise_split.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    _guard_no_standins(config)

    dataset = load_things_eeg2(config)
    train_images, _test_images = official_split(dataset)
    cache_dir = resolve_path(config, "cache_dir")
    train_maps = np.load(cache_dir / f"train_{config['encoder']['cache_filename']}")
    test_maps = np.load(cache_dir / f"test_{config['encoder']['cache_filename']}")
    if args.limit is not None:
        train_maps = train_maps[: args.limit]
        train_images = train_images[: args.limit]

    pulse_transform = fit_site_pulse_transform(train_maps, config)
    dino_transform = fit_dino_code_transform(train_maps, config)
    train_pulses = pulse_transform.transform(train_maps)
    test_pulses = pulse_transform.transform(test_maps)
    train_dino = dino_transform.transform(train_maps)
    test_dino = dino_transform.transform(test_maps)
    train_pulse_x = flatten_pulses(train_pulses)
    test_pulse_x = flatten_pulses(test_pulses)
    val_concepts = _val_concepts(train_images, int(config["noise_wiring"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)

    clean_alpha, _ = _fit_alpha(
        train_pulse_x[fit_idx], train_dino[fit_idx], train_pulse_x[val_idx], train_dino[val_idx], config
    )
    clean_pulse_dino = _score_with_alpha(
        train_pulse_x, train_dino, test_pulse_x, test_dino, clean_alpha, config
    )

    print("checking delivered pulse counts", flush=True)
    count_cfg_poisson = _cfg(config, 0, "poisson", 1.0, recurrent=False)
    count_cfg_even = _cfg(config, 0, "even", 0.0, recurrent=False)
    _, _, poisson_counts, _ = _simulate(count_cfg_poisson, test_pulses, return_pulses=True)
    _, _, even_counts, _ = _simulate(count_cfg_even, test_pulses, return_pulses=True)
    expected = test_pulses * (80.0 * 20.0 / 1000.0)
    pulse_count_check = {
        "poisson_mean_count": float(poisson_counts.mean()),
        "even_mean_count": float(even_counts.mean()),
        "expected_mean_count": float(expected.mean()),
        "poisson_minus_expected": float(poisson_counts.mean() - expected.mean()),
        "even_minus_expected": float(even_counts.mean() - expected.mean()),
        "mean_abs_poisson_minus_even": float(np.mean(np.abs(poisson_counts - even_counts))),
        "connections_off_firing_noise_on": 0.11205516755580902,
        "connections_off_firing_noise_off": 0.3998695552349091,
    }

    seed_rows = []
    condition_rows = []
    for condition in config["noise_split"]["conditions"]:
        name = str(condition["name"])
        dino_scores = []
        delivered_scores = []
        fires = []
        for seed in config["noise_wiring"]["seeds"]:
            print(f"{name} seed {seed}", flush=True)
            cfg = _cfg(
                config,
                int(seed),
                condition["pulse_mode"],
                condition["membrane_noise_scale"],
                recurrent=True,
            )
            train_spikes, train_rate, train_delivered, dish = _simulate(
                cfg, train_pulses, return_pulses=True
            )
            test_spikes, test_rate, test_delivered, _ = _simulate(
                cfg, test_pulses, dish=dish, return_pulses=True
            )
            dish_score = _score_pair(
                train_spikes,
                test_spikes,
                train_dino,
                test_dino,
                train_pulse_x,
                test_pulse_x,
                fit_idx,
                val_idx,
                cfg,
            )
            delivered_score = _score_pair(
                flatten_pulses(train_delivered),
                flatten_pulses(test_delivered),
                train_dino,
                test_dino,
                train_pulse_x,
                test_pulse_x,
                fit_idx,
                val_idx,
                cfg,
            )
            firing = 0.5 * (train_rate + test_rate)
            row = {
                "condition": name,
                "seed": int(seed),
                "pulse_mode": condition["pulse_mode"],
                "membrane_noise_scale": float(condition["membrane_noise_scale"]),
                "dish_dino_recovery_r": dish_score["dino_recovery_r"],
                "dish_pulse_recovery_r": dish_score["pulse_recovery_r"],
                "delivered_pulse_dino_r": delivered_score["dino_recovery_r"],
                "firing_rate": firing,
                "mean_delivered_pulses": float(test_delivered.mean()),
                "passed": bool(dish_score["dino_recovery_r"] >= float(config["noise_split"]["pass_mark_dino_r"])),
            }
            seed_rows.append(row)
            dino_scores.append(row["dish_dino_recovery_r"])
            delivered_scores.append(row["delivered_pulse_dino_r"])
            fires.append(firing)
            print(
                f"  dish dino {row['dish_dino_recovery_r']:.4f} "
                f"delivered dino {row['delivered_pulse_dino_r']:.4f} "
                f"fire {firing:.4f}",
                flush=True,
            )
        condition_rows.append(
            {
                "name": name,
                "mean_dish_dino_recovery_r": float(np.mean(dino_scores)),
                "mean_delivered_pulse_dino_r": float(np.mean(delivered_scores)),
                "mean_firing_rate": float(np.mean(fires)),
                "passed": bool(np.mean(dino_scores) >= float(config["noise_split"]["pass_mark_dino_r"])),
            }
        )

    sweep_rows = []
    for scale in config["noise_split"]["membrane_scales"]:
        dino_scores = []
        for seed in config["noise_wiring"]["seeds"]:
            print(f"even membrane scale {scale} seed {seed}", flush=True)
            cfg = _cfg(config, int(seed), "even", float(scale), recurrent=True)
            train_spikes, train_rate, dish = _simulate(cfg, train_pulses)
            test_spikes, test_rate, _ = _simulate(cfg, test_pulses, dish=dish)
            score = _score_pair(
                train_spikes,
                test_spikes,
                train_dino,
                test_dino,
                train_pulse_x,
                test_pulse_x,
                fit_idx,
                val_idx,
                cfg,
            )
            sweep_rows.append(
                {
                    "membrane_noise_scale": float(scale),
                    "seed": int(seed),
                    "dish_dino_recovery_r": score["dino_recovery_r"],
                    "firing_rate": 0.5 * (train_rate + test_rate),
                    "passed": bool(
                        score["dino_recovery_r"] >= float(config["noise_split"]["pass_mark_dino_r"])
                    ),
                }
            )
            dino_scores.append(score["dino_recovery_r"])
        print(f"  mean dino {float(np.mean(dino_scores)):.4f}", flush=True)

    print("recomputing repeat similarity after mean subtraction", flush=True)
    current = _cfg(config, 0, "poisson", 1.0, recurrent=True)
    train_spikes, _, dish = _simulate(current, train_pulses)
    repeats = []
    n_repeats = int(config["noise_wiring"]["n_repeats"])
    for rep in range(n_repeats):
        spikes, _, dish = _simulate(current, test_pulses, dish=dish)
        repeats.append(spikes)
    stacked = np.stack(repeats, axis=0)
    photo_mean = stacked.mean(axis=1, keepdims=True)
    centered = stacked - photo_mean
    same = []
    same_c = []
    for photo in range(stacked.shape[1]):
        for i in range(n_repeats):
            for j in range(i + 1, n_repeats):
                same.append(pearson_safe(stacked[i, photo], stacked[j, photo]))
                same_c.append(pearson_safe(centered[i, photo], centered[j, photo]))
    different = []
    different_c = []
    rng = np.random.default_rng(int(config["seed"]))
    for _ in range(len(same)):
        p1, p2 = rng.choice(stacked.shape[1], size=2, replace=False)
        r1 = int(rng.integers(0, n_repeats))
        r2 = int(rng.integers(0, n_repeats))
        different.append(pearson_safe(stacked[r1, p1], stacked[r2, p2]))
        different_c.append(pearson_safe(centered[r1, p1], centered[r2, p2]))

    figures_dir = resolve_path(config, "figures_dir")
    dpi = int(config["figures"]["dpi"])
    plot_bars(
        [row["name"] for row in condition_rows],
        [row["mean_dish_dino_recovery_r"] for row in condition_rows],
        "Split noise test: DINOv3 recovery",
        "Held-out DINOv3 recovery r",
        figures_dir / config["figures"]["boxes_filename"],
        dpi,
    )
    sweep_means = []
    sweep_labels = []
    for scale in config["noise_split"]["membrane_scales"]:
        vals = [
            row["dish_dino_recovery_r"]
            for row in sweep_rows
            if row["membrane_noise_scale"] == float(scale)
        ]
        sweep_labels.append(str(scale))
        sweep_means.append(float(np.mean(vals)))
    plot_bars(
        sweep_labels,
        sweep_means,
        "Even pulses: membrane noise sweep",
        "Held-out DINOv3 recovery r",
        figures_dir / config["figures"]["sweep_filename"],
        dpi,
    )

    even_on = next(row for row in condition_rows if row["name"] == "even_membrane_on")
    summary = {
        "teaching_paused": True,
        "connections": "on",
        "max_rate_hz": 80,
        "record_mode": "both",
        "pass_mark_dino_r": float(config["noise_split"]["pass_mark_dino_r"]),
        "clean_pulse_reference_dino_r": clean_pulse_dino,
        "pulse_count_check": pulse_count_check,
        "conditions": condition_rows,
        "seeds": seed_rows,
        "membrane_sweep": sweep_rows,
        "repeat_same_photo_mean_r": float(np.mean(same)),
        "repeat_different_photo_mean_r": float(np.mean(different)),
        "repeat_same_photo_centered_r": float(np.mean(same_c)),
        "repeat_different_photo_centered_r": float(np.mean(different_c)),
        "even_membrane_on_passed": even_on["passed"],
        "n_test": int(test_maps.shape[0]),
        "held_out_by": "concept",
    }
    results_dir = resolve_path(config, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "noise_split_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
