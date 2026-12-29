#!/usr/bin/env python3
"""2x2 noise/wiring test, then 20 repeats of each held-out photo. Teaching stays paused."""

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
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data.splits import held_out_concepts_from_training, official_split
from src.data.things_eeg2 import load_things_eeg2
from src.metrics import mean_feature_r, pearson_safe
from src.network import build_network
from src.spatiotemporal import (
    fit_dino_code_transform,
    fit_site_pulse_transform,
    flatten_binned_spikes,
    flatten_pulses,
)


def _guard_no_standins(config: dict) -> None:
    if config["dataset"]["name"] != "things-eeg2":
        raise RuntimeError("The noise/wiring test must use THINGS-EEG2, not a stand-in dataset")


def _val_concepts(train_images, n_val_concepts: int) -> set[str]:
    concepts = sorted({record.concept for record in train_images})
    if n_val_concepts <= 0 or n_val_concepts >= len(concepts):
        raise ValueError("n_val_concepts must leave both fit and validation concepts")
    return set(concepts[-n_val_concepts:])


def _fit_alpha(train_x, train_y, val_x, val_y, config) -> tuple[float, float]:
    best_alpha = float(config["ridge"]["alpha"])
    best_score = -1e9
    for alpha in config["ridge"]["alpha_grid"]:
        model = Ridge(
            alpha=float(alpha),
            fit_intercept=bool(config["ridge"]["fit_intercept"]),
            random_state=int(config["seed"]),
        )
        model.fit(train_x, train_y)
        score = mean_feature_r(model.predict(val_x), val_y)
        if score > best_score:
            best_score = score
            best_alpha = float(alpha)
    return best_alpha, best_score


def _score_with_alpha(fit_x, fit_y, test_x, test_y, alpha, config) -> float:
    model = Ridge(
        alpha=float(alpha),
        fit_intercept=bool(config["ridge"]["fit_intercept"]),
        random_state=int(config["seed"]),
    )
    model.fit(fit_x, fit_y)
    return mean_feature_r(model.predict(test_x), test_y)


def _simulate(config, pulses, dish=None):
    if dish is None:
        dish = build_network(config)
    dish_cfg = config["dish"]
    stim_cfg = config["stimulus"]
    binned = dish.transform_spatiotemporal(
        pulses,
        batch_size=int(dish_cfg["batch_size"]),
        stim_pad_indices=np.asarray(stim_cfg["stim_pad_indices"], dtype=np.int64),
        warmup_steps=int(dish_cfg["warmup_steps"]),
        frame_steps=int(dish_cfg["frame_steps"]),
        response_steps=int(dish_cfg["response_steps"]),
        n_bins=int(dish_cfg["n_bins"]),
        record_mode=str(config["noise_wiring"]["record_mode"]),
    )
    return flatten_binned_spikes(binned), float(binned.mean()), dish


def _box_config(base, box, seed: int):
    cfg = copy.deepcopy(base)
    cfg["seed"] = int(seed)
    cfg["dish"]["max_rate_hz"] = 80
    cfg["dish"]["membrane_noise"] = bool(box["membrane_noise"])
    cfg["dish"]["pulse_mode"] = str(box["pulse_mode"])
    cfg["dish"]["recurrent"] = bool(box["recurrent"])
    return cfg


def plot_boxes(rows, out_path, dpi):
    labels = [row["name"] for row in rows]
    values = [row["mean_dino_recovery_r"] for row in rows]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.bar(labels, values, color="#1f4e79")
    ax.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_ylabel("Held-out DINOv3 recovery r")
    ax.set_title("2x2 noise and wiring test")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "noise_wiring.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    _guard_no_standins(config)
    np.random.seed(int(config["seed"]))

    dataset = load_things_eeg2(config)
    train_images, test_images = official_split(dataset)
    cache_dir = resolve_path(config, "cache_dir")
    train_maps = np.load(cache_dir / f"train_{config['encoder']['cache_filename']}")
    test_maps = np.load(cache_dir / f"test_{config['encoder']['cache_filename']}")
    if args.limit is not None:
        if args.limit < int(config["image_features"]["pca_dim"]):
            raise ValueError("--limit must be >= pca_dim")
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

    pulse_alpha, pulse_val = _fit_alpha(
        train_pulse_x[fit_idx],
        train_dino[fit_idx],
        train_pulse_x[val_idx],
        train_dino[val_idx],
        config,
    )
    pulse_dino_r = _score_with_alpha(
        train_pulse_x, train_dino, test_pulse_x, test_dino, pulse_alpha, config
    )
    print(
        f"pulse reference dino recovery {pulse_dino_r:.4f} alpha {pulse_alpha}",
        flush=True,
    )

    box_rows = []
    seed_rows = []
    for box in config["noise_wiring"]["boxes"]:
        name = str(box["name"])
        dino_scores = []
        pulse_scores = []
        rates = []
        for seed in config["noise_wiring"]["seeds"]:
            print(f"{name} seed {seed}", flush=True)
            cfg = _box_config(config, box, int(seed))
            train_spikes, train_rate, dish = _simulate(cfg, train_pulses)
            test_spikes, test_rate, _ = _simulate(cfg, test_pulses, dish=dish)
            dino_alpha, dino_val = _fit_alpha(
                train_spikes[fit_idx],
                train_dino[fit_idx],
                train_spikes[val_idx],
                train_dino[val_idx],
                cfg,
            )
            pulse_a, pulse_v = _fit_alpha(
                train_spikes[fit_idx],
                train_pulse_x[fit_idx],
                train_spikes[val_idx],
                train_pulse_x[val_idx],
                cfg,
            )
            dino_r = _score_with_alpha(
                train_spikes, train_dino, test_spikes, test_dino, dino_alpha, cfg
            )
            pulse_r = _score_with_alpha(
                train_spikes, train_pulse_x, test_spikes, test_pulse_x, pulse_a, cfg
            )
            firing = 0.5 * (train_rate + test_rate)
            seed_rows.append(
                {
                    "box": name,
                    "seed": int(seed),
                    "pulse_recovery_r": pulse_r,
                    "dino_recovery_r": dino_r,
                    "firing_rate": firing,
                    "dino_alpha": dino_alpha,
                    "pulse_alpha": pulse_a,
                    "dino_val_r": dino_val,
                    "pulse_val_r": pulse_v,
                    "pulse_reference_dino_r": pulse_dino_r,
                    "pulse_reference_alpha": pulse_alpha,
                }
            )
            dino_scores.append(dino_r)
            pulse_scores.append(pulse_r)
            rates.append(firing)
            print(
                f"  pulse {pulse_r:.4f} dino {dino_r:.4f} fire {firing:.4f}",
                flush=True,
            )
        box_rows.append(
            {
                "name": name,
                "mean_pulse_recovery_r": float(np.mean(pulse_scores)),
                "mean_dino_recovery_r": float(np.mean(dino_scores)),
                "mean_firing_rate": float(np.mean(rates)),
                "pulse_reference_dino_r": pulse_dino_r,
            }
        )

    print("20-repeat test on held-out photos", flush=True)
    current = _box_config(
        config,
        {
            "membrane_noise": True,
            "pulse_mode": "poisson",
            "recurrent": True,
        },
        0,
    )
    train_spikes, _, dish = _simulate(current, train_pulses)
    dino_alpha, _ = _fit_alpha(
        train_spikes[fit_idx],
        train_dino[fit_idx],
        train_spikes[val_idx],
        train_dino[val_idx],
        current,
    )
    repeats = []
    n_repeats = int(config["noise_wiring"]["n_repeats"])
    for rep in range(n_repeats):
        print(f"repeat {rep + 1}/{n_repeats}", flush=True)
        spikes, _, dish = _simulate(current, test_pulses, dish=dish)
        repeats.append(spikes)
    stacked = np.stack(repeats, axis=0)
    same = []
    for photo in range(stacked.shape[1]):
        for i in range(n_repeats):
            for j in range(i + 1, n_repeats):
                same.append(pearson_safe(stacked[i, photo], stacked[j, photo]))
    different = []
    rng = np.random.default_rng(int(config["seed"]))
    for _ in range(len(same)):
        p1, p2 = rng.choice(stacked.shape[1], size=2, replace=False)
        r1 = int(rng.integers(0, n_repeats))
        r2 = int(rng.integers(0, n_repeats))
        different.append(pearson_safe(stacked[r1, p1], stacked[r2, p2]))
    single_scores = [
        _score_with_alpha(
            train_spikes, train_dino, stacked[rep], test_dino, dino_alpha, current
        )
        for rep in range(n_repeats)
    ]
    averaged = stacked.mean(axis=0)
    averaged_r = _score_with_alpha(
        train_spikes, train_dino, averaged, test_dino, dino_alpha, current
    )

    figures_dir = resolve_path(config, "figures_dir")
    plot_boxes(
        box_rows,
        figures_dir / config["figures"]["boxes_filename"],
        int(config["figures"]["dpi"]),
    )

    summary = {
        "teaching_paused": True,
        "max_rate_hz": 80,
        "record_mode": "both",
        "n_train_fit": int(fit_idx.shape[0]),
        "n_val": int(val_idx.shape[0]),
        "n_test": int(test_maps.shape[0]),
        "held_out_by": "concept",
        "val_fit_split": "train_concepts",
        "pulse_reference_dino_r": pulse_dino_r,
        "pulse_reference_alpha": pulse_alpha,
        "pulse_reference_val_r": pulse_val,
        "boxes": box_rows,
        "seeds": seed_rows,
        "repeat_same_photo_mean_r": float(np.mean(same)),
        "repeat_different_photo_mean_r": float(np.mean(different)),
        "repeat_single_trial_dino_r_mean": float(np.mean(single_scores)),
        "repeat_averaged_dino_r": averaged_r,
        "repeat_dino_alpha": dino_alpha,
        "n_repeats": n_repeats,
    }
    results_dir = resolve_path(config, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "noise_wiring_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
