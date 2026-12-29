#!/usr/bin/env python3
"""Fix the pulse input, then test the dish. Teaching stays paused."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data.splits import held_out_concepts_from_training, official_split
from src.data.things_eeg2 import load_things_eeg2
from src.network import build_network
from src.pulse_codes import deliver_amplitude, deliver_even, deliver_poisson
from src.spatiotemporal import (
    fit_dino_code_transform,
    fit_site_pulse_transform,
    flatten_binned_spikes,
    flatten_pulses,
)
from scripts.run_noise_wiring import _fit_alpha, _val_concepts


def _guard_no_standins(config: dict) -> None:
    if config["dataset"]["name"] != "things-eeg2":
        raise RuntimeError("The input-fix test must use THINGS-EEG2, not a stand-in dataset")


def _val_score(fit_x, val_x, train_dino, fit_idx, val_idx, config):
    alpha, score = _fit_alpha(
        fit_x[fit_idx], train_dino[fit_idx], val_x[val_idx], train_dino[val_idx], config
    )
    return float(score), float(alpha)


def _dish_cfg(base, seed, pulse_mode, frame_steps, amplitude, stagger, membrane=1.0):
    cfg = copy.deepcopy(base)
    cfg["seed"] = int(seed)
    cfg["dish"]["max_rate_hz"] = 80
    cfg["dish"]["recurrent"] = True
    cfg["dish"]["pulse_mode"] = pulse_mode
    cfg["dish"]["frame_steps"] = int(frame_steps)
    cfg["dish"]["pulse_amplitude"] = float(amplitude)
    cfg["dish"]["stagger_steps"] = int(stagger)
    cfg["dish"]["membrane_noise"] = membrane > 0
    cfg["dish"]["membrane_noise_scale"] = float(membrane)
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "input_fix.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    _guard_no_standins(config)

    dataset = load_things_eeg2(config)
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
    val_concepts = _val_concepts(train_images, int(config["noise_wiring"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)

    dt = float(config["dish"]["dt"])
    max_rate = 80.0
    base_steps = 20
    n_frames = int(config["stimulus"]["n_frames"])
    step1 = []

    clean_score, clean_alpha = _val_score(
        flatten_pulses(train_rates),
        flatten_pulses(train_rates),
        train_dino,
        fit_idx,
        val_idx,
        config,
    )
    step1.append(
        {
            "name": "clean_rates",
            "val_dino_r": clean_score,
            "alpha": clean_alpha,
            "pulses_per_site_frame": None,
            "stim_ms": n_frames * base_steps * dt,
        }
    )

    amp = deliver_amplitude(train_rates)
    amp_score, amp_alpha = _val_score(
        flatten_pulses(amp), flatten_pulses(amp), train_dino, fit_idx, val_idx, config
    )
    step1.append(
        {
            "name": "amplitude",
            "val_dino_r": amp_score,
            "alpha": amp_alpha,
            "pulses_per_site_frame": 1.0,
            "stim_ms": n_frames * base_steps * dt,
        }
    )

    candidates = [("amplitude", amp_score, {"pulse_mode": "amplitude", "frame_steps": base_steps})]
    for mult in config["input_fix"]["frame_multipliers"]:
        steps = base_steps * int(mult)
        even = deliver_even(train_rates, max_rate, steps, dt)
        rand = deliver_poisson(train_rates, max_rate, steps, dt, seed=0)
        even_score, even_alpha = _val_score(
            flatten_pulses(even), flatten_pulses(even), train_dino, fit_idx, val_idx, config
        )
        rand_score, rand_alpha = _val_score(
            flatten_pulses(rand), flatten_pulses(rand), train_dino, fit_idx, val_idx, config
        )
        step1.append(
            {
                "name": f"even_x{mult}",
                "val_dino_r": even_score,
                "alpha": even_alpha,
                "pulses_per_site_frame": float(even.mean()),
                "stim_ms": n_frames * steps * dt,
            }
        )
        step1.append(
            {
                "name": f"poisson_x{mult}",
                "val_dino_r": rand_score,
                "alpha": rand_alpha,
                "pulses_per_site_frame": float(rand.mean()),
                "stim_ms": n_frames * steps * dt,
            }
        )
        candidates.append((f"even_x{mult}", even_score, {"pulse_mode": "even", "frame_steps": steps}))
        candidates.append(
            (f"poisson_x{mult}", rand_score, {"pulse_mode": "poisson", "frame_steps": steps})
        )

    print(json.dumps(step1, indent=2), flush=True)
    passing = [row for row in candidates if row[1] >= float(config["input_fix"]["step1_pass_dino_r"])]
    summary = {
        "teaching_paused": True,
        "earlier_0247_stimulus": {
            "pulse_mode": "even_phase_accumulator",
            "detail": (
                "The 0.247 run used a continuous phase accumulator, not the later "
                "per-frame integer schedule. Each step added rate * 80 Hz * 1 ms / 1000 "
                "to a per-site phase. A binary pulse of amplitude 22 was emitted whenever "
                "phase reached 1, then phase was reduced by 1. Phase carried across the "
                "8 frames. Frame length was 20 ms, max_rate_hz 80, membrane noise off, "
                "connections on, record_mode both."
            ),
            "frame_steps": 20,
            "n_frames": 8,
            "max_rate_hz": 80,
            "pulse_amplitude": 22.0,
            "binary_pulses": True,
        },
        "step1": step1,
        "step1_pass_dino_r": float(config["input_fix"]["step1_pass_dino_r"]),
        "step1_passed": bool(passing),
    }

    if not passing:
        summary["stopped_after"] = "step1"
        results_dir = resolve_path(config, "results_dir")
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "input_fix_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, indent=2), flush=True)
        return

    best_name, best_score, best_spec = max(passing, key=lambda row: row[1])
    print(f"step 2 using {best_name} val {best_score:.4f}", flush=True)

    step2 = []
    for stagger_name, stagger in (("together", 0), ("staggered", int(config["input_fix"]["stagger_steps"]))):
        for amplitude in config["input_fix"]["amplitude_grid"]:
            cfg = _dish_cfg(
                config,
                0,
                best_spec["pulse_mode"],
                best_spec["frame_steps"],
                amplitude,
                stagger,
                membrane=1.0,
            )
            train_spikes, firing = _simulate(cfg, train_rates)
            score, alpha = _val_score(
                train_spikes, train_spikes, train_dino, fit_idx, val_idx, cfg
            )
            step2.append(
                {
                    "timing": stagger_name,
                    "pulse_amplitude": float(amplitude),
                    "val_dino_r": score,
                    "alpha": alpha,
                    "firing_rate": firing,
                    "firing_gap": abs(firing - float(config["input_fix"]["target_firing"])),
                }
            )
            print(
                f"  {stagger_name} amp {amplitude} val {score:.4f} fire {firing:.3f}",
                flush=True,
            )

    chosen = min(step2, key=lambda row: (row["firing_gap"], -row["val_dino_r"]))
    summary["step2"] = step2
    summary["chosen"] = chosen
    summary["best_code"] = best_name

    print("step 3 frozen test", flush=True)
    seed_rows = []
    for seed in config["noise_wiring"]["seeds"]:
        cfg = _dish_cfg(
            config,
            int(seed),
            best_spec["pulse_mode"],
            best_spec["frame_steps"],
            chosen["pulse_amplitude"],
            0 if chosen["timing"] == "together" else int(config["input_fix"]["stagger_steps"]),
            membrane=1.0,
        )
        train_spikes, _ = _simulate(cfg, train_rates)
        test_spikes, firing = _simulate(cfg, test_rates)
        alpha, _ = _fit_alpha(
            train_spikes[fit_idx],
            train_dino[fit_idx],
            train_spikes[val_idx],
            train_dino[val_idx],
            cfg,
        )
        from scripts.run_noise_wiring import _score_with_alpha

        test_r = _score_with_alpha(
            train_spikes, train_dino, test_spikes, test_dino, alpha, cfg
        )
        seed_rows.append(
            {
                "seed": int(seed),
                "test_dino_r": test_r,
                "firing_rate": firing,
                "alpha": alpha,
                "passed": bool(test_r >= float(config["input_fix"]["step3_pass_dino_r"])),
            }
        )
        print(f"  seed {seed} test {test_r:.4f} fire {firing:.3f}", flush=True)

    mean_test = float(np.mean([row["test_dino_r"] for row in seed_rows]))
    summary["step3"] = seed_rows
    summary["step3_mean_dino_r"] = mean_test
    summary["step3_passed"] = bool(mean_test >= float(config["input_fix"]["step3_pass_dino_r"]))
    summary["stopped_after"] = "step3"
    results_dir = resolve_path(config, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "input_fix_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
