#!/usr/bin/env python3
"""Rerun the 0.273 test with independent noise, then rescore the saved stand-in."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adapter import (
    DishStandIn,
    alter_pulses,
    blend_pulses,
    center_features,
    random_pulses,
)
from src.config import load_config, resolve_path
from src.data.splits import held_out_concepts_from_training, official_split
from src.data.things_eeg2 import load_things_eeg2
from src.metrics import mean_feature_r
from src.network import build_network
from src.spatiotemporal import (
    fit_dino_code_transform,
    fit_site_pulse_transform,
    flatten_binned_spikes,
)
from scripts.run_noise_wiring import _fit_alpha, _score_with_alpha, _val_concepts


def _centered_corr(pred: np.ndarray, actual: np.ndarray) -> float:
    return float(mean_feature_r(center_features(pred), center_features(actual)))


def _ceiling(half_corr: float) -> float:
    if half_corr <= -1.0:
        return 0.0
    return float(math.sqrt(max(0.0, 2.0 * half_corr / (1.0 + half_corr))))


def _dish_cfg(base, wiring_seed: int, noise_seed: int):
    cfg = copy.deepcopy(base)
    cfg["seed"] = int(wiring_seed)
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
        stim_pad_indices=np.asarray(cfg["stimulus"]["stim_pad_indices"], dtype=np.int64),
        warmup_steps=int(cfg["dish"]["warmup_steps"]),
        frame_steps=int(cfg["dish"]["frame_steps"]),
        response_steps=int(cfg["dish"]["response_steps"]),
        n_bins=int(cfg["dish"]["n_bins"]),
        record_mode="both",
    )
    return flatten_binned_spikes(binned), float(binned.mean())


def _load_standin(path: Path) -> DishStandIn:
    payload = torch.load(path, map_location="cpu")
    model = DishStandIn(
        int(payload["n_in"]),
        int(payload["n_out"]),
        int(payload["hidden"]),
        int(payload["depth"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def _predict(model: DishStandIn, pulses: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        mean, _ = model(torch.from_numpy(np.asarray(pulses, dtype=np.float32)))
    return mean.numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "adapter.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.limit is not None:
        raise RuntimeError("The noise audit uses the full photo sets, not --limit")
    started = time.time()

    dataset = load_things_eeg2(config)
    train_images, _ = official_split(dataset)
    cache_dir = resolve_path(config, "cache_dir")
    train_maps = np.load(cache_dir / f"train_{config['encoder']['cache_filename']}")
    test_maps = np.load(cache_dir / f"test_{config['encoder']['cache_filename']}")
    pulse_transform = fit_site_pulse_transform(train_maps, config)
    dino_transform = fit_dino_code_transform(train_maps, config)
    train_rates = pulse_transform.transform(train_maps)
    test_rates = pulse_transform.transform(test_maps)
    train_dino = dino_transform.transform(train_maps)
    test_dino = dino_transform.transform(test_maps)
    val_concepts = _val_concepts(train_images, int(config["adapter"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)

    noise_audit = {
        "zero_two_seven_three_run": (
            "input_fix step 3 built one dish for all training photos and a new dish "
            "for the 200 test photos. Within each run, noise advanced across photos "
            "and batches. The test run restarted the same seed, so test photo i "
            "replayed the noise stream of training photo i. Photos inside one run "
            "did not share identical noise."
        ),
        "older_20_repeat_test": (
            "The noise-wiring 20-repeat test reused one dish object, so those repeats "
            "were independent."
        ),
        "affected_by_identical_repeats": [
            "adapter Stage 1 held-out 20-repeat recordings",
            "adapter Stage 1 repair scores and ceilings",
        ],
        "not_identical_across_photos": [
            "input_fix 0.273 test",
            "distill untaught dish scores",
            "noise-wiring 20-repeat test",
        ],
    }

    rows = []
    for wiring in config["noise_wiring"]["seeds"]:
        for noise_seed in config["adapter"]["audit_noise_seeds"]:
            print(f"0.273 rerun wiring {wiring} noise {noise_seed}", flush=True)
            cfg = _dish_cfg(config, int(wiring), int(noise_seed))
            train_spikes, _ = _simulate(cfg, train_rates)
            test_spikes, firing = _simulate(cfg, test_rates)
            alpha, _ = _fit_alpha(
                train_spikes[fit_idx],
                train_dino[fit_idx],
                train_spikes[val_idx],
                train_dino[val_idx],
                cfg,
            )
            test_r = _score_with_alpha(
                train_spikes, train_dino, test_spikes, test_dino, alpha, cfg
            )
            rows.append(
                {
                    "wiring_seed": int(wiring),
                    "noise_seed": int(noise_seed),
                    "test_dino_r": float(test_r),
                    "firing_rate": float(firing),
                    "alpha": float(alpha),
                    "passed_0173": bool(test_r >= 0.173),
                }
            )
            print(f"  test {test_r:.4f} fire {firing:.3f}", flush=True)

    val_rates = train_rates[val_idx]
    val_pca = val_rates.reshape(val_rates.shape[0], -1)
    val_alt_rates = np.concatenate(
        [
            alter_pulses(val_rates, float(config["adapter"]["alter_noise_std"]), seed=4),
            blend_pulses(val_rates, seed=5),
            random_pulses(
                val_rates.shape[0],
                int(config["stimulus"]["n_frames"]),
                int(config["stimulus"]["n_sites"]),
                seed=6,
            ),
        ],
        axis=0,
    )
    val_alt = val_alt_rates.reshape(val_alt_rates.shape[0], -1)

    print("record 20 independent held-out repeats", flush=True)
    pca_repeats = []
    alt_repeats = []
    for rep in range(20):
        cfg = _dish_cfg(config, 0, 1000 + rep)
        pca_spikes, _ = _simulate(cfg, val_rates)
        alt_spikes, _ = _simulate(cfg, val_alt_rates)
        pca_repeats.append(pca_spikes)
        alt_repeats.append(alt_spikes)
        print(f"  repeat {rep + 1}/20", flush=True)
    pca_repeats = np.stack(pca_repeats, axis=0)
    alt_repeats = np.stack(alt_repeats, axis=0)
    pca_avg = pca_repeats.mean(axis=0)
    alt_avg = alt_repeats.mean(axis=0)

    results_dir = resolve_path(config, "results_dir")
    model = _load_standin(results_dir / "adapter_standin.pt")
    pred_pca = _predict(model, val_pca)
    pred_alt = _predict(model, val_alt)

    train_cfg = _dish_cfg(config, 0, 7)
    train_pca_spikes, _ = _simulate(train_cfg, train_rates[fit_idx])
    readout = Ridge(alpha=10000.0, fit_intercept=True, random_state=0)
    readout.fit(train_pca_spikes, train_dino[fit_idx])

    def _group(pred, repeats, avg):
        half = repeats.shape[0] // 2
        spike_half = _centered_corr(repeats[:half].mean(0), repeats[half:].mean(0))
        spike_standin = _centered_corr(pred, avg)
        read_half = _centered_corr(
            readout.predict(repeats[:half].mean(0)),
            readout.predict(repeats[half:].mean(0)),
        )
        read_standin = _centered_corr(readout.predict(pred), readout.predict(avg))
        spike_ceiling = _ceiling(spike_half)
        read_ceiling = _ceiling(read_half)
        return {
            "spike_half_corr": spike_half,
            "spike_ceiling": spike_ceiling,
            "spike_standin_corr": spike_standin,
            "spike_over_ceiling": 0.0 if spike_ceiling <= 0 else spike_standin / spike_ceiling,
            "readout_half_corr": read_half,
            "readout_ceiling": read_ceiling,
            "readout_standin_corr": read_standin,
            "readout_over_ceiling": 0.0 if read_ceiling <= 0 else read_standin / read_ceiling,
            "readout_pass_mark": 0.80 * read_ceiling,
            "readout_passed": bool(read_standin >= 0.80 * read_ceiling and read_ceiling > 0),
            "repeats_are_independent": bool(
                not np.array_equal(repeats[0], repeats[1])
            ),
        }

    pca_score = _group(pred_pca, pca_repeats, pca_avg)
    alt_score = _group(pred_alt, alt_repeats, alt_avg)
    scores = [row["test_dino_r"] for row in rows]
    elapsed = time.time() - started
    summary = {
        "noise_audit": noise_audit,
        "rerun_0273": rows,
        "rerun_mean_test_dino_r": float(np.mean(scores)),
        "rerun_min_test_dino_r": float(np.min(scores)),
        "rerun_all_above_0173": bool(all(row["passed_0173"] for row in rows)),
        "standin_rescored_without_retraining": True,
        "ceiling_formula": "sqrt(2 * r_half / (1 + r_half))",
        "validation_pca": pca_score,
        "validation_altered": alt_score,
        "standin_readout_passed": bool(
            pca_score["readout_passed"] and alt_score["readout_passed"]
        ),
        "seconds": elapsed,
        "gpu_cost_usd": elapsed * float(config["adapter"]["a10_usd_per_sec"]),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        results_dir / "adapter_independent_repeats.npz",
        val_pca_repeats=pca_repeats,
        val_alt_repeats=alt_repeats,
    )
    (results_dir / "noise_audit_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
