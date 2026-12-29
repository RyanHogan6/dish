#!/usr/bin/env python3
"""Teach the dish only after it keeps some of the pulse code."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import shuffled_training_targets
from src.config import load_config, resolve_path
from src.data.pairing import pair_images_with_eeg
from src.data.splits import official_split
from src.data.things_eeg2 import load_things_eeg2
from src.metrics import accuracy_over_time, mean_feature_r, window_mean
from src.network import build_network
from src.readout import fit_ridge
from src.spatiotemporal import (
    fit_dino_code_transform,
    fit_site_pulse_transform,
    flatten_pulses,
)
from src.targets import (
    fit_eeg_transform,
    fit_standardizer_on_training,
    times_to_ms,
    transform_eeg_split,
    window_mask_from_times,
)
from src.teaching.torch_dish import build_teachable_dish
from src.teaching.train import (
    _device,
    spatiotemporal_spike_features,
    teach_spatiotemporal_dish,
)


def _guard_no_standins(config: dict) -> None:
    if config["dataset"]["name"] != "things-eeg2":
        raise RuntimeError(
            "Preservation teaching must use THINGS-EEG2, not a stand-in dataset"
        )


def score_recovery(train_x, test_x, train_y, test_y, config):
    model = fit_ridge(train_x, train_y, config)
    pred = model.predict(test_x)
    return mean_feature_r(pred, test_y)


def score_eeg(train_x, test_x, train_avg, test_avg, window_mask, config):
    n_images, n_channels, n_times = train_avg.shape
    flat = train_avg.reshape(n_images, n_channels * n_times)
    standardizer = fit_standardizer_on_training(flat)
    model = fit_ridge(train_x, standardizer.transform(flat), config)
    pred_std = model.predict(test_x)
    pred = pred_std * standardizer.scale_ + standardizer.mean_
    pred = pred.reshape(test_x.shape[0], n_channels, n_times)
    scores = accuracy_over_time(pred, test_avg)
    return window_mean(scores, window_mask)


def _best_condition(config, summary):
    wanted = str(config["teaching"]["best_condition"])
    for row in config["preservation"]["sweep"]:
        if row["name"] == wanted:
            return row
    if summary.get("best_sweep_name"):
        for row in config["preservation"]["sweep"]:
            if row["name"] == summary["best_sweep_name"]:
                return row
    raise RuntimeError("Could not find the best preservation condition")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "preservation.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    _guard_no_standins(config)
    np.random.seed(int(config["seed"]))

    results_dir = resolve_path(config, "results_dir")
    summary_path = results_dir / "preservation_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError("Run the preservation suite before teaching")
    prior = json.loads(summary_path.read_text(encoding="utf-8"))
    gate = float(config["preservation"]["teaching_gate_pulse_recovery_r"])
    if float(prior["best_sweep_pulse_recovery_r"]) <= gate:
        skipped = {
            "teaching_ran": False,
            "teaching_reason": (
                "Teaching stayed off because no dish condition recovered the "
                f"pulse code above r={gate}."
            ),
        }
        (results_dir / "preservation_teach_summary.json").write_text(
            json.dumps(skipped, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(skipped, indent=2), flush=True)
        return

    condition = _best_condition(config, prior)
    cfg = copy.deepcopy(config)
    if "max_rate_hz" in condition:
        cfg["dish"]["max_rate_hz"] = condition["max_rate_hz"]
    cfg["teaching"]["record_mode"] = str(condition.get("record_mode", "both"))

    dataset = load_things_eeg2(cfg)
    paired = pair_images_with_eeg(dataset)
    train_images, test_images = official_split(dataset)
    cache_dir = resolve_path(cfg, "cache_dir")
    train_maps = np.load(cache_dir / f"train_{cfg['encoder']['cache_filename']}")
    test_maps = np.load(cache_dir / f"test_{cfg['encoder']['cache_filename']}")
    if args.limit is not None:
        train_maps = train_maps[: args.limit]
    pulse_transform = fit_site_pulse_transform(train_maps, cfg)
    dino_transform = fit_dino_code_transform(train_maps, cfg)
    train_pulses = pulse_transform.transform(train_maps)
    test_pulses = pulse_transform.transform(test_maps)
    train_dino = dino_transform.transform(train_maps)
    test_dino = dino_transform.transform(test_maps)
    train_pulse_x = flatten_pulses(train_pulses)
    test_pulse_x = flatten_pulses(test_pulses)

    train_avg, train_y64, eeg_transform = fit_eeg_transform(paired.train.eeg, cfg)
    test_avg, _ = transform_eeg_split(paired.test.eeg, eeg_transform)
    if args.limit is not None:
        train_avg = train_avg[: args.limit]
        train_y64 = train_y64[: args.limit]
    times_ms = times_to_ms(
        paired.train.eeg.times_s,
        float(cfg["eeg"]["time_unit_seconds_if_max_abs_below"]),
    )
    window_mask = window_mask_from_times(
        times_ms,
        float(cfg["eeg"]["window_start_ms"]),
        float(cfg["eeg"]["window_end_ms"]),
    )
    eeg_scaler = fit_standardizer_on_training(train_y64)
    eeg_teacher = eeg_scaler.transform(train_y64).astype(np.float32)
    shuffled_teacher = shuffled_training_targets(eeg_teacher, int(cfg["seed"]))
    dino_scaler = fit_standardizer_on_training(train_dino)
    dino_teacher = dino_scaler.transform(train_dino).astype(np.float32)
    pulse_scaler = fit_standardizer_on_training(train_pulse_x)
    pulse_teacher = pulse_scaler.transform(train_pulse_x).astype(np.float32)

    source = build_network(cfg)
    eval_batch = int(cfg["teaching"]["eval_batch_size"])
    seed = int(cfg["seed"])
    dish_cfg = cfg["dish"]
    stim_cfg = cfg["stimulus"]
    record_mode = str(cfg["teaching"]["record_mode"])
    feat_kwargs = dict(
        batch_size=eval_batch,
        stim_pad_indices=np.asarray(stim_cfg["stim_pad_indices"], dtype=np.int64),
        warmup_steps=int(dish_cfg["warmup_steps"]),
        frame_steps=int(dish_cfg["frame_steps"]),
        response_steps=int(dish_cfg["response_steps"]),
        n_bins=int(dish_cfg["n_bins"]),
        record_mode=record_mode,
    )

    print("scoring untaught best-condition dish", flush=True)
    untaught = build_teachable_dish(cfg, source).to(_device(cfg))
    untaught_train = spatiotemporal_spike_features(
        untaught, train_pulses, seed=seed, **feat_kwargs
    )
    untaught_test = spatiotemporal_spike_features(
        untaught, test_pulses, seed=seed + 17, **feat_kwargs
    )

    print("teaching dish to recover the pulse code", flush=True)
    recovered = teach_spatiotemporal_dish(
        cfg, source, train_pulses, pulse_teacher, "pulse_code"
    )

    def _clone():
        clone = build_teachable_dish(cfg, source)
        clone.load_state_dict(
            {key: value.detach().cpu() for key, value in recovered.dish.state_dict().items()}
        )
        return clone

    print("teaching dish with EEG", flush=True)
    eeg_taught = teach_spatiotemporal_dish(
        cfg, source, train_pulses, eeg_teacher, "eeg", start_dish=_clone()
    )
    print("teaching dish with shuffled EEG", flush=True)
    shuffled_taught = teach_spatiotemporal_dish(
        cfg,
        source,
        train_pulses,
        shuffled_teacher,
        "eeg_shuffled",
        start_dish=_clone(),
    )
    print("teaching dish with DINOv3 features", flush=True)
    dino_taught = teach_spatiotemporal_dish(
        cfg, source, train_pulses, dino_teacher, "dinov3", start_dish=_clone()
    )

    def _eval(dish):
        train_x = spatiotemporal_spike_features(
            dish, train_pulses, seed=seed, **feat_kwargs
        )
        test_x = spatiotemporal_spike_features(
            dish, test_pulses, seed=seed + 17, **feat_kwargs
        )
        return {
            "pulse_recovery_r": score_recovery(
                train_x, test_x, train_pulse_x, test_pulse_x, cfg
            ),
            "dino_recovery_r": score_recovery(
                train_x, test_x, train_dino, test_dino, cfg
            ),
            "eeg_window_mean_r": score_eeg(
                train_x, test_x, train_avg, test_avg, window_mask, cfg
            ),
        }

    taught = {
        "untaught": {
            "pulse_recovery_r": score_recovery(
                untaught_train, untaught_test, train_pulse_x, test_pulse_x, cfg
            ),
            "dino_recovery_r": score_recovery(
                untaught_train, untaught_test, train_dino, test_dino, cfg
            ),
            "eeg_window_mean_r": score_eeg(
                untaught_train, untaught_test, train_avg, test_avg, window_mask, cfg
            ),
        },
        "pulse_taught": _eval(recovered.dish),
        "eeg_taught": _eval(eeg_taught.dish),
        "shuffled_taught": _eval(shuffled_taught.dish),
        "dino_taught": _eval(dino_taught.dish),
    }
    summary = {
        "teaching_ran": True,
        "best_condition": condition["name"],
        "record_mode": record_mode,
        "n_train": int(train_maps.shape[0]),
        "n_test": int(test_maps.shape[0]),
        "held_out_by": "concept",
        "teaching_fit_split": recovered.fit_split_,
        "pulse_taught_final_loss": recovered.epoch_losses[-1],
        "eeg_taught_final_loss": eeg_taught.epoch_losses[-1],
        "untaught": taught["untaught"],
        "pulse_taught": taught["pulse_taught"],
        "eeg_taught": taught["eeg_taught"],
        "shuffled_taught": taught["shuffled_taught"],
        "dino_taught": taught["dino_taught"],
        "eeg_taught_minus_untaught": (
            taught["eeg_taught"]["eeg_window_mean_r"]
            - taught["untaught"]["eeg_window_mean_r"]
        ),
        "eeg_taught_minus_shuffled": (
            taught["eeg_taught"]["eeg_window_mean_r"]
            - taught["shuffled_taught"]["eeg_window_mean_r"]
        ),
    }
    (results_dir / "preservation_teach_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
