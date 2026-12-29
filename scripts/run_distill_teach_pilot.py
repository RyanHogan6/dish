#!/usr/bin/env python3
"""Staged distillation teaching pilot. Test photos stay unused after the untaught check."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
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
from src.spatiotemporal import fit_dino_code_transform
from src.targets import fit_standardizer_on_training
from src.teaching.torch_dish import build_teachable_dish
from src.teaching.train import _device, spatiotemporal_spike_features, teach_spatiotemporal_dish
from scripts.run_noise_wiring import _val_concepts


def _guard_no_standins(config: dict) -> None:
    if config["dataset"]["name"] != "things-eeg2":
        raise RuntimeError("The teaching pilot must use THINGS-EEG2, not a stand-in dataset")
    if config["encoder"]["name"] != "dinov3":
        raise RuntimeError("The teaching target must stay DINOv3")
    if config["dish"]["pulse_mode"] != "amplitude":
        raise RuntimeError("The teachable dish must use amplitude pulses")
    if bool(config["teaching"]["train_coupling"]):
        raise RuntimeError("The pilot must freeze electrode links")


def _cfg(base, seed):
    cfg = copy.deepcopy(base)
    cfg["seed"] = int(seed)
    cfg["teaching"] = dict(base["teaching"])
    cfg["teaching"]["train_coupling"] = False
    cfg["teaching"]["record_mode"] = "both"
    return cfg


def _feat_kwargs(cfg):
    return dict(
        batch_size=int(cfg["teaching"]["eval_batch_size"]),
        stim_pad_indices=np.asarray(cfg["stimulus"]["stim_pad_indices"], dtype=np.int64),
        warmup_steps=int(cfg["dish"]["warmup_steps"]),
        frame_steps=int(cfg["dish"]["frame_steps"]),
        response_steps=int(cfg["dish"]["response_steps"]),
        n_bins=int(cfg["dish"]["n_bins"]),
        record_mode=str(cfg["teaching"]["record_mode"]),
    )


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


def _ridge_score(train_x, test_x, train_y, test_y, alpha):
    model = Ridge(alpha=float(alpha), fit_intercept=True, random_state=0)
    model.fit(train_x, train_y)
    return float(mean_feature_r(model.predict(test_x), test_y))


def _simulate(dish, pulses, seed, cfg):
    spikes = spatiotemporal_spike_features(dish, pulses, seed=seed, **_feat_kwargs(cfg))
    return spikes, float(spikes.mean())


def _load_pixel_and_dino(config, include_test: bool):
    dataset = load_things_eeg2(config)
    train_images, test_images = official_split(dataset)
    cache_dir = resolve_path(config, "cache_dir")
    train_maps = np.load(cache_dir / f"train_{config['encoder']['cache_filename']}")
    train_thumbs = cache_thumbnails(
        cache_dir / config["distill"]["thumb_cache_train"],
        [record.path for record in train_images],
    )
    pixel_transform = fit_pixel_pulse_transform(train_thumbs, config)
    dino_transform = fit_dino_code_transform(train_maps, config)
    train_rates = pixel_transform.transform(train_thumbs)
    train_dino = dino_transform.transform(train_maps)
    payload = {
        "train_images": train_images,
        "train_rates": train_rates,
        "train_dino": train_dino,
    }
    if include_test:
        test_maps = np.load(cache_dir / f"test_{config['encoder']['cache_filename']}")
        test_thumbs = cache_thumbnails(
            cache_dir / config["distill"]["thumb_cache_test"],
            [record.path for record in test_images],
        )
        payload["test_rates"] = pixel_transform.transform(test_thumbs)
        payload["test_dino"] = dino_transform.transform(test_maps)
    return payload


def _untaught_check(config, data):
    val_concepts = _val_concepts(data["train_images"], int(config["distill"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(data["train_images"], val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    rows = []
    low = float(config["teaching"]["untaught_score_min"])
    high = float(config["teaching"]["untaught_score_max"])
    for seed in config["distill"]["seeds"]:
        print(f"untaught teachable dish seed {seed}", flush=True)
        cfg = _cfg(config, int(seed))
        source = build_network(cfg)
        dish = build_teachable_dish(cfg, source).to(_device(cfg))
        dish.eval()
        train_spikes, firing = _simulate(dish, data["train_rates"], int(seed), cfg)
        test_spikes, _ = _simulate(dish, data["test_rates"], int(seed) + 17, cfg)
        alpha, val_score = _choose_alpha(
            train_spikes,
            train_spikes,
            data["train_dino"],
            data["train_dino"],
            fit_idx,
            val_idx,
            cfg,
        )
        test_score = _ridge_score(
            train_spikes, test_spikes, data["train_dino"], data["test_dino"], alpha
        )
        row = {
            "seed": int(seed),
            "val_dino_r": val_score,
            "test_dino_r": test_score,
            "alpha": alpha,
            "firing_rate": firing,
            "in_band": bool(low <= test_score <= high),
        }
        rows.append(row)
        print(
            f"  seed {seed} test {test_score:.4f} val {val_score:.4f} fire {firing:.3f}",
            flush=True,
        )
    passed = all(row["in_band"] for row in rows)
    return {
        "seeds": rows,
        "mean_test_dino_r": float(np.mean([row["test_dino_r"] for row in rows])),
        "score_band": [low, high],
        "passed": passed,
        "numpy_reference": [0.121, 0.122, 0.131, 0.120, 0.127],
    }


def _overfit_pilot(config, data):
    cfg = _cfg(config, 0)
    n_photos = int(cfg["teaching"]["overfit_photos"])
    rng = np.random.default_rng(0)
    val_concepts = _val_concepts(data["train_images"], int(config["distill"]["n_val_concepts"]))
    fit_idx, _ = held_out_concepts_from_training(data["train_images"], val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    chosen = np.sort(rng.choice(fit_idx, size=n_photos, replace=False))
    pulses = data["train_rates"][chosen]
    targets = data["train_dino"][chosen]
    scaler = fit_standardizer_on_training(targets)
    teacher = scaler.transform(targets).astype(np.float32)

    source = build_network(cfg)
    untaught = build_teachable_dish(cfg, source).to(_device(cfg))
    coupling_before = untaught.coupling().detach().cpu().numpy().copy()
    weights_before = untaught.weights().detach().cpu().numpy().copy()
    untaught_spikes, untaught_fire = _simulate(untaught, pulses, 0, cfg)
    untaught_alpha, _ = _choose_alpha(
        untaught_spikes,
        untaught_spikes,
        targets,
        targets,
        np.arange(n_photos),
        np.arange(n_photos),
        cfg,
    )
    untaught_fit = _ridge_score(untaught_spikes, untaught_spikes, targets, targets, untaught_alpha)

    teach_cfg = copy.deepcopy(cfg)
    teach_cfg["teaching"]["epochs"] = int(cfg["teaching"]["overfit_epochs"])
    started = time.time()
    taught = teach_spatiotemporal_dish(teach_cfg, source, pulses, teacher, "overfit50")
    elapsed = time.time() - started
    taught_spikes, taught_fire = _simulate(taught.dish, pulses, 0, cfg)
    taught_alpha, _ = _choose_alpha(
        taught_spikes,
        taught_spikes,
        targets,
        targets,
        np.arange(n_photos),
        np.arange(n_photos),
        cfg,
    )
    taught_fit = _ridge_score(taught_spikes, taught_spikes, targets, targets, taught_alpha)
    readout_pred = taught.readout(torch_from_spikes(taught_spikes, taught.dish)).detach().cpu().numpy()
    readout_fit = float(mean_feature_r(readout_pred, teacher))
    weights_after, coupling_after = taught.dish.export_numpy()
    weight_change = float(np.mean(np.abs(weights_after - weights_before)))
    coupling_change = float(np.mean(np.abs(coupling_after - coupling_before)))
    passed = bool(
        readout_fit >= float(cfg["teaching"]["overfit_pass_r"])
        and taught.epoch_losses[-1] < taught.epoch_losses[0]
        and weight_change > 0.0
        and coupling_change < 1e-8
        and taught_fit > untaught_fit
    )
    return {
        "n_photos": n_photos,
        "photo_indices": chosen.tolist(),
        "untaught_ridge_fit_r": untaught_fit,
        "taught_ridge_fit_r": taught_fit,
        "taught_readout_fit_r": readout_fit,
        "untaught_firing_rate": untaught_fire,
        "taught_firing_rate": taught_fire,
        "epoch_losses": taught.epoch_losses,
        "weight_change_mean_abs": weight_change,
        "coupling_change_mean_abs": coupling_change,
        "seconds": elapsed,
        "passed": passed,
        "pass_r": float(cfg["teaching"]["overfit_pass_r"]),
    }


def torch_from_spikes(spikes, dish):
    import torch

    device = next(dish.parameters()).device
    return torch.from_numpy(np.asarray(spikes, dtype=np.float32)).to(device)


def _full_train_pilot(config, data):
    cfg = _cfg(config, 0)
    val_concepts = _val_concepts(data["train_images"], int(config["distill"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(data["train_images"], val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    scaler = fit_standardizer_on_training(data["train_dino"][fit_idx])
    teacher = scaler.transform(data["train_dino"][fit_idx]).astype(np.float32)

    source = build_network(cfg)
    untaught = build_teachable_dish(cfg, source).to(_device(cfg))
    coupling_before = untaught.coupling().detach().cpu().numpy().copy()
    untaught_train, untaught_fire = _simulate(untaught, data["train_rates"], 0, cfg)
    untaught_alpha, untaught_val = _choose_alpha(
        untaught_train,
        untaught_train,
        data["train_dino"],
        data["train_dino"],
        fit_idx,
        val_idx,
        cfg,
    )

    started = time.time()
    taught = teach_spatiotemporal_dish(
        cfg,
        source,
        data["train_rates"][fit_idx],
        teacher,
        "dino_fit",
    )
    elapsed = time.time() - started
    taught_train, taught_fire = _simulate(taught.dish, data["train_rates"], 0, cfg)
    taught_alpha, taught_val = _choose_alpha(
        taught_train,
        taught_train,
        data["train_dino"],
        data["train_dino"],
        fit_idx,
        val_idx,
        cfg,
    )
    weights_after, coupling_after = taught.dish.export_numpy()
    n_steps = int(cfg["teaching"]["epochs"]) * int(
        np.ceil(fit_idx.shape[0] / float(cfg["teaching"]["batch_size"]))
    )
    return {
        "seed": 0,
        "n_fit_photos": int(fit_idx.shape[0]),
        "n_val_photos": int(val_idx.shape[0]),
        "epochs": int(cfg["teaching"]["epochs"]),
        "train_steps": n_steps,
        "untaught_val_dino_r": untaught_val,
        "taught_val_dino_r": taught_val,
        "untaught_alpha": untaught_alpha,
        "taught_alpha": taught_alpha,
        "untaught_firing_rate": untaught_fire,
        "taught_firing_rate": taught_fire,
        "epoch_losses": taught.epoch_losses,
        "coupling_change_mean_abs": float(np.mean(np.abs(coupling_after - coupling_before))),
        "weight_change_mean_abs": float(
            np.mean(np.abs(weights_after - untaught.weights().detach().cpu().numpy()))
        ),
        "seconds": elapsed,
        "test_photos_scored": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "distill.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    _guard_no_standins(config)
    if args.limit is not None:
        raise RuntimeError("The teaching pilot uses the full photo set, not --limit")

    results_dir = resolve_path(config, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "teaching_paused_after_pilot": True,
        "train_coupling": False,
        "pulse_mode": "amplitude",
        "test_photos_used_only_for_untaught_check": True,
    }

    data = _load_pixel_and_dino(config, include_test=True)
    print("stage 0: untaught teachable dish", flush=True)
    untaught = _untaught_check(config, data)
    summary["untaught_check"] = untaught
    (results_dir / "distill_teach_pilot_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    if not untaught["passed"]:
        summary["stopped_after"] = "untaught_check"
        (results_dir / "distill_teach_pilot_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, indent=2), flush=True)
        raise RuntimeError("Untaught teachable dish did not reproduce the 0.121 to 0.131 band")

    data.pop("test_rates", None)
    data.pop("test_dino", None)
    print("stage 1: 50-photo overfit, seed 0", flush=True)
    overfit = _overfit_pilot(config, data)
    summary["overfit_pilot"] = overfit
    (results_dir / "distill_teach_pilot_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    if not overfit["passed"]:
        summary["stopped_after"] = "overfit_pilot"
        (results_dir / "distill_teach_pilot_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, indent=2), flush=True)
        raise RuntimeError("Teaching could not fit 50 photos closely")

    print("stage 2: full training set, seed 0, validation only", flush=True)
    full = _full_train_pilot(config, data)
    summary["full_train_pilot"] = full
    total_seconds = float(overfit["seconds"] + full["seconds"])
    summary["pilot_train_seconds"] = total_seconds
    summary["modal_a10_usd_per_sec"] = 0.000275
    summary["pilot_train_gpu_cost_usd"] = total_seconds * 0.000275
    summary["stopped_after"] = "full_train_pilot"
    (results_dir / "distill_teach_pilot_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
