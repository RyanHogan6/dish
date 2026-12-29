#!/usr/bin/env python3
"""Diagnose distillation teaching on seed 0 with a frozen ridge readout."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch import nn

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
from src.teaching.train import _device, spatiotemporal_spike_features
from scripts.run_noise_wiring import _val_concepts


def _guard_no_standins(config: dict) -> None:
    if config["dataset"]["name"] != "things-eeg2":
        raise RuntimeError("The teaching diagnosis must use THINGS-EEG2, not a stand-in dataset")
    if config["encoder"]["name"] != "dinov3":
        raise RuntimeError("The teaching target must stay DINOv3")
    if config["dish"]["pulse_mode"] != "amplitude":
        raise RuntimeError("The teachable dish must use amplitude pulses")


def _cfg(base, seed, train_coupling: bool):
    cfg = copy.deepcopy(base)
    cfg["seed"] = int(seed)
    cfg["teaching"] = dict(base["teaching"])
    cfg["teaching"]["train_coupling"] = bool(train_coupling)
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
        record_mode="both",
    )


def _simulate(dish, pulses, seed, cfg):
    spikes = spatiotemporal_spike_features(dish, pulses, seed=seed, **_feat_kwargs(cfg))
    return spikes, float(np.mean(spikes))


def _choose_alpha(train_x, val_x, train_y, val_y, config):
    best_alpha = float(config["ridge"]["alpha"])
    best = -1e9
    for alpha in config["ridge"]["alpha_grid"]:
        model = Ridge(alpha=float(alpha), fit_intercept=True, random_state=int(config["seed"]))
        model.fit(train_x, train_y)
        score = mean_feature_r(model.predict(val_x), val_y)
        if score > best:
            best = score
            best_alpha = float(alpha)
    return best_alpha, best


def _ridge_mse(model, inputs, targets):
    pred = model.predict(inputs)
    return float(np.mean((pred - targets) ** 2))


def _percent_change(before: np.ndarray, after: np.ndarray) -> float:
    denom = float(np.mean(np.abs(before)))
    if denom <= 0:
        return 0.0
    return 100.0 * float(np.mean(np.abs(after - before))) / denom


def _copy_ridge_to_readout(model: Ridge, n_features: int, n_targets: int, device) -> nn.Linear:
    readout = nn.Linear(n_features, n_targets).to(device)
    with torch.no_grad():
        readout.weight.copy_(torch.from_numpy(np.asarray(model.coef_, dtype=np.float32)))
        readout.bias.copy_(torch.from_numpy(np.asarray(model.intercept_, dtype=np.float32)))
    for param in readout.parameters():
        param.requires_grad_(False)
    readout.eval()
    return readout


def _readout_mse(readout, spikes, targets, device) -> float:
    tensor = torch.from_numpy(np.asarray(spikes, dtype=np.float32)).to(device)
    target = torch.from_numpy(np.asarray(targets, dtype=np.float32)).to(device)
    with torch.no_grad():
        pred = readout(tensor)
        return float(torch.mean((pred - target) ** 2).cpu())


def _clone_dish(config, source, device):
    dish = build_teachable_dish(config, source).to(device)
    return dish


def _train_frozen_readout(
    dish,
    readout,
    pulses,
    targets,
    config,
    lr: float,
    teacher_name: str,
):
    device = next(dish.parameters()).device
    teach = config["teaching"]
    dish_cfg = config["dish"]
    stim_cfg = config["stimulus"]
    seed = int(config["seed"])
    params = [param for param in dish.parameters() if param.requires_grad]
    optimizer = torch.optim.Adam(
        params,
        lr=float(lr),
        weight_decay=float(teach["weight_decay"]),
    )
    pulse_t = torch.from_numpy(np.asarray(pulses, dtype=np.float32))
    target_t = torch.from_numpy(np.asarray(targets, dtype=np.float32))
    pads = torch.as_tensor(stim_cfg["stim_pad_indices"], device=device, dtype=torch.long)
    batch_size = int(teach["batch_size"])
    n_epochs = int(teach["diagnose_epochs"])
    losses: list[float] = []
    last_weight_grad = 0.0
    last_coupling_grad = 0.0
    started = time.time()
    for epoch in range(n_epochs):
        order = torch.randperm(pulse_t.shape[0])
        epoch_loss = 0.0
        n_batches = 0
        weight_grads = []
        coupling_grads = []
        dish.train()
        for start in range(0, pulse_t.shape[0], batch_size):
            index = order[start : start + batch_size]
            generator = torch.Generator(device=device)
            generator.manual_seed(seed + epoch * 1009 + start)
            spikes = dish.forward_spatiotemporal(
                pulse_t[index].to(device),
                pads,
                int(dish_cfg["warmup_steps"]),
                int(dish_cfg["frame_steps"]),
                int(dish_cfg["response_steps"]),
                int(dish_cfg["n_bins"]),
                record_mode="both",
                generator=generator,
            )
            pred = readout(spikes)
            loss = torch.mean((pred - target_t[index].to(device)) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if dish.raw_w.grad is not None:
                weight_grads.append(float(dish.raw_w.grad.detach().abs().mean().cpu()))
            if dish.raw_coupling.grad is not None:
                coupling_grads.append(float(dish.raw_coupling.grad.detach().abs().mean().cpu()))
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            n_batches += 1
        mean_loss = epoch_loss / max(n_batches, 1)
        losses.append(mean_loss)
        last_weight_grad = float(np.mean(weight_grads)) if weight_grads else 0.0
        last_coupling_grad = float(np.mean(coupling_grads)) if coupling_grads else 0.0
        print(
            f"teach {teacher_name} epoch {epoch + 1}/{n_epochs} loss {mean_loss:.5f}",
            flush=True,
        )
    dish.eval()
    return {
        "epoch_losses": losses,
        "final_train_loss": losses[-1],
        "weight_grad_mean_abs": last_weight_grad,
        "coupling_grad_mean_abs": last_coupling_grad,
        "seconds": time.time() - started,
        "train_steps": n_epochs * int(np.ceil(pulses.shape[0] / float(batch_size))),
    }


def _eval_condition(dish, train_pulses, val_pulses, train_dino, val_dino, seed, cfg, config):
    train_spikes, firing = _simulate(dish, train_pulses, seed, cfg)
    val_spikes, _ = _simulate(dish, val_pulses, seed + 17, cfg)
    alpha, val_r = _choose_alpha(train_spikes, val_spikes, train_dino, val_dino, config)
    return {
        "val_dino_r": val_r,
        "alpha": alpha,
        "firing_rate": firing,
        "train_spikes": train_spikes,
        "val_spikes": val_spikes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "distill.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    _guard_no_standins(config)
    if args.limit is not None:
        raise RuntimeError("The teaching diagnosis uses the planned photo counts, not --limit")

    started = time.time()
    cost_cap = float(config["teaching"]["gpu_cost_cap_usd"])
    usd_per_sec = float(config["teaching"]["a10_usd_per_sec"])

    def _check_budget():
        spent = (time.time() - started) * usd_per_sec
        if spent > cost_cap:
            raise RuntimeError(f"GPU cost cap ${cost_cap:.2f} reached at ${spent:.2f}")

    dataset = load_things_eeg2(config)
    train_images, _ = official_split(dataset)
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

    val_concepts = _val_concepts(train_images, int(config["distill"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    rng = np.random.default_rng(0)
    n_photos = int(config["teaching"]["diagnose_photos"])
    chosen = np.sort(rng.choice(fit_idx, size=n_photos, replace=False))
    train_pulses = train_rates[chosen]
    val_pulses = train_rates[val_idx]
    train_y = train_dino[chosen]
    val_y = train_dino[val_idx]
    scaler = fit_standardizer_on_training(train_y)
    train_y_std = scaler.transform(train_y).astype(np.float32)
    guess_mse = float(np.mean(train_y_std ** 2))

    cfg0 = _cfg(config, 0, train_coupling=False)
    device = _device(cfg0)
    source = build_network(cfg0)
    untaught = _clone_dish(cfg0, source, device)
    print("simulate untaught dish on 2000 train and validation photos", flush=True)
    train_spikes, untaught_fire = _simulate(untaught, train_pulses, 0, cfg0)
    val_spikes, _ = _simulate(untaught, val_pulses, 17, cfg0)
    _check_budget()

    alpha, untaught_val = _choose_alpha(train_spikes, val_spikes, train_y, val_y, config)
    ridge = Ridge(alpha=float(alpha), fit_intercept=True, random_state=0)
    ridge.fit(train_spikes, train_y_std)
    ridge_train_mse = _ridge_mse(ridge, train_spikes, train_y_std)
    readout = _copy_ridge_to_readout(ridge, train_spikes.shape[1], train_y_std.shape[1], device)
    frozen_train_mse = _readout_mse(readout, train_spikes, train_y_std, device)
    print(
        f"guess mse {guess_mse:.5f} ridge mse {ridge_train_mse:.5f} "
        f"frozen readout mse {frozen_train_mse:.5f} untaught val {untaught_val:.4f}",
        flush=True,
    )

    weights0, coupling0 = untaught.export_numpy()
    results_dir = resolve_path(config, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = results_dir / "distill_teach_diagnose_checkpoint.json"
    conditions = [
        {
            "name": "no_training",
            "train_coupling": False,
            "lr": None,
            "val_dino_r": untaught_val,
            "alpha": alpha,
            "firing_rate": untaught_fire,
            "start_train_loss": frozen_train_mse,
            "final_train_loss": frozen_train_mse,
            "weight_grad_mean_abs": 0.0,
            "coupling_grad_mean_abs": 0.0,
            "weight_change_percent": 0.0,
            "coupling_change_percent": 0.0,
            "seconds": 0.0,
            "train_steps": 0,
            "epoch_losses": [],
        }
    ]
    done = {"no_training"}
    if checkpoint_path.exists():
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if int(saved.get("n_train_photos", -1)) == n_photos:
            for row in saved.get("conditions", []):
                if row["name"] not in done:
                    conditions.append(row)
                    done.add(row["name"])
            print(f"resumed {len(done)} conditions from checkpoint", flush=True)

    def _write_checkpoint():
        checkpoint_path.write_text(
            json.dumps(
                {
                    "n_train_photos": n_photos,
                    "conditions": conditions,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    _write_checkpoint()

    for train_coupling, family in ((False, "cells_only"), (True, "cells_and_electrodes")):
        for lr in config["teaching"]["diagnose_lrs"]:
            _check_budget()
            name = f"{family}_lr_{lr}"
            if name in done:
                print(f"skip completed {name}", flush=True)
                continue
            print(f"condition {name}", flush=True)
            cfg = _cfg(config, 0, train_coupling=train_coupling)
            dish = _clone_dish(cfg, source, device)
            trained = _train_frozen_readout(
                dish, readout, train_pulses, train_y_std, cfg, float(lr), name
            )
            scored = _eval_condition(
                dish, train_pulses, val_pulses, train_y, val_y, 0, cfg, config
            )
            weights1, coupling1 = dish.export_numpy()
            row = {
                "name": name,
                "family": family,
                "train_coupling": train_coupling,
                "lr": float(lr),
                "val_dino_r": scored["val_dino_r"],
                "alpha": scored["alpha"],
                "firing_rate": scored["firing_rate"],
                "start_train_loss": frozen_train_mse,
                "final_train_loss": trained["final_train_loss"],
                "weight_grad_mean_abs": trained["weight_grad_mean_abs"],
                "coupling_grad_mean_abs": trained["coupling_grad_mean_abs"],
                "weight_change_percent": _percent_change(weights0, weights1),
                "coupling_change_percent": _percent_change(coupling0, coupling1),
                "seconds": trained["seconds"],
                "train_steps": trained["train_steps"],
                "epoch_losses": trained["epoch_losses"],
            }
            conditions.append(row)
            done.add(name)
            _write_checkpoint()
            print(
                f"  val {row['val_dino_r']:.4f} loss {row['final_train_loss']:.4f} "
                f"fire {row['firing_rate']:.3f} dW {row['weight_change_percent']:.3f}%",
                flush=True,
            )

    elapsed = time.time() - started
    summary = {
        "teaching_paused": True,
        "seed": 0,
        "n_train_photos": n_photos,
        "n_val_photos": int(val_idx.shape[0]),
        "test_photos_scored": False,
        "target_scaling": "train-only standardize DINOv3 codes to mean 0 variance 1",
        "guess_average_mse": guess_mse,
        "previous_pilot_final_loss": 1.6439417357608483,
        "previous_pilot_worse_than_guess": True,
        "ridge_alpha": alpha,
        "ridge_train_mse": ridge_train_mse,
        "frozen_readout_train_mse": frozen_train_mse,
        "start_loss_matches_ridge": bool(abs(frozen_train_mse - ridge_train_mse) < 1e-5),
        "feature_scaling": "raw spike counts, same as the ridge readout",
        "readout_frozen": True,
        "epochs": int(config["teaching"]["diagnose_epochs"]),
        "conditions": conditions,
        "seconds": elapsed,
        "modal_a10_usd_per_sec": usd_per_sec,
        "gpu_cost_usd": elapsed * usd_per_sec,
        "gpu_cost_cap_usd": cost_cap,
    }
    (results_dir / "distill_teach_diagnose_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
