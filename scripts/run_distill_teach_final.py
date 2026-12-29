#!/usr/bin/env python3
"""Final teaching check: gradient direction, then match a perturbed dish copy."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data.splits import held_out_concepts_from_training, official_split
from src.data.things_eeg2 import load_things_eeg2
from src.network import build_network
from src.pixel_pulses import cache_thumbnails, fit_pixel_pulse_transform
from src.teaching.torch_dish import build_teachable_dish
from scripts.run_noise_wiring import _val_concepts


def _guard_no_standins(config: dict) -> None:
    if config["dataset"]["name"] != "things-eeg2":
        raise RuntimeError("The final teaching check must use THINGS-EEG2, not a stand-in dataset")
    if config["encoder"]["name"] != "dinov3":
        raise RuntimeError("Photos must stay THINGS-EEG2 DINOv3 photos")


def _noise_off_cfg(base):
    cfg = copy.deepcopy(base)
    cfg["seed"] = 0
    cfg["dish"]["membrane_noise"] = False
    cfg["dish"]["membrane_noise_scale"] = 0.0
    cfg["teaching"] = dict(base["teaching"])
    cfg["teaching"]["train_coupling"] = False
    cfg["teaching"]["device"] = "cpu"
    return cfg


def _spikes(dish, pulses, cfg):
    pads = torch.as_tensor(cfg["stimulus"]["stim_pad_indices"], dtype=torch.long)
    chunks = []
    batch = int(cfg["teaching"]["batch_size"])
    dish.eval()
    with torch.no_grad():
        for start in range(0, pulses.shape[0], batch):
            chunks.append(
                dish.forward_spatiotemporal(
                    pulses[start : start + batch],
                    pads,
                    int(cfg["dish"]["warmup_steps"]),
                    int(cfg["dish"]["frame_steps"]),
                    int(cfg["dish"]["response_steps"]),
                    int(cfg["dish"]["n_bins"]),
                    record_mode="both",
                )
            )
    return torch.cat(chunks, dim=0)


def _mse(pred, target) -> float:
    return float(torch.mean((pred - target) ** 2))


def _perturb_teacher(teacher, scale: float, seed: int) -> None:
    rng = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        weights = teacher.weights().detach()
        mag = weights.abs() * (1.0 + scale * torch.randn(weights.shape, generator=rng))
        mag = mag.clamp_min(1e-4)
        raw = torch.log(torch.expm1(mag))
        teacher.raw_w.copy_(raw)
        teacher.raw_w.requires_grad_(False)
        teacher.raw_coupling.requires_grad_(False)


def _load_pulses(config, n_train: int, n_held: int):
    dataset = load_things_eeg2(config)
    train_images, _ = official_split(dataset)
    cache_dir = resolve_path(config, "cache_dir")
    thumbs = cache_thumbnails(
        cache_dir / config["distill"]["thumb_cache_train"],
        [record.path for record in train_images],
    )
    rates = fit_pixel_pulse_transform(thumbs, config).transform(thumbs)
    val_concepts = _val_concepts(train_images, int(config["distill"]["n_val_concepts"]))
    fit_idx, _ = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    rng = np.random.default_rng(0)
    chosen = rng.choice(fit_idx, size=n_train + n_held, replace=False)
    train_idx = np.sort(chosen[:n_train])
    held_idx = np.sort(chosen[n_train:])
    return (
        torch.from_numpy(rates[train_idx]),
        torch.from_numpy(rates[held_idx]),
        train_idx.tolist(),
        held_idx.tolist(),
    )


def _gradient_step_test(student, train_pulses, target, cfg, step_size: float, n_random: int):
    pads = torch.as_tensor(cfg["stimulus"]["stim_pad_indices"], dtype=torch.long)
    student.train()
    student.zero_grad(set_to_none=True)
    batch = int(cfg["teaching"]["batch_size"])
    n_photos = float(train_pulses.shape[0])
    for start in range(0, train_pulses.shape[0], batch):
        pred = student.forward_spatiotemporal(
            train_pulses[start : start + batch],
            pads,
            int(cfg["dish"]["warmup_steps"]),
            int(cfg["dish"]["frame_steps"]),
            int(cfg["dish"]["response_steps"]),
            int(cfg["dish"]["n_bins"]),
            record_mode="both",
        )
        batch_n = float(pred.shape[0])
        loss = torch.mean((pred - target[start : start + batch]) ** 2) * (batch_n / n_photos)
        loss.backward()
    start_loss = _mse(_spikes(student, train_pulses, cfg), target)
    grad = student.raw_w.grad.detach().clone()
    raw0 = student.raw_w.detach().clone()
    direction = grad / (grad.norm() + 1e-12)
    with torch.no_grad():
        student.raw_w.copy_(raw0 - step_size * direction)
    grad_loss = _mse(_spikes(student, train_pulses, cfg), target)
    random_losses = []
    rng = torch.Generator().manual_seed(1)
    for _ in range(n_random):
        rnd = torch.randn(raw0.shape, generator=rng)
        rnd = rnd / (rnd.norm() + 1e-12)
        with torch.no_grad():
            student.raw_w.copy_(raw0 - step_size * rnd)
        random_losses.append(_mse(_spikes(student, train_pulses, cfg), target))
    with torch.no_grad():
        student.raw_w.copy_(raw0)
    random_deltas = [value - start_loss for value in random_losses]
    grad_delta = grad_loss - start_loss
    n_random_better = int(sum(delta < 0 for delta in random_deltas))
    passed = bool(grad_delta < 0 and grad_delta < float(np.median(random_deltas)))
    return {
        "start_loss": start_loss,
        "grad_step_loss": grad_loss,
        "grad_step_delta": grad_delta,
        "step_size": step_size,
        "grad_norm": float(grad.norm()),
        "random_step_losses": random_losses,
        "random_step_deltas": random_deltas,
        "random_median_delta": float(np.median(random_deltas)),
        "n_random_improved": n_random_better,
        "passed": passed,
    }


def _match_copy(student, train_pulses, held_pulses, train_target, held_target, cfg):
    pads = torch.as_tensor(cfg["stimulus"]["stim_pad_indices"], dtype=torch.long)
    teach = cfg["teaching"]
    optimizer = torch.optim.Adam(
        [student.raw_w],
        lr=float(teach["final_match_lr"]),
        weight_decay=0.0,
    )
    start_held = _mse(_spikes(student, held_pulses, cfg), held_target)
    start_train = _mse(_spikes(student, train_pulses, cfg), train_target)
    losses = []
    batch = int(teach["batch_size"])
    n_epochs = int(teach["final_match_epochs"])
    started = time.time()
    for epoch in range(n_epochs):
        order = torch.randperm(train_pulses.shape[0])
        epoch_loss = 0.0
        n_batches = 0
        student.train()
        for start in range(0, train_pulses.shape[0], batch):
            index = order[start : start + batch]
            pred = student.forward_spatiotemporal(
                train_pulses[index],
                pads,
                int(cfg["dish"]["warmup_steps"]),
                int(cfg["dish"]["frame_steps"]),
                int(cfg["dish"]["response_steps"]),
                int(cfg["dish"]["n_bins"]),
                record_mode="both",
            )
            loss = torch.mean((pred - train_target[index]) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach())
            n_batches += 1
        mean_loss = epoch_loss / max(n_batches, 1)
        losses.append(mean_loss)
        print(f"match epoch {epoch + 1}/{n_epochs} loss {mean_loss:.5f}", flush=True)
    end_train = _mse(_spikes(student, train_pulses, cfg), train_target)
    end_held = _mse(_spikes(student, held_pulses, cfg), held_target)
    held_closed = 0.0 if start_held <= 0 else (start_held - end_held) / start_held
    train_closed = 0.0 if start_train <= 0 else (start_train - end_train) / start_train
    return {
        "start_train_mse": start_train,
        "end_train_mse": end_train,
        "train_gap_closed": train_closed,
        "start_held_mse": start_held,
        "end_held_mse": end_held,
        "held_gap_closed": held_closed,
        "epoch_losses": losses,
        "seconds": time.time() - started,
        "passed": bool(held_closed >= 0.5 and end_held < start_held),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "distill.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    _guard_no_standins(config)
    cfg = _noise_off_cfg(config)
    n_train = int(cfg["teaching"]["final_train_photos"])
    n_held = int(cfg["teaching"]["final_held_photos"])
    train_pulses, held_pulses, train_idx, held_idx = _load_pulses(cfg, n_train, n_held)

    source = build_network(cfg)
    student = build_teachable_dish(cfg, source)
    teacher = build_teachable_dish(cfg, source)
    _perturb_teacher(teacher, float(cfg["teaching"]["final_perturb_scale"]), seed=0)
    weight_gap = float(
        torch.mean(torch.abs(teacher.weights() - student.weights()))
        / torch.mean(torch.abs(student.weights()))
    )
    train_target = _spikes(teacher, train_pulses, cfg)
    held_target = _spikes(teacher, held_pulses, cfg)

    print("test 1: one gradient step", flush=True)
    grad_test = _gradient_step_test(
        student,
        train_pulses,
        train_target,
        cfg,
        float(cfg["teaching"]["final_step_size"]),
        int(cfg["teaching"]["final_random_steps"]),
    )
    print(
        f"  start {grad_test['start_loss']:.6f} grad {grad_test['grad_step_loss']:.6f} "
        f"delta {grad_test['grad_step_delta']:+.6f} random median "
        f"{grad_test['random_median_delta']:+.6f}",
        flush=True,
    )

    print("test 2: teach original to match perturbed copy", flush=True)
    match_test = _match_copy(
        student, train_pulses, held_pulses, train_target, held_target, cfg
    )
    print(
        f"  held start {match_test['start_held_mse']:.6f} end {match_test['end_held_mse']:.6f} "
        f"closed {match_test['held_gap_closed']:.3f}",
        flush=True,
    )

    summary = {
        "teaching_paused": True,
        "seed": 0,
        "noise": "off",
        "train_coupling": False,
        "n_train_photos": n_train,
        "n_held_photos": n_held,
        "train_indices": train_idx,
        "held_indices": held_idx,
        "perturb_scale": float(cfg["teaching"]["final_perturb_scale"]),
        "weight_gap_percent": 100.0 * weight_gap,
        "gradient_step": grad_test,
        "match_copy": match_test,
        "both_passed": bool(grad_test["passed"] and match_test["passed"]),
        "gpu_cost_usd": 0.0,
        "device": "cpu",
    }
    results_dir = resolve_path(config, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "distill_teach_final_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
