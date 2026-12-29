#!/usr/bin/env python3
"""Stage 2: train pulse adapters on wiring 0 and score validation photos only."""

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
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adapter import (
    DishStandIn,
    LinearPulseAdapter,
    TwoLayerPulseAdapter,
    center_features,
    maps_to_sites,
    pca_adapter_from_transform,
)
from src.config import load_config, resolve_path
from src.data.splits import held_out_concepts_from_training, official_split
from src.data.things_eeg2 import load_things_eeg2
from src.metrics import mean_feature_r
from src.network import build_network
from src.spatiotemporal import fit_dino_code_transform, fit_site_pulse_transform
from scripts.run_noise_wiring import _fit_alpha, _score_with_alpha, _val_concepts


def _centered_corr(pred: np.ndarray, actual: np.ndarray) -> float:
    return float(mean_feature_r(center_features(pred), center_features(actual)))


def _ceiling(half_corr: float) -> float:
    return float(math.sqrt(max(0.0, 2.0 * half_corr / (1.0 + half_corr))))


def _dish_cfg(base, noise_seed: int):
    cfg = copy.deepcopy(base)
    cfg["seed"] = 0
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
    return binned.reshape(binned.shape[0], -1).astype(np.float32), float(binned.mean())


def _load_standin(path: Path, device: torch.device) -> DishStandIn:
    payload = torch.load(path, map_location=device)
    model = DishStandIn(
        int(payload["n_in"]),
        int(payload["n_out"]),
        int(payload["hidden"]),
        int(payload["depth"]),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def _adapter_pulses(adapter, sites, device) -> np.ndarray:
    adapter.eval()
    chunks = []
    tensor = torch.from_numpy(sites)
    with torch.no_grad():
        for start in range(0, tensor.shape[0], 256):
            pulses = adapter(tensor[start : start + 256].to(device))
            chunks.append(pulses.cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def _train_adapter(
    adapter,
    sites,
    targets,
    device,
    epochs,
    lr,
    batch_size,
    standin=None,
    readout_weight=None,
    readout_bias=None,
    residuals=None,
    dish_free=False,
):
    adapter.train()
    optimizer = torch.optim.Adam(adapter.parameters(), lr=lr)
    site_t = torch.from_numpy(sites)
    target_t = torch.from_numpy(targets.astype(np.float32))
    pulse_head = None
    if dish_free:
        pulse_head = nn.Linear(sites.shape[1] * 8, targets.shape[1]).to(device)
        optimizer = torch.optim.Adam(
            list(adapter.parameters()) + list(pulse_head.parameters()), lr=lr
        )
    for epoch in range(epochs):
        order = torch.randperm(site_t.shape[0])
        total = 0.0
        n_batches = 0
        for start in range(0, site_t.shape[0], batch_size):
            index = order[start : start + batch_size]
            pulses = adapter(site_t[index].to(device))
            flat = pulses.reshape(pulses.shape[0], -1)
            if dish_free:
                pred = pulse_head(flat)
            else:
                mean, _ = standin(flat)
                if residuals is not None:
                    pick = torch.randint(0, residuals.shape[0], (mean.shape[0],), device=device)
                    mean = mean + residuals[pick]
                pred = mean @ readout_weight.T + readout_bias
            loss = torch.mean((pred - target_t[index].to(device)) ** 2)
            loss = loss + 0.01 * torch.mean((mean.mean() - 2.0) ** 2) if not dish_free else loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu())
            n_batches += 1
        print(f"  epoch {epoch + 1}/{epochs} loss {total / max(n_batches, 1):.5f}", flush=True)
    adapter.eval()
    return adapter


def _score_pulses(train_pulses, val_pulses, train_dino, val_dino, fit_idx, val_idx, config, noise_seeds):
    rows = []
    for noise_seed in noise_seeds:
        cfg = _dish_cfg(config, int(noise_seed))
        train_spikes, _ = _simulate(cfg, train_pulses)
        val_spikes, firing = _simulate(cfg, val_pulses)
        alpha, _ = _fit_alpha(
            train_spikes, train_dino, val_spikes, val_dino, cfg
        )
        score = _score_with_alpha(
            train_spikes, train_dino, val_spikes, val_dino, alpha, cfg
        )
        rows.append(
            {
                "noise_seed": int(noise_seed),
                "val_dino_r": float(score),
                "firing_rate": float(firing),
                "alpha": float(alpha),
            }
        )
        print(f"    noise {noise_seed} val {score:.4f} fire {firing:.3f}", flush=True)
    return {
        "seeds": rows,
        "mean_val_dino_r": float(np.mean([row["val_dino_r"] for row in rows])),
        "mean_firing_rate": float(np.mean([row["firing_rate"] for row in rows])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "adapter.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.limit is not None:
        raise RuntimeError("Stage 2 uses the planned photo split, not --limit")
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = load_things_eeg2(config)
    train_images, _ = official_split(dataset)
    cache_dir = resolve_path(config, "cache_dir")
    train_maps = np.load(cache_dir / f"train_{config['encoder']['cache_filename']}")
    pulse_transform = fit_site_pulse_transform(train_maps, config)
    dino_transform = fit_dino_code_transform(train_maps, config)
    train_dino = dino_transform.transform(train_maps)
    sites = maps_to_sites(train_maps, int(config["stimulus"]["n_sites"]))
    val_concepts = _val_concepts(train_images, int(config["adapter"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)

    results_dir = resolve_path(config, "results_dir")
    repeats = np.load(results_dir / "adapter_independent_repeats.npz")
    pca_repeats = repeats["val_pca_repeats"]
    standin = _load_standin(results_dir / "adapter_standin.pt", device)

    print("recompute centered readout match", flush=True)
    cfg = _dish_cfg(config, 7)
    train_spikes, _ = _simulate(cfg, pulse_transform.transform(train_maps)[fit_idx])
    readout = Ridge(alpha=10000.0, fit_intercept=True, random_state=0)
    readout.fit(train_spikes, train_dino[fit_idx])
    val_pca_rates = pulse_transform.transform(train_maps)[val_idx]
    with torch.no_grad():
        pred_mean, _ = standin(
            torch.from_numpy(val_pca_rates.reshape(val_pca_rates.shape[0], -1)).to(device)
        )
    pred_mean = pred_mean.cpu().numpy()
    avg = pca_repeats.mean(axis=0)
    half = pca_repeats.shape[0] // 2
    read_half = _centered_corr(
        readout.predict(pca_repeats[:half].mean(0)),
        readout.predict(pca_repeats[half:].mean(0)),
    )
    read_ceiling = _ceiling(read_half)
    read_standin = _centered_corr(readout.predict(pred_mean), readout.predict(avg))
    uncentered = float(
        mean_feature_r(readout.predict(pred_mean), readout.predict(avg))
    )
    confirm = {
        "centered_across_photos": True,
        "uncentered_readout_corr": uncentered,
        "centered_readout_corr": read_standin,
        "ceiling": read_ceiling,
        "pass_mark": 0.80 * read_ceiling,
        "passed": bool(read_standin >= 0.80 * read_ceiling),
    }
    print(json.dumps(confirm, indent=2), flush=True)
    if not confirm["passed"]:
        summary = {
            "stopped_after": "readout_confirm",
            "readout_confirm": confirm,
            "test_photos_scored": False,
        }
        (results_dir / "adapter_stage2_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, indent=2), flush=True)
        return

    residuals = pca_repeats - pca_repeats.mean(axis=0, keepdims=True)
    residual_t = torch.from_numpy(residuals.reshape(-1, residuals.shape[-1]).astype(np.float32)).to(device)
    weight = torch.from_numpy(readout.coef_.astype(np.float32)).to(device)
    bias = torch.from_numpy(np.asarray(readout.intercept_, dtype=np.float32)).to(device)

    linear = pca_adapter_from_transform(pulse_transform).to(device)
    start_pulses = _adapter_pulses(linear, sites[fit_idx[:8]], device)
    pca_pulses = pulse_transform.transform(train_maps)
    max_start_gap = float(np.max(np.abs(start_pulses - pca_pulses[fit_idx[:8]])))
    print(f"linear adapter start gap vs PCA {max_start_gap:.6f}", flush=True)

    print("train linear adapter through stand-in", flush=True)
    linear = _train_adapter(
        linear,
        sites[fit_idx],
        train_dino[fit_idx],
        device,
        int(config["adapter"]["stage2_epochs"]),
        float(config["adapter"]["stage2_lr"]),
        int(config["adapter"]["stage2_batch_size"]),
        standin=standin,
        readout_weight=weight,
        readout_bias=bias,
        residuals=residual_t,
    )
    print("train linear adapter without dish", flush=True)
    linear_nodish = pca_adapter_from_transform(pulse_transform).to(device)
    linear_nodish = _train_adapter(
        linear_nodish,
        sites[fit_idx],
        train_dino[fit_idx],
        device,
        int(config["adapter"]["stage2_epochs"]),
        float(config["adapter"]["stage2_lr"]),
        int(config["adapter"]["stage2_batch_size"]),
        dish_free=True,
    )
    print("train two-layer adapter through stand-in", flush=True)
    two = TwoLayerPulseAdapter(
        sites.shape[2], int(config["stimulus"]["n_frames"]), int(config["adapter"]["stage2_hidden"])
    ).to(device)
    two = _train_adapter(
        two,
        sites[fit_idx],
        train_dino[fit_idx],
        device,
        int(config["adapter"]["stage2_epochs"]),
        float(config["adapter"]["stage2_lr"]),
        int(config["adapter"]["stage2_batch_size"]),
        standin=standin,
        readout_weight=weight,
        readout_bias=bias,
        residuals=residual_t,
    )
    print("train two-layer adapter without dish", flush=True)
    two_nodish = TwoLayerPulseAdapter(
        sites.shape[2], int(config["stimulus"]["n_frames"]), int(config["adapter"]["stage2_hidden"])
    ).to(device)
    two_nodish = _train_adapter(
        two_nodish,
        sites[fit_idx],
        train_dino[fit_idx],
        device,
        int(config["adapter"]["stage2_epochs"]),
        float(config["adapter"]["stage2_lr"]),
        int(config["adapter"]["stage2_batch_size"]),
        dish_free=True,
    )

    rng = np.random.default_rng(0)
    rand_w = rng.normal(size=(sites.shape[2], int(config["stimulus"]["n_frames"]))).astype(np.float32)
    raw_rand = sites.reshape(-1, sites.shape[2]) @ rand_w
    raw_rand = raw_rand.reshape(sites.shape[0], sites.shape[1], -1)
    flat_rand = raw_rand.reshape(sites.shape[0], -1)
    lo = flat_rand[fit_idx].min(axis=0)
    hi = flat_rand[fit_idx].max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    rand_pulses = np.clip((flat_rand - lo) / span, 0.0, 1.0).reshape(
        sites.shape[0], int(config["stimulus"]["n_frames"]), sites.shape[1]
    ).astype(np.float32)

    methods = {
        "pca": pca_pulses,
        "random_projection": rand_pulses,
        "linear_dish": _adapter_pulses(linear, sites, device),
        "linear_no_dish": _adapter_pulses(linear_nodish, sites, device),
        "two_layer_dish": _adapter_pulses(two, sites, device),
        "two_layer_no_dish": _adapter_pulses(two_nodish, sites, device),
    }
    noise_seeds = [int(v) for v in config["adapter"]["audit_noise_seeds"]]
    scores = {}
    for name, pulses in methods.items():
        print(f"score {name} on the dish", flush=True)
        pulse_min = float(pulses.min())
        pulse_max = float(pulses.max())
        scores[name] = _score_pulses(
            pulses[fit_idx],
            pulses[val_idx],
            train_dino[fit_idx],
            train_dino[val_idx],
            fit_idx,
            val_idx,
            config,
            noise_seeds,
        )
        scores[name]["pulse_min"] = pulse_min
        scores[name]["pulse_max"] = pulse_max
        scores[name]["n_pulses"] = int(pulses.shape[1] * pulses.shape[2])

    elapsed = time.time() - started
    summary = {
        "stage": 2,
        "stopped_after": "stage2",
        "wiring_seed": 0,
        "test_photos_scored": False,
        "readout_confirm": confirm,
        "linear_start_gap_vs_pca": max_start_gap,
        "noise_seeds": noise_seeds,
        "scores": scores,
        "seconds": elapsed,
        "gpu_cost_usd": elapsed * float(config["adapter"]["a10_usd_per_sec"]),
    }
    (results_dir / "adapter_stage2_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
