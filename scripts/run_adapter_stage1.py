#!/usr/bin/env python3
"""Stage 1: train a smooth stand-in for the frozen dish. No test photos."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adapter import (
    DishStandIn,
    alter_pulses,
    blend_pulses,
    center_features,
    random_pulses,
    standin_loss,
)
from src.config import load_config, resolve_path
from src.data.splits import held_out_concepts_from_training, official_split
from src.data.things_eeg2 import load_things_eeg2
from src.metrics import mean_feature_r
from src.network import build_network
from src.spatiotemporal import fit_site_pulse_transform, flatten_binned_spikes
from scripts.run_noise_wiring import _val_concepts


def _guard_no_standins(config: dict) -> None:
    if config["dataset"]["name"] != "things-eeg2":
        raise RuntimeError("The adapter experiment must use THINGS-EEG2, not a stand-in dataset")
    if config["encoder"]["name"] != "dinov3":
        raise RuntimeError("The adapter input must stay DINOv3")
    if config["dish"]["pulse_mode"] != "amplitude":
        raise RuntimeError("The frozen dish must use amplitude pulses")


def _dish_cfg(base):
    cfg = copy.deepcopy(base)
    cfg["seed"] = int(base["adapter"]["seed"])
    cfg["dish"]["pulse_mode"] = "amplitude"
    cfg["dish"]["pulse_amplitude"] = 36.0
    cfg["dish"]["stagger_steps"] = 0
    cfg["dish"]["max_rate_hz"] = 80
    cfg["dish"]["recurrent"] = True
    cfg["dish"]["membrane_noise"] = True
    cfg["dish"]["membrane_noise_scale"] = 1.0
    return cfg


def _simulate_once(cfg, pulses) -> np.ndarray:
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
    print(f"  firing {float(binned.mean()):.3f} patterns {pulses.shape[0]}", flush=True)
    return flatten_binned_spikes(binned)


def _simulate_repeats(cfg, pulses, n_repeats: int) -> np.ndarray:
    stacked = [_simulate_once(cfg, pulses) for _ in range(n_repeats)]
    return np.stack(stacked, axis=0)


def _centered_feature_corr(pred: np.ndarray, actual: np.ndarray) -> float:
    return float(mean_feature_r(center_features(pred), center_features(actual)))


def _score_group(pred_mean, repeats) -> dict:
    half = repeats.shape[0] // 2
    half_a = repeats[:half].mean(axis=0)
    half_b = repeats[half:].mean(axis=0)
    full = repeats.mean(axis=0)
    agreement = _centered_feature_corr(half_a, half_b)
    standin = _centered_feature_corr(pred_mean, full)
    fraction = 0.0 if agreement <= 0 else standin / agreement
    return {
        "n_patterns": int(full.shape[0]),
        "dish_self_agreement": agreement,
        "standin_corr": standin,
        "standin_over_agreement": fraction,
        "pass_fraction": 0.80,
        "passed": bool(standin >= 0.80 * agreement and agreement > 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "adapter.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    _guard_no_standins(config)
    if args.limit is not None:
        raise RuntimeError("Stage 1 uses the planned photo split, not --limit")

    started = time.time()
    cfg = _dish_cfg(config)
    dataset = load_things_eeg2(config)
    train_images, _ = official_split(dataset)
    cache_dir = resolve_path(config, "cache_dir")
    train_maps = np.load(cache_dir / f"train_{config['encoder']['cache_filename']}")
    pulse_transform = fit_site_pulse_transform(train_maps, config)
    train_rates = pulse_transform.transform(train_maps)

    val_concepts = _val_concepts(train_images, int(config["adapter"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)

    alter_std = float(config["adapter"]["alter_noise_std"])
    fit_pca = train_rates[fit_idx]
    n_frames = int(config["stimulus"]["n_frames"])
    n_sites = int(config["stimulus"]["n_sites"])
    train_parts = {
        "pca": fit_pca,
        "small_change": alter_pulses(fit_pca, alter_std, seed=1),
        "blend": blend_pulses(fit_pca, seed=2),
        "random": random_pulses(
            int(config["adapter"]["n_random_train"]), n_frames, n_sites, seed=3
        ),
    }
    train_pulses = np.concatenate(list(train_parts.values()), axis=0)
    val_pca = train_rates[val_idx]
    val_altered = np.concatenate(
        [
            alter_pulses(val_pca, alter_std, seed=4),
            blend_pulses(val_pca, seed=5),
            random_pulses(val_pca.shape[0], n_frames, n_sites, seed=6),
        ],
        axis=0,
    )

    print("record training dish responses once per pattern", flush=True)
    train_spikes = _simulate_once(cfg, train_pulses)
    print("record validation PCA responses", flush=True)
    val_pca_repeats = _simulate_repeats(
        cfg, val_pca, int(config["adapter"]["heldout_repeats"])
    )
    print("record validation altered responses", flush=True)
    val_alt_repeats = _simulate_repeats(
        cfg, val_altered, int(config["adapter"]["heldout_repeats"])
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DishStandIn(
        train_pulses.shape[1] * train_pulses.shape[2],
        train_spikes.shape[1],
        int(config["adapter"]["standin_hidden"]),
        int(config["adapter"]["standin_depth"]),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["adapter"]["standin_lr"]))
    train_x = torch.from_numpy(train_pulses.reshape(train_pulses.shape[0], -1))
    loader = DataLoader(
        TensorDataset(train_x, torch.from_numpy(train_spikes)),
        batch_size=int(config["adapter"]["standin_batch_size"]),
        shuffle=True,
    )
    losses = []
    for epoch in range(int(config["adapter"]["standin_epochs"])):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for batch_x, batch_y in loader:
            pred_mean, pred_logvar = model(batch_x.to(device))
            loss = standin_loss(pred_mean, pred_logvar, batch_y.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            n_batches += 1
        mean_loss = epoch_loss / max(n_batches, 1)
        losses.append(mean_loss)
        print(f"standin epoch {epoch + 1} loss {mean_loss:.5f}", flush=True)

    model.eval()

    def _predict(pulses):
        tensor = torch.from_numpy(pulses.reshape(pulses.shape[0], -1)).to(device)
        with torch.no_grad():
            mean, logvar = model(tensor)
        return mean.cpu().numpy(), np.exp(logvar.cpu().numpy())

    pca_pred, pca_var = _predict(val_pca)
    alt_pred, alt_var = _predict(val_altered)
    pca_score = _score_group(pca_pred, val_pca_repeats)
    alt_score = _score_group(alt_pred, val_alt_repeats)
    pass_fraction = float(config["adapter"]["standin_pass_fraction"])
    pca_score["pass_fraction"] = pass_fraction
    alt_score["pass_fraction"] = pass_fraction
    pca_score["passed"] = bool(
        pca_score["standin_corr"] >= pass_fraction * pca_score["dish_self_agreement"]
        and pca_score["dish_self_agreement"] > 0
    )
    alt_score["passed"] = bool(
        alt_score["standin_corr"] >= pass_fraction * alt_score["dish_self_agreement"]
        and alt_score["dish_self_agreement"] > 0
    )
    passed = bool(pca_score["passed"] and alt_score["passed"])

    results_dir = resolve_path(config, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "n_in": int(train_x.shape[1]),
            "n_out": int(train_spikes.shape[1]),
            "hidden": int(config["adapter"]["standin_hidden"]),
            "depth": int(config["adapter"]["standin_depth"]),
        },
        results_dir / "adapter_standin.pt",
    )
    np.savez_compressed(
        results_dir / "adapter_stage1_responses.npz",
        train_pulses=train_pulses.reshape(train_pulses.shape[0], -1),
        train_spikes=train_spikes,
        val_pca_repeats=val_pca_repeats,
        val_alt_repeats=val_alt_repeats,
    )
    elapsed = time.time() - started
    summary = {
        "stage": 1,
        "stopped_after": "stage1",
        "seed": int(config["adapter"]["seed"]),
        "test_photos_scored": False,
        "train_repeats": 1,
        "heldout_repeats": int(config["adapter"]["heldout_repeats"]),
        "n_train_patterns": int(train_pulses.shape[0]),
        "n_train_by_kind": {name: int(values.shape[0]) for name, values in train_parts.items()},
        "n_val_pca_patterns": int(val_pca.shape[0]),
        "n_val_altered_patterns": int(val_altered.shape[0]),
        "correlation": "feature-wise Pearson after subtracting each feature's average response",
        "validation_pca": pca_score,
        "validation_altered": alt_score,
        "passed": passed,
        "epoch_losses": losses,
        "seconds": elapsed,
        "modal_a10_usd_per_sec": float(config["adapter"]["a10_usd_per_sec"]),
        "gpu_cost_usd": elapsed * float(config["adapter"]["a10_usd_per_sec"]),
        "stage2_notes": {
            "noise": "use recorded dish residual variation, not independent noise per feature",
            "baseline": "rerun PCA on the same photos as every other method",
        },
    }
    (results_dir / "adapter_stage1_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
