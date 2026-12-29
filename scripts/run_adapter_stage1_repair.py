#!/usr/bin/env python3
"""Repair Stage 1: copy the picture-carrying spike patterns, not every count."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adapter import DishStandIn, center_features, standin_loss
from src.config import load_config, resolve_path
from src.data.splits import held_out_concepts_from_training, official_split
from src.data.things_eeg2 import load_things_eeg2
from src.metrics import mean_feature_r
from src.spatiotemporal import fit_dino_code_transform
from scripts.run_noise_wiring import _val_concepts


def _centered_corr(pred: np.ndarray, actual: np.ndarray) -> float:
    return float(mean_feature_r(center_features(pred), center_features(actual)))


def _repeat_ceiling(half_corr: float) -> float:
    if half_corr <= -1.0:
        return 0.0
    return float(math.sqrt(max(0.0, 2.0 * half_corr / (1.0 + half_corr))))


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
    return model


def _predict_mean(model: DishStandIn, pulses: np.ndarray, device: torch.device) -> np.ndarray:
    tensor = torch.from_numpy(np.asarray(pulses, dtype=np.float32)).to(device)
    with torch.no_grad():
        mean, _ = model(tensor)
    return mean.cpu().numpy()


def _train_standin(
    pulses: np.ndarray,
    targets: np.ndarray,
    hidden: int,
    depth: int,
    epochs: int,
    lr: float,
    batch_size: int,
    device: torch.device,
    hetero: bool,
) -> DishStandIn:
    model = DishStandIn(pulses.shape[1], targets.shape[1], hidden, depth).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(pulses.astype(np.float32)),
            torch.from_numpy(targets.astype(np.float32)),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for batch_x, batch_y in loader:
            pred_mean, pred_logvar = model(batch_x.to(device))
            if hetero:
                loss = standin_loss(pred_mean, pred_logvar, batch_y.to(device))
            else:
                loss = torch.mean((pred_mean - batch_y.to(device)) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            n_batches += 1
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"  epoch {epoch + 1}/{epochs} loss {epoch_loss / max(n_batches, 1):.5f}",
                flush=True,
            )
    model.eval()
    return model


def _choose_alpha(train_x, val_x, train_y, val_y, config) -> float:
    best_alpha = float(config["ridge"]["alpha"])
    best = -1e9
    for alpha in config["ridge"]["alpha_grid"]:
        model = Ridge(alpha=float(alpha), fit_intercept=True, random_state=0)
        model.fit(train_x, train_y)
        score = mean_feature_r(model.predict(val_x), val_y)
        if score > best:
            best = score
            best_alpha = float(alpha)
    return best_alpha


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "adapter.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    started = time.time()
    results_dir = resolve_path(config, "results_dir")
    recordings = np.load(results_dir / "adapter_stage1_responses.npz")
    train_pulses = recordings["train_pulses"]
    train_spikes = recordings["train_spikes"]
    val_pca_repeats = recordings["val_pca_repeats"]
    val_alt_repeats = recordings["val_alt_repeats"]
    val_pca_avg = val_pca_repeats.mean(axis=0)
    val_alt_avg = val_alt_repeats.mean(axis=0)

    dataset = load_things_eeg2(config)
    train_images, _ = official_split(dataset)
    cache_dir = resolve_path(config, "cache_dir")
    train_maps = np.load(cache_dir / f"train_{config['encoder']['cache_filename']}")
    dino = fit_dino_code_transform(train_maps, config).transform(train_maps)
    val_concepts = _val_concepts(train_images, int(config["adapter"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    n_fit = fit_idx.shape[0]
    train_pca_pulses = train_pulses[:n_fit]
    train_pca_spikes = train_spikes[:n_fit]
    val_pca_pulses = train_pulses[:0]  # placeholder replaced below

    # Rebuild validation PCA pulses from the same split used in Stage 1.
    from src.spatiotemporal import fit_site_pulse_transform

    pulse_transform = fit_site_pulse_transform(train_maps, config)
    train_rates = pulse_transform.transform(train_maps)
    val_pca_pulses = train_rates[val_idx].reshape(val_idx.shape[0], -1)
    from src.adapter import alter_pulses, blend_pulses, random_pulses

    val_rates = train_rates[val_idx]
    val_alt_pulses = np.concatenate(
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
    ).reshape(-1, 64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)
    existing = _load_standin(results_dir / "adapter_standin.pt", device)
    existing_train = _predict_mean(existing, train_pulses, device)
    existing_val_pca = _predict_mean(existing, val_pca_pulses, device)
    existing_val_alt = _predict_mean(existing, val_alt_pulses, device)

    hidden = int(config["adapter"]["standin_hidden"])
    depth = int(config["adapter"]["standin_depth"])
    epochs = int(config["adapter"]["standin_epochs"])
    lr = float(config["adapter"]["standin_lr"])
    batch = int(config["adapter"]["standin_batch_size"])
    rng = np.random.default_rng(0)
    order = rng.permutation(train_pulses.shape[0])

    data_curve = []
    for fraction in (0.25, 0.50, 1.00):
        n_keep = int(round(fraction * train_pulses.shape[0]))
        keep = order[:n_keep]
        print(f"train stand-in and ridge on {fraction:.0%} data", flush=True)
        model = _train_standin(
            train_pulses[keep],
            train_spikes[keep],
            hidden,
            depth,
            epochs,
            lr,
            batch,
            device,
            hetero=True,
        )
        ridge = Ridge(alpha=100.0, fit_intercept=True, random_state=0)
        ridge.fit(train_pulses[keep], train_spikes[keep])
        standin_pca = _centered_corr(_predict_mean(model, val_pca_pulses, device), val_pca_avg)
        standin_alt = _centered_corr(_predict_mean(model, val_alt_pulses, device), val_alt_avg)
        ridge_pca = _centered_corr(ridge.predict(val_pca_pulses), val_pca_avg)
        ridge_alt = _centered_corr(ridge.predict(val_alt_pulses), val_alt_avg)
        data_curve.append(
            {
                "fraction": fraction,
                "n_patterns": n_keep,
                "standin_val_pca_spike_corr": standin_pca,
                "standin_val_altered_spike_corr": standin_alt,
                "ridge_val_pca_spike_corr": ridge_pca,
                "ridge_val_altered_spike_corr": ridge_alt,
            }
        )
        print(
            f"  standin pca {standin_pca:.3f} alt {standin_alt:.3f} "
            f"ridge pca {ridge_pca:.3f} alt {ridge_alt:.3f}",
            flush=True,
        )

    more_data_helps = bool(
        data_curve[-1]["standin_val_pca_spike_corr"]
        >= data_curve[-2]["standin_val_pca_spike_corr"] + 0.02
    )

    val_dino = dino[val_idx]
    train_dino = dino[fit_idx]
    alpha = _choose_alpha(
        train_pca_spikes, val_pca_avg, train_dino, val_dino, config
    )
    readout = Ridge(alpha=alpha, fit_intercept=True, random_state=0)
    readout.fit(train_pca_spikes, train_dino)

    spike_pca = PCA(random_state=0)
    spike_pca.fit(train_spikes)
    k_grid = [8, 16, 32, 64, 128, 256, 512]
    k_rows = []
    for k in k_grid:
        recon = spike_pca.mean_ + (
            spike_pca.transform(val_pca_avg)[:, :k] @ spike_pca.components_[:k]
        )
        score = mean_feature_r(readout.predict(recon), val_dino)
        k_rows.append({"k": k, "val_dino_r_from_dish_avg": float(score)})
        print(f"spike pca k={k} val dino {score:.4f}", flush=True)
    chosen_k = max(k_rows, key=lambda row: row["val_dino_r_from_dish_avg"])["k"]
    print(f"chosen spike components {chosen_k}", flush=True)

    train_codes = spike_pca.transform(train_spikes)[:, :chosen_k]
    code_standin = _train_standin(
        train_pulses,
        train_codes,
        hidden,
        depth,
        epochs,
        lr,
        batch,
        device,
        hetero=False,
    )

    def _decode(pulses):
        codes = _predict_mean(code_standin, pulses, device)
        return spike_pca.mean_ + codes @ spike_pca.components_[:chosen_k]

    def _readout_score(pred_spikes, dish_avg, repeats):
        half = repeats.shape[0] // 2
        half_a = readout.predict(repeats[:half].mean(axis=0))
        half_b = readout.predict(repeats[half:].mean(axis=0))
        dish_out = readout.predict(dish_avg)
        standin_out = readout.predict(pred_spikes)
        half_corr = _centered_corr(half_a, half_b)
        ceiling = _repeat_ceiling(half_corr)
        standin_corr = _centered_corr(standin_out, dish_out)
        return {
            "dish_half_readout_corr": half_corr,
            "ceiling": ceiling,
            "standin_readout_corr": standin_corr,
            "standin_over_ceiling": 0.0 if ceiling <= 0 else standin_corr / ceiling,
            "pass_mark": 0.80 * ceiling,
            "passed": bool(standin_corr >= 0.80 * ceiling and ceiling > 0),
        }

    pca_readout = _readout_score(_decode(val_pca_pulses), val_pca_avg, val_pca_repeats)
    alt_readout = _readout_score(_decode(val_alt_pulses), val_alt_avg, val_alt_repeats)
    passed = bool(pca_readout["passed"] and alt_readout["passed"])

    summary = {
        "stage": "1_repair",
        "stopped_after": "stage1_repair",
        "test_photos_scored": False,
        "existing_standin_train_spike_corr": _centered_corr(existing_train, train_spikes),
        "existing_standin_val_pca_spike_corr": _centered_corr(existing_val_pca, val_pca_avg),
        "existing_standin_val_altered_spike_corr": _centered_corr(existing_val_alt, val_alt_avg),
        "data_curve": data_curve,
        "more_data_helps": more_data_helps,
        "recorded_more_patterns": False,
        "ridge_alpha": alpha,
        "spike_pca_grid": k_rows,
        "chosen_spike_components": chosen_k,
        "ceiling_formula": "sqrt(2 * r_half / (1 + r_half))",
        "ceiling_formula_note": (
            "r_half is the correlation between readout outputs from two 10-repeat "
            "averages. A perfect stand-in scored against the 20-repeat average "
            "reaches this ceiling."
        ),
        "validation_pca_readout": pca_readout,
        "validation_altered_readout": alt_readout,
        "passed": passed,
        "seconds": time.time() - started,
        "gpu_cost_usd": (
            (time.time() - started) * float(config["adapter"]["a10_usd_per_sec"])
            if device.type == "cuda"
            else 0.0
        ),
        "device": str(device),
    }
    (results_dir / "adapter_stage1_repair_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
