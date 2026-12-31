#!/usr/bin/env python3
"""Repair the VAE on validation photos, then score three encoders on EEG and categories."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data.pairing import averaged_eeg, pair_images_with_eeg
from src.data.splits import held_out_concepts_from_training, official_split
from src.data.things_eeg2 import load_things_eeg2
from src.metrics import accuracy_over_time, window_mean
from src.network import build_network
from src.spatiotemporal import fit_site_pulse_transform
from src.targets import fit_standardizer_on_training, times_to_ms, window_mask_from_times
from src.vae import ConvVAE, vae_loss
from scripts.run_noise_wiring import _val_concepts
from scripts.run_vae_baseline import IMAGE_SIZE, PhotoDataset, _load_resized

SITE_PADS = [9, 12, 14, 17, 41, 44, 46, 49]
BETA = 0.01
MAX_EPOCHS = 30
PATIENCE = 5
BATCH = 128


def _concept_key(concept: str) -> str:
    return concept.split("_", 1)[-1]


def _load_categories(path: Path) -> dict[str, str]:
    mapping = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            label = (row.get("Top-down Category (manual selection)") or "").split(",")[0].strip()
            mapping[row["uniqueID"]] = label or "other"
    return mapping


def _dish_cfg(base, wiring: int, noise_seed: int):
    cfg = copy.deepcopy(base)
    cfg["seed"] = int(wiring)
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
        stim_pad_indices=np.asarray(SITE_PADS, dtype=np.int64),
        warmup_steps=int(cfg["dish"]["warmup_steps"]),
        frame_steps=int(cfg["dish"]["frame_steps"]),
        response_steps=int(cfg["dish"]["response_steps"]),
        n_bins=int(cfg["dish"]["n_bins"]),
        record_mode="both",
    )
    return binned.reshape(binned.shape[0], -1).astype(np.float32)


def _scale_pulses(train_x, other_x):
    lo = train_x.min(axis=0)
    hi = train_x.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)

    def apply(values):
        scaled = np.clip((values - lo) / span, 0.0, 1.0).astype(np.float32)
        return scaled.reshape(scaled.shape[0], 8, 8)

    return apply(train_x), apply(other_x)


@torch.no_grad()
def _encode(model, images, device):
    model.eval()
    chunks = []
    use_cuda = device.type == "cuda"
    batch_size = 512 if use_cuda else BATCH
    loader = DataLoader(
        PhotoDataset(images),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=use_cuda,
    )
    for batch in loader:
        mu, _ = model.encode(batch.to(device, non_blocking=use_cuda))
        chunks.append(mu.cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


@torch.no_grad()
def _recon_mse(model, images, device):
    model.eval()
    total = 0.0
    count = 0
    loader = DataLoader(PhotoDataset(images), batch_size=BATCH, shuffle=False)
    for batch in loader:
        batch = batch.to(device)
        mu, _ = model.encode(batch)
        recon = model.decode(mu)
        total += float(torch.mean((recon - batch) ** 2).cpu()) * batch.shape[0]
        count += batch.shape[0]
    return total / max(count, 1)


def _choose_alpha(train_x, val_x, train_y, val_y, config):
    best_alpha = float(config["ridge"]["alpha"])
    best = -1e9
    for alpha in config["ridge"]["alpha_grid"]:
        model = Ridge(alpha=float(alpha), fit_intercept=True, random_state=int(config["seed"]))
        model.fit(train_x, train_y)
        pred = model.predict(val_x)
        score = float(np.mean(np.argmax(pred, axis=1) == np.argmax(val_y, axis=1)))
        if score > best:
            best = score
            best_alpha = float(alpha)
    return best_alpha


def _category_accuracy(train_x, test_x, train_y, test_y, alpha, config):
    model = Ridge(alpha=float(alpha), fit_intercept=True, random_state=int(config["seed"]))
    model.fit(train_x, train_y)
    pred = model.predict(test_x)
    return float(np.mean(np.argmax(pred, axis=1) == np.argmax(test_y, axis=1)))


def _eeg_score(train_x, test_x, train_avg, test_avg, window_mask, alpha, config):
    flat = train_avg.reshape(train_avg.shape[0], -1)
    standardizer = fit_standardizer_on_training(flat)
    model = Ridge(alpha=float(alpha), fit_intercept=True, random_state=int(config["seed"]))
    model.fit(train_x, standardizer.transform(flat))
    pred = model.predict(test_x) * standardizer.scale_ + standardizer.mean_
    pred = pred.reshape(test_x.shape[0], train_avg.shape[1], train_avg.shape[2])
    return float(window_mean(accuracy_over_time(pred, test_avg), window_mask))


def _choose_eeg_alpha(train_x, val_x, train_avg, val_avg, window_mask, config):
    best_alpha = float(config["ridge"]["alpha"])
    best = -1e9
    for alpha in config["ridge"]["alpha_grid"]:
        score = _eeg_score(train_x, val_x, train_avg, val_avg, window_mask, alpha, config)
        if score > best:
            best = score
            best_alpha = float(alpha)
    return best_alpha


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "adapter.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.limit is not None:
        raise RuntimeError("This repair and score uses the full photo sets, not --limit")
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    results_dir = resolve_path(config, "results_dir")
    raw_dir = resolve_path(config, "raw_dir")

    dataset = load_things_eeg2(config)
    paired = pair_images_with_eeg(dataset)
    train_images, test_images = official_split(dataset)
    val_concepts = _val_concepts(train_images, int(config["adapter"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)

    cache = results_dir / "vae_cache"
    train_images_64 = np.load(cache / "train_64.npy")
    test_images_64 = np.load(cache / "test_64.npy")

    print("repair VAE on fit photos; select by validation reconstruction", flush=True)
    model = ConvVAE(64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(PhotoDataset(train_images_64[fit_idx]), batch_size=BATCH, shuffle=True)
    best_state = None
    best_mse = 1e9
    stale = 0
    history = []
    for epoch in range(MAX_EPOCHS):
        model.train()
        total = 0.0
        n_batches = 0
        for batch in loader:
            batch = batch.to(device)
            recon, mu, logvar = model(batch)
            loss, _, _ = vae_loss(recon, batch, mu, logvar, BETA)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu())
            n_batches += 1
        val_mse = _recon_mse(model, train_images_64[val_idx], device)
        history.append({"epoch": epoch + 1, "train_loss": total / max(n_batches, 1), "val_recon_mse": val_mse})
        print(f"  epoch {epoch + 1} val recon {val_mse:.5f}", flush=True)
        if val_mse < best_mse - 1e-5:
            best_mse = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), results_dir / "vae_repaired.pt")
    train_vae = _encode(model, train_images_64, device)
    test_vae = _encode(model, test_images_64, device)
    test_recon = _recon_mse(model, test_images_64, device)

    train_maps = np.load(resolve_path(config, "cache_dir") / f"train_{config['encoder']['cache_filename']}")
    test_maps = np.load(resolve_path(config, "cache_dir") / f"test_{config['encoder']['cache_filename']}")
    pulse_transform = fit_site_pulse_transform(train_maps, config)
    train_dino_pulses = pulse_transform.transform(train_maps)
    test_dino_pulses = pulse_transform.transform(test_maps)

    pixel_pca = PCA(n_components=64, random_state=0)
    train_pix = pixel_pca.fit_transform(train_images_64.reshape(len(train_images_64), -1)).astype(np.float32)
    test_pix = pixel_pca.transform(test_images_64.reshape(len(test_images_64), -1)).astype(np.float32)

    methods = {
        "dino": (train_dino_pulses.reshape(len(train_dino_pulses), -1), test_dino_pulses.reshape(len(test_dino_pulses), -1), train_dino_pulses, test_dino_pulses),
        "vae": (*_scale_pulses(train_vae, test_vae)[:1], None, None, None),
    }
    train_vae_pulses, test_vae_pulses = _scale_pulses(train_vae, test_vae)
    train_pix_pulses, test_pix_pulses = _scale_pulses(train_pix, test_pix)
    method_pulses = {
        "dino": (train_dino_pulses, test_dino_pulses),
        "vae": (train_vae_pulses, test_vae_pulses),
        "pixel_pca": (train_pix_pulses, test_pix_pulses),
    }

    categories = _load_categories(raw_dir / "things_concepts.tsv")
    train_labels = [categories.get(_concept_key(record.concept), "other") for record in train_images]
    test_labels = [categories.get(_concept_key(record.concept), "other") for record in test_images]
    counts = {}
    for label in train_labels:
        counts[label] = counts.get(label, 0) + 1
    top10 = [name for name, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0])) if name != "other"][:10]
    label_index = {name: i for i, name in enumerate(top10)}

    def one_hot(labels):
        keep = np.asarray([label in label_index for label in labels])
        y = np.zeros((len(labels), len(top10)), dtype=np.float32)
        for i, label in enumerate(labels):
            if label in label_index:
                y[i, label_index[label]] = 1.0
        return y, keep

    train_y, train_keep = one_hot(train_labels)
    test_y, test_keep = one_hot(test_labels)
    fit_keep = fit_idx[train_keep[fit_idx]]
    val_keep = val_idx[train_keep[val_idx]]

    train_avg = averaged_eeg(paired.train.eeg)
    test_avg = averaged_eeg(paired.test.eeg)
    times_ms = times_to_ms(paired.train.eeg.times_s, float(config["eeg"]["time_unit_seconds_if_max_abs_below"]))
    window_mask = window_mask_from_times(times_ms, float(config["eeg"]["window_start_ms"]), float(config["eeg"]["window_end_ms"]))

    no_dish = {}
    for name, (train_p, test_p) in method_pulses.items():
        train_x = train_p.reshape(train_p.shape[0], -1)
        test_x = test_p.reshape(test_p.shape[0], -1)
        eeg_alpha = _choose_eeg_alpha(train_x[fit_idx], train_x[val_idx], train_avg[fit_idx], train_avg[val_idx], window_mask, config)
        cat_alpha = _choose_alpha(train_x[fit_keep], train_x[val_keep], train_y[fit_keep], train_y[val_keep], config)
        no_dish[name] = {
            "eeg_r": _eeg_score(train_x, test_x, train_avg, test_avg, window_mask, eeg_alpha, config),
            "category_accuracy": _category_accuracy(train_x[train_keep], test_x[test_keep], train_y[train_keep], test_y[test_keep], cat_alpha, config),
            "eeg_alpha": eeg_alpha,
            "category_alpha": cat_alpha,
        }
        print(f"no dish {name} eeg {no_dish[name]['eeg_r']:.4f} cat {no_dish[name]['category_accuracy']:.4f}", flush=True)

    dish_rows = []
    for name, (train_p, test_p) in method_pulses.items():
        for wiring in config["noise_wiring"]["seeds"]:
            for noise_seed in config["adapter"]["audit_noise_seeds"]:
                print(f"dish {name} wiring {wiring} noise {noise_seed}", flush=True)
                cfg = _dish_cfg(config, int(wiring), int(noise_seed))
                train_spikes = _simulate(cfg, train_p)
                test_spikes = _simulate(cfg, test_p)
                eeg_alpha = _choose_eeg_alpha(
                    train_spikes[fit_idx], train_spikes[val_idx], train_avg[fit_idx], train_avg[val_idx], window_mask, cfg
                )
                cat_alpha = _choose_alpha(
                    train_spikes[fit_keep], train_spikes[val_keep], train_y[fit_keep], train_y[val_keep], cfg
                )
                dish_rows.append(
                    {
                        "method": name,
                        "wiring_seed": int(wiring),
                        "noise_seed": int(noise_seed),
                        "eeg_r": _eeg_score(train_spikes, test_spikes, train_avg, test_avg, window_mask, eeg_alpha, cfg),
                        "category_accuracy": _category_accuracy(
                            train_spikes[train_keep], test_spikes[test_keep], train_y[train_keep], test_y[test_keep], cat_alpha, cfg
                        ),
                    }
                )

    summary_methods = {}
    for name in method_pulses:
        rows = [row for row in dish_rows if row["method"] == name]
        eeg = float(np.mean([row["eeg_r"] for row in rows]))
        cat = float(np.mean([row["category_accuracy"] for row in rows]))
        summary_methods[name] = {
            "no_dish_eeg_r": no_dish[name]["eeg_r"],
            "dish_eeg_r": eeg,
            "eeg_share_kept": eeg / no_dish[name]["eeg_r"] if no_dish[name]["eeg_r"] else None,
            "no_dish_category_accuracy": no_dish[name]["category_accuracy"],
            "dish_category_accuracy": cat,
            "category_share_kept": cat / no_dish[name]["category_accuracy"] if no_dish[name]["category_accuracy"] else None,
        }

    elapsed = time.time() - started
    summary = {
        "experiment": "vae_repair_score",
        "vae_fix": {
            "beta": BETA,
            "trained_on": "fit_concepts",
            "selected_by": "validation_reconstruction",
            "best_val_recon_mse": best_mse,
            "test_recon_mse": test_recon,
            "history": history,
        },
        "categories": top10,
        "n_train_category_photos": int(train_keep.sum()),
        "n_test_category_photos": int(test_keep.sum()),
        "methods": summary_methods,
        "dish_rows": dish_rows,
        "seconds": elapsed,
        "gpu_cost_usd": elapsed * float(config["adapter"]["a10_usd_per_sec"]),
    }
    (results_dir / "vae_repair_score_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k != "dish_rows"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
