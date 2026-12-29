#!/usr/bin/env python3
"""Train a traditional VAE on THINGS photos and score it against DINOv3."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data.pairing import averaged_eeg, pair_images_with_eeg
from src.data.splits import held_out_concepts_from_training, official_split
from src.data.things_eeg2 import load_things_eeg2
from src.metrics import accuracy_over_time, window_mean
from src.network import build_network
from src.spatiotemporal import fit_dino_code_transform
from src.targets import fit_standardizer_on_training, times_to_ms, window_mask_from_times
from src.vae import ConvVAE, vae_loss
from scripts.run_noise_wiring import _fit_alpha, _score_with_alpha, _val_concepts
from sklearn.linear_model import Ridge

IMAGE_SIZE = 64
LATENT_DIM = 64
EPOCHS = 20
BATCH = 128
LR = 1e-3
BETA = 0.5
SITE_PADS = [9, 12, 14, 17, 41, 44, 46, 49]


class PhotoDataset(Dataset):
    def __init__(self, images: np.ndarray) -> None:
        self.images = images

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        array = self.images[index].astype(np.float32) / 255.0
        return torch.from_numpy(array).permute(2, 0, 1)


def _load_resized(paths: list[Path]) -> np.ndarray:
    images = np.zeros((len(paths), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    for index, path in enumerate(paths):
        image = Image.open(path).convert("RGB").resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BOX
        )
        images[index] = np.asarray(image, dtype=np.uint8)
        image.close()
    return images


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
        stim_pad_indices=np.asarray(SITE_PADS, dtype=np.int64),
        warmup_steps=int(cfg["dish"]["warmup_steps"]),
        frame_steps=int(cfg["dish"]["frame_steps"]),
        response_steps=int(cfg["dish"]["response_steps"]),
        n_bins=int(cfg["dish"]["n_bins"]),
        record_mode="both",
    )
    return binned.reshape(binned.shape[0], -1).astype(np.float32), float(binned.mean())


@torch.no_grad()
def _encode(model, images, device) -> np.ndarray:
    model.eval()
    loader = DataLoader(PhotoDataset(images), batch_size=BATCH, shuffle=False)
    chunks = []
    for batch in loader:
        mu, _ = model.encode(batch.to(device))
        chunks.append(mu.cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


@torch.no_grad()
def _recon_mse(model, images, device) -> float:
    model.eval()
    loader = DataLoader(PhotoDataset(images), batch_size=BATCH, shuffle=False)
    total = 0.0
    count = 0
    for batch in loader:
        batch = batch.to(device)
        mu, _ = model.encode(batch)
        recon = model.decode(mu)
        total += float(torch.mean((recon - batch) ** 2).cpu()) * batch.shape[0]
        count += batch.shape[0]
    return total / max(count, 1)


def _scale_pulses(train_z: np.ndarray, other_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = train_z.min(axis=0)
    hi = train_z.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)

    def apply(values):
        scaled = np.clip((values - lo) / span, 0.0, 1.0).astype(np.float32)
        return scaled.reshape(scaled.shape[0], 8, 8)

    return apply(train_z), apply(other_z)


def _eeg_score(train_x, test_x, train_avg, test_avg, window_mask, alpha, config) -> float:
    flat = train_avg.reshape(train_avg.shape[0], -1)
    standardizer = fit_standardizer_on_training(flat)
    model = Ridge(alpha=float(alpha), fit_intercept=True, random_state=int(config["seed"]))
    model.fit(train_x, standardizer.transform(flat))
    pred = model.predict(test_x) * standardizer.scale_ + standardizer.mean_
    pred = pred.reshape(test_x.shape[0], train_avg.shape[1], train_avg.shape[2])
    return float(window_mean(accuracy_over_time(pred, test_avg), window_mask))


def _choose_eeg_alpha(train_x, val_x, train_avg, val_avg, window_mask, config) -> float:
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
        raise RuntimeError("The VAE baseline uses the full photo sets, not --limit")

    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    results_dir = resolve_path(config, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_things_eeg2(config)
    paired = pair_images_with_eeg(dataset)
    train_images, test_images = official_split(dataset)
    cache_dir = resolve_path(config, "cache_dir")
    train_maps = np.load(cache_dir / f"train_{config['encoder']['cache_filename']}")
    test_maps = np.load(cache_dir / f"test_{config['encoder']['cache_filename']}")
    dino_transform = fit_dino_code_transform(train_maps, config)
    train_dino = dino_transform.transform(train_maps)
    test_dino = dino_transform.transform(test_maps)
    val_concepts = _val_concepts(train_images, int(config["adapter"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)

    cache_dir_local = results_dir / "vae_cache"
    cache_dir_local.mkdir(parents=True, exist_ok=True)
    train_cache = cache_dir_local / "train_64.npy"
    test_cache = cache_dir_local / "test_64.npy"
    if train_cache.exists():
        train_images_64 = np.load(train_cache)
    else:
        print("cache 64x64 training photos", flush=True)
        train_images_64 = _load_resized([record.path for record in train_images])
        np.save(train_cache, train_images_64)
    if test_cache.exists():
        test_images_64 = np.load(test_cache)
    else:
        print("cache 64x64 test photos", flush=True)
        test_images_64 = _load_resized([record.path for record in test_images])
        np.save(test_cache, test_images_64)

    model = ConvVAE(LATENT_DIM).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loader = DataLoader(PhotoDataset(train_images_64), batch_size=BATCH, shuffle=True, num_workers=2)
    history = []
    start_epoch = 0
    ckpt_path = results_dir / "vae_baseline.pt"
    if ckpt_path.exists():
        payload = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        history = list(payload.get("history", []))
        start_epoch = int(payload.get("epoch", 0))
        print(f"resume VAE from epoch {start_epoch}", flush=True)
    print(f"train VAE on {device} for {EPOCHS} epochs", flush=True)
    for epoch in range(start_epoch, EPOCHS):
        model.train()
        beta = BETA * min(1.0, (epoch + 1) / 5.0)
        total = 0.0
        n_batches = 0
        for batch in loader:
            batch = batch.to(device)
            recon, mu, logvar = model(batch)
            loss, _, _ = vae_loss(recon, batch, mu, logvar, beta)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu())
            n_batches += 1
        val_mse = _recon_mse(model, train_images_64[val_idx], device)
        history.append({"epoch": epoch + 1, "train_loss": total / max(n_batches, 1), "val_recon_mse": val_mse, "beta": beta})
        print(f"  epoch {epoch + 1} loss {history[-1]['train_loss']:.5f} val recon {val_mse:.5f}", flush=True)
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
                "epoch": epoch + 1,
            },
            ckpt_path,
        )

    train_z = _encode(model, train_images_64, device)
    test_z = _encode(model, test_images_64, device)
    test_recon = _recon_mse(model, test_images_64, device)

    alpha, _ = _fit_alpha(train_z[fit_idx], train_dino[fit_idx], train_z[val_idx], train_dino[val_idx], config)
    val_dino = _score_with_alpha(train_z[fit_idx], train_dino[fit_idx], train_z[val_idx], train_dino[val_idx], alpha, config)
    test_dino_r = _score_with_alpha(train_z, train_dino, test_z, test_dino, alpha, config)

    train_avg = averaged_eeg(paired.train.eeg)
    test_avg = averaged_eeg(paired.test.eeg)
    times_ms = times_to_ms(paired.train.eeg.times_s, float(config["eeg"]["time_unit_seconds_if_max_abs_below"]))
    window_mask = window_mask_from_times(times_ms, float(config["eeg"]["window_start_ms"]), float(config["eeg"]["window_end_ms"]))
    eeg_alpha = _choose_eeg_alpha(train_z[fit_idx], train_z[val_idx], train_avg[fit_idx], train_avg[val_idx], window_mask, config)
    test_eeg_r = _eeg_score(train_z, test_z, train_avg, test_avg, window_mask, eeg_alpha, config)

    train_pulses, test_pulses = _scale_pulses(train_z, test_z)
    dish_rows = []
    for noise_seed in config["adapter"]["audit_noise_seeds"]:
        cfg = _dish_cfg(config, int(noise_seed))
        print(f"dish score noise {noise_seed}", flush=True)
        train_spikes, _ = _simulate(cfg, train_pulses)
        test_spikes, firing = _simulate(cfg, test_pulses)
        dish_alpha, _ = _fit_alpha(
            train_spikes[fit_idx], train_dino[fit_idx], train_spikes[val_idx], train_dino[val_idx], cfg
        )
        dish_r = _score_with_alpha(train_spikes, train_dino, test_spikes, test_dino, dish_alpha, cfg)
        dish_rows.append({"noise_seed": int(noise_seed), "test_dino_r": float(dish_r), "firing_rate": float(firing)})
        print(f"  dino {dish_r:.4f} fire {firing:.3f}", flush=True)

    elapsed = time.time() - started
    summary = {
        "experiment": "vae_baseline",
        "latent_dim": LATENT_DIM,
        "image_size": IMAGE_SIZE,
        "epochs": EPOCHS,
        "beta": BETA,
        "test_photos_scored_once": True,
        "history": history,
        "test_recon_mse": float(test_recon),
        "val_dino_r_no_dish": float(val_dino),
        "test_dino_r_no_dish": float(test_dino_r),
        "test_eeg_r_no_dish": float(test_eeg_r),
        "dino_alpha": float(alpha),
        "eeg_alpha": float(eeg_alpha),
        "dish_rows": dish_rows,
        "dish_mean_test_dino_r": float(np.mean([row["test_dino_r"] for row in dish_rows])),
        "dish_mean_firing": float(np.mean([row["firing_rate"] for row in dish_rows])),
        "references": {
            "pixel_pulses_no_dish_test_dino_r": 0.1306,
            "dino_pca_pulses_no_dish_test_dino_r": 0.3457,
            "dino_amplitude_dish_test_dino_r": 0.2725,
            "dino_adapter_dish_test_dino_r": 0.3324,
        },
        "seconds": elapsed,
        "gpu_cost_usd": elapsed * float(config["adapter"]["a10_usd_per_sec"]),
    }
    (results_dir / "vae_baseline_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
