"""Spatiotemporal tests use made-up pulse patterns, never a stand-in image set."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.metrics import rsa_spearman
from src.network import build_network
from src.spatiotemporal import (
    fit_dino_code_transform,
    fit_site_pulse_transform,
    flatten_binned_spikes,
    flatten_pulses,
)


CONFIG = load_config(ROOT / "configs" / "spatiotemporal.yaml")


def test_site_pulse_transform_fits_training_maps_only():
    rng = np.random.default_rng(CONFIG["seed"])
    stim = CONFIG["stimulus"]
    train_maps = rng.normal(
        size=(
            32,
            int(stim["pool_rows"]),
            int(stim["pool_cols"]),
            int(CONFIG["encoder"]["feature_dim"]),
        )
    ).astype(np.float32)
    test_maps = rng.normal(size=train_maps[:5].shape).astype(np.float32)
    transform = fit_site_pulse_transform(train_maps, CONFIG)
    pulses = transform.transform(test_maps)
    assert transform.fit_split_ == "train"
    assert transform.n_samples_fit_ == 32
    assert pulses.shape == (5, int(stim["n_frames"]), int(stim["n_sites"]))
    assert np.all(pulses >= 0.0) and np.all(pulses <= 1.0)


def test_transform_spatiotemporal_preallocates_across_batches():
    dish = build_network(CONFIG)
    rng = np.random.default_rng(CONFIG["seed"])
    stim = CONFIG["stimulus"]
    dish_cfg = CONFIG["dish"]
    rates = rng.uniform(
        0.0,
        1.0,
        size=(5, int(stim["n_frames"]), int(stim["n_sites"])),
    ).astype(np.float32)
    binned = dish.transform_spatiotemporal(
        rates,
        batch_size=2,
        stim_pad_indices=np.asarray(stim["stim_pad_indices"], dtype=np.int64),
        warmup_steps=int(dish_cfg["warmup_steps"]),
        frame_steps=int(dish_cfg["frame_steps"]),
        response_steps=int(dish_cfg["response_steps"]),
        n_bins=int(dish_cfg["n_bins"]),
        record_mode="both",
        device="cpu",
    )
    n_neurons = int(dish_cfg["grid_rows"] * dish_cfg["grid_cols"])
    n_bins_out = int(stim["n_frames"]) + int(dish_cfg["n_bins"])
    assert binned.shape == (5, n_bins_out, n_neurons)


def test_cuda_spatiotemporal_matches_cpu_when_available():
    torch = __import__("torch")
    if not torch.cuda.is_available():
        return
    stim = CONFIG["stimulus"]
    dish_cfg = dict(CONFIG["dish"])
    dish_cfg["membrane_noise"] = True
    config = dict(CONFIG)
    config["dish"] = dish_cfg
    config["noise_seed"] = 11
    rng = np.random.default_rng(CONFIG["seed"])
    rates = rng.uniform(
        0.0,
        1.0,
        size=(3, int(stim["n_frames"]), int(stim["n_sites"])),
    ).astype(np.float32)
    kwargs = dict(
        stim_pad_indices=np.asarray(stim["stim_pad_indices"], dtype=np.int64),
        warmup_steps=int(dish_cfg["warmup_steps"]),
        frame_steps=int(dish_cfg["frame_steps"]),
        response_steps=int(dish_cfg["response_steps"]),
        n_bins=int(dish_cfg["n_bins"]),
        record_mode="both",
    )
    cpu_dish = build_network(config)
    gpu_dish = build_network(config)
    cpu = cpu_dish.run_spatiotemporal(rates, device="cpu", **kwargs)
    gpu = gpu_dish.run_spatiotemporal(rates, device="cuda", **kwargs)
    np.testing.assert_allclose(cpu, gpu, rtol=0.0, atol=0.0)


def test_spatiotemporal_dish_returns_time_binned_spikes():
    dish = build_network(CONFIG)
    rng = np.random.default_rng(CONFIG["seed"])
    stim = CONFIG["stimulus"]
    dish_cfg = CONFIG["dish"]
    rates = rng.uniform(
        0.0,
        1.0,
        size=(4, int(stim["n_frames"]), int(stim["n_sites"])),
    ).astype(np.float32)
    binned = dish.run_spatiotemporal(
        rates,
        np.asarray(stim["stim_pad_indices"], dtype=np.int64),
        warmup_steps=int(dish_cfg["warmup_steps"]),
        frame_steps=int(dish_cfg["frame_steps"]),
        response_steps=int(dish_cfg["response_steps"]),
        n_bins=int(dish_cfg["n_bins"]),
    )
    n_neurons = int(dish_cfg["grid_rows"] * dish_cfg["grid_cols"])
    assert binned.shape == (4, int(dish_cfg["n_bins"]), n_neurons)
    assert np.all(binned >= 0)
    assert binned.mean() > 0
    flat = flatten_binned_spikes(binned)
    assert flat.shape == (4, int(dish_cfg["n_bins"]) * n_neurons)
    assert flatten_pulses(rates).shape == (4, int(stim["n_frames"]) * int(stim["n_sites"]))


def test_dino_code_pca_fits_training_maps_only():
    rng = np.random.default_rng(CONFIG["seed"])
    stim = CONFIG["stimulus"]
    train_maps = rng.normal(
        size=(
            80,
            int(stim["pool_rows"]),
            int(stim["pool_cols"]),
            int(CONFIG["encoder"]["feature_dim"]),
        )
    ).astype(np.float32)
    transform = fit_dino_code_transform(train_maps, CONFIG)
    code = transform.transform(train_maps[:7])
    assert transform.fit_split_ == "train"
    assert transform.n_samples_fit_ == 80
    assert code.shape == (7, int(CONFIG["image_features"]["pca_dim"]))


def test_rsa_is_near_zero_after_shuffling_photo_order():
    rng = np.random.default_rng(CONFIG["seed"])
    dino = rng.normal(size=(20, 8))
    spikes = dino + 0.05 * rng.normal(size=dino.shape)
    real = rsa_spearman(dino, spikes)
    shuffled = rsa_spearman(dino, spikes[rng.permutation(20)])
    assert real > 0.5
    assert abs(shuffled) < 0.3
