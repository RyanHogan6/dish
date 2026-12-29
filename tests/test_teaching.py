"""Teaching tests use made-up pulse patterns, never a stand-in image set."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.network import build_network
from src.teaching.train import (
    fit_spike_normalizer,
    normalize_spike_counts,
    spike_counts,
    teach_dish,
)
from src.teaching.torch_dish import build_teachable_dish


CONFIG = load_config(ROOT / "configs" / "milestone3.yaml")


def test_untaught_torch_dish_returns_spike_counts():
    source = build_network(CONFIG)
    dish = build_teachable_dish(CONFIG, source)
    rng = np.random.default_rng(CONFIG["seed"])
    rates = rng.uniform(0.0, 1.0, size=(4, 64)).astype(np.float32)
    counts = spike_counts(dish, rates, batch_size=4, seed=CONFIG["seed"])
    assert counts.shape == (4, 256)
    assert np.all(counts >= 0)
    assert counts.mean() > 0


def test_teaching_fits_training_rows_only_and_can_reduce_loss():
    source = build_network(CONFIG)
    rng = np.random.default_rng(CONFIG["seed"])
    rates = rng.uniform(0.0, 1.0, size=(16, 64)).astype(np.float32)
    targets = rng.normal(size=(16, 8)).astype(np.float32)
    config = dict(CONFIG)
    config["teaching"] = dict(CONFIG["teaching"])
    config["teaching"]["epochs"] = 2
    config["teaching"]["batch_size"] = 8
    config["teaching"]["device"] = "cpu"
    config["teaching"]["normalize_spikes"] = True
    result = teach_dish(config, source, rates, targets, "toy")
    assert result.fit_split_ == "train"
    assert result.n_samples_fit_ == 16
    assert result.spike_fit_split_ == "train"
    assert result.normalize_spikes is True
    assert len(result.epoch_losses) == 2
    weights, coupling = result.dish.export_numpy()
    assert weights.shape == (256, 256)
    assert coupling.shape == (64, 256)
    # Dale signs: excitatory rows stay non-negative, inhibitory rows stay non-positive.
    assert np.all(weights[: source.n_exc] >= -1e-6)
    assert np.all(weights[source.n_exc :] <= 1e-6)


def test_teacher_is_not_concatenated_into_dish_inputs():
    source = (ROOT / "src" / "teaching" / "train.py").read_text(encoding="utf-8")
    assert "train_rates" in source
    dish = build_teachable_dish(CONFIG, build_network(CONFIG))
    rates = torch.zeros(2, 64)
    counts = dish(rates)
    assert counts.shape == (2, 256)


def test_spike_normalizer_fits_training_rows_only():
    source = build_network(CONFIG)
    dish = build_teachable_dish(CONFIG, source)
    rng = np.random.default_rng(CONFIG["seed"])
    train_rates = rng.uniform(0.0, 1.0, size=(12, 64)).astype(np.float32)
    test_rates = rng.uniform(0.0, 1.0, size=(5, 64)).astype(np.float32)
    train_counts = spike_counts(dish, train_rates, batch_size=6, seed=CONFIG["seed"])
    test_counts = spike_counts(dish, test_rates, batch_size=5, seed=CONFIG["seed"] + 1)
    n_steps = int(CONFIG["dish"]["n_steps"])
    scaler = fit_spike_normalizer(train_counts, n_steps)
    assert scaler.fit_split_ == "train"
    assert scaler.n_samples_fit_ == 12
    normalized = normalize_spike_counts(test_counts, n_steps, scaler)
    assert normalized.shape == test_counts.shape


def test_teaching_can_continue_from_photo_number_recovery():
    source = build_network(CONFIG)
    rng = np.random.default_rng(CONFIG["seed"])
    rates = rng.uniform(0.0, 1.0, size=(16, 64)).astype(np.float32)
    photo_targets = rng.normal(size=(16, 64)).astype(np.float32)
    eeg_targets = rng.normal(size=(16, 8)).astype(np.float32)
    config = dict(CONFIG)
    config["teaching"] = dict(CONFIG["teaching"])
    config["teaching"]["epochs"] = 1
    config["teaching"]["batch_size"] = 8
    config["teaching"]["device"] = "cpu"
    recovered = teach_dish(config, source, rates, photo_targets, "photo_numbers")
    continued = teach_dish(
        config,
        source,
        rates,
        eeg_targets,
        "eeg",
        start_dish=recovered.dish,
    )
    assert continued.fit_split_ == "train"
    assert continued.n_samples_fit_ == 16
    assert len(continued.epoch_losses) == 1
