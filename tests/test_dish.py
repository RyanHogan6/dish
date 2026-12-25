"""Dish tests use made-up pulse patterns, never a stand-in image set."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.network import build_network
from src.readout import fit_ridge


CONFIG = load_config(ROOT / "configs" / "milestone2.yaml")


def test_dish_returns_spike_counts_for_made_up_pulses():
    dish = build_network(CONFIG)
    rng = np.random.default_rng(CONFIG["seed"])
    rates = rng.uniform(0.0, 1.0, size=(8, 64))
    counts = dish.run(rates)
    assert counts.shape == (8, CONFIG["dish"]["grid_rows"] * CONFIG["dish"]["grid_cols"])
    assert np.all(counts >= 0)
    assert counts.mean() > 0


def test_same_seed_gives_same_wiring():
    a = build_network(CONFIG)
    b = build_network(CONFIG)
    np.testing.assert_array_equal(a.W, b.W)


def test_readout_from_spikes_fit_on_training_only():
    rng = np.random.default_rng(CONFIG["seed"])
    train_x = rng.normal(size=(40, 16))
    train_y = rng.normal(size=(40, 5))
    held_x = rng.normal(size=(9, 16))
    held_y = rng.normal(size=(9, 5))
    fitted = fit_ridge(train_x, train_y, CONFIG)
    leaked = fit_ridge(
        np.vstack([train_x, held_x]),
        np.vstack([train_y, held_y]),
        CONFIG,
    )
    assert fitted.fit_split_ == "train"
    assert fitted.n_samples_fit_ == 40
    assert not np.allclose(fitted.model.coef_, leaked.model.coef_)
