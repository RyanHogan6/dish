"""Noise-seed tests use made-up pulse patterns, never a stand-in image set."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.network import build_network


CONFIG = load_config(ROOT / "configs" / "adapter.yaml")


def _cfg(noise_seed: int) -> dict:
    config = dict(CONFIG)
    config["dish"] = dict(CONFIG["dish"])
    config["seed"] = 0
    config["noise_seed"] = int(noise_seed)
    config["dish"]["pulse_mode"] = "amplitude"
    config["dish"]["membrane_noise"] = True
    config["dish"]["membrane_noise_scale"] = 1.0
    return config


def _play(config, rates):
    dish = build_network(config)
    spikes = dish.run_spatiotemporal(
        rates,
        np.asarray(config["stimulus"]["stim_pad_indices"]),
        warmup_steps=int(config["dish"]["warmup_steps"]),
        frame_steps=20,
        response_steps=int(config["dish"]["response_steps"]),
        n_bins=int(config["dish"]["n_bins"]),
        record_mode="both",
    )
    return dish, spikes


def test_noise_seed_changes_repeats_without_changing_wiring():
    rates = np.full((2, 8, 8), 0.55, dtype=np.float32)
    dish_a, first = _play(_cfg(11), rates)
    dish_b, second = _play(_cfg(12), rates)
    dish_c, again = _play(_cfg(11), rates)
    assert not np.array_equal(first, second)
    assert not np.array_equal(first[0], first[1])
    np.testing.assert_array_equal(dish_a.W, dish_b.W)
    np.testing.assert_array_equal(first, again)
    np.testing.assert_array_equal(dish_a.W, dish_c.W)
