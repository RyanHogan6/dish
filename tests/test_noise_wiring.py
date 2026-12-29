"""Noise/wiring tests use made-up pulse patterns, never a stand-in image set."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.network import build_network


CONFIG = load_config(ROOT / "configs" / "noise_wiring.yaml")


def test_connections_off_zeros_recurrent_weights():
    config = dict(CONFIG)
    config["dish"] = dict(CONFIG["dish"])
    config["dish"]["recurrent"] = False
    dish = build_network(config)
    assert np.all(dish.W == 0)
    wired = build_network(CONFIG)
    assert np.any(wired.W != 0)


def test_noise_off_uses_even_pulses_and_zero_membrane_noise():
    config = dict(CONFIG)
    config["dish"] = dict(CONFIG["dish"])
    config["dish"]["membrane_noise"] = False
    config["dish"]["pulse_mode"] = "even"
    dish = build_network(config)
    assert np.all(dish.noise_sd == 0)
    rates = np.full((2, 8, 8), 0.5, dtype=np.float32)
    first = dish.run_spatiotemporal(
        rates,
        np.asarray(config["stimulus"]["stim_pad_indices"]),
        warmup_steps=int(config["dish"]["warmup_steps"]),
        frame_steps=int(config["dish"]["frame_steps"]),
        response_steps=int(config["dish"]["response_steps"]),
        n_bins=int(config["dish"]["n_bins"]),
        record_mode="both",
    )
    second = dish.run_spatiotemporal(
        rates,
        np.asarray(config["stimulus"]["stim_pad_indices"]),
        warmup_steps=int(config["dish"]["warmup_steps"]),
        frame_steps=int(config["dish"]["frame_steps"]),
        response_steps=int(config["dish"]["response_steps"]),
        n_bins=int(config["dish"]["n_bins"]),
        record_mode="both",
    )
    np.testing.assert_array_equal(first, second)


def test_noise_wiring_config_keeps_rate_high_and_things_eeg2():
    assert CONFIG["dataset"]["name"] == "things-eeg2"
    assert float(CONFIG["dish"]["max_rate_hz"]) == 80
    assert CONFIG["noise_wiring"]["record_mode"] == "both"
    source = (ROOT / "scripts" / "run_noise_wiring.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered
