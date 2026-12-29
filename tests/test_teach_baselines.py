"""Baseline tests use made-up pulse patterns, never a stand-in image set."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.network import build_network


CONFIG = load_config(ROOT / "configs" / "teach_baselines.yaml")


def test_response_delay_changes_recorded_window():
    config = dict(CONFIG)
    config["dish"] = dict(CONFIG["dish"])
    config["dish"]["pulse_mode"] = "amplitude"
    config["dish"]["membrane_noise"] = True
    config["dish"]["membrane_noise_scale"] = 1.0
    rates = np.full((2, 8, 8), 0.5, dtype=np.float32)
    pads = np.asarray(config["stimulus"]["stim_pad_indices"])
    kwargs = dict(
        stim_pad_indices=pads,
        warmup_steps=int(config["dish"]["warmup_steps"]),
        frame_steps=20,
        response_steps=200,
        n_bins=10,
        record_mode="response",
    )
    immediate, immediate_pulses = build_network(config).run_spatiotemporal(
        rates, return_pulses=True, **kwargs
    )
    config["dish"]["response_delay_steps"] = 100
    delayed, delayed_pulses = build_network(config).run_spatiotemporal(
        rates, return_pulses=True, **kwargs
    )
    assert immediate.shape == delayed.shape
    assert not np.array_equal(immediate, delayed)
    np.testing.assert_array_equal(immediate_pulses, delayed_pulses)


def test_teach_baselines_config_is_frozen_amplitude():
    assert CONFIG["dataset"]["name"] == "things-eeg2"
    assert CONFIG["dish"]["pulse_mode"] == "amplitude"
    assert float(CONFIG["dish"]["pulse_amplitude"]) == 36.0
    source = (ROOT / "scripts" / "run_teach_baselines.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered
