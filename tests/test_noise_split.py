"""Noise-split tests use made-up pulse patterns, never a stand-in image set."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.network import build_network


CONFIG = load_config(ROOT / "configs" / "noise_split.yaml")


def test_even_and_poisson_pulse_counts_are_recorded():
    rates = np.full((3, 8, 8), 0.5, dtype=np.float32)
    pads = np.asarray(CONFIG["stimulus"]["stim_pad_indices"])
    kwargs = dict(
        stim_pad_indices=pads,
        warmup_steps=int(CONFIG["dish"]["warmup_steps"]),
        frame_steps=int(CONFIG["dish"]["frame_steps"]),
        response_steps=int(CONFIG["dish"]["response_steps"]),
        n_bins=int(CONFIG["dish"]["n_bins"]),
        record_mode="both",
        return_pulses=True,
    )
    even_cfg = dict(CONFIG)
    even_cfg["dish"] = dict(CONFIG["dish"])
    even_cfg["dish"]["pulse_mode"] = "even"
    even_cfg["dish"]["membrane_noise"] = False
    even_cfg["dish"]["membrane_noise_scale"] = 0.0
    even_cfg["seed"] = 0
    poisson_cfg = dict(CONFIG)
    poisson_cfg["dish"] = dict(CONFIG["dish"])
    poisson_cfg["seed"] = 0
    even_spikes, even_counts = build_network(even_cfg).run_spatiotemporal(rates, **kwargs)
    poisson_spikes, poisson_counts = build_network(poisson_cfg).run_spatiotemporal(rates, **kwargs)
    assert even_counts.shape == (3, 8, 8)
    assert poisson_counts.shape == (3, 8, 8)
    assert even_spikes.shape[0] == 3
    assert poisson_spikes.shape[0] == 3
    expected = 0.5 * 80.0 * 20.0 / 1000.0
    assert abs(float(even_counts.mean()) - expected) < 0.15


def test_noise_split_config_keeps_pass_mark_and_things_eeg2():
    assert CONFIG["dataset"]["name"] == "things-eeg2"
    assert float(CONFIG["noise_split"]["pass_mark_dino_r"]) == 0.173
    assert CONFIG["dish"]["recurrent"] is True
    source = (ROOT / "scripts" / "run_noise_split.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered
