"""Input-fix tests use made-up pulse patterns, never a stand-in image set."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.network import build_network
from src.pulse_codes import deliver_amplitude, deliver_even


CONFIG = load_config(ROOT / "configs" / "input_fix.yaml")


def test_amplitude_code_keeps_one_value_per_site_frame():
    rates = np.linspace(0.0, 1.0, 8 * 8, dtype=np.float32).reshape(1, 8, 8)
    delivered = deliver_amplitude(rates)
    np.testing.assert_array_equal(delivered, rates)


def test_longer_even_frames_deliver_more_pulses():
    rates = np.full((2, 8, 8), 0.5, dtype=np.float32)
    short = deliver_even(rates, 80.0, 20, 1.0)
    long = deliver_even(rates, 80.0, 100, 1.0)
    assert long.mean() > short.mean()


def test_amplitude_dish_accepts_variable_pulse_strength():
    config = dict(CONFIG)
    config["dish"] = dict(CONFIG["dish"])
    config["dish"]["pulse_mode"] = "amplitude"
    config["dish"]["membrane_noise"] = False
    config["dish"]["membrane_noise_scale"] = 0.0
    dish = build_network(config)
    rates = np.full((2, 8, 8), 0.6, dtype=np.float32)
    spikes = dish.run_spatiotemporal(
        rates,
        np.asarray(config["stimulus"]["stim_pad_indices"]),
        warmup_steps=int(config["dish"]["warmup_steps"]),
        frame_steps=20,
        response_steps=int(config["dish"]["response_steps"]),
        n_bins=int(config["dish"]["n_bins"]),
        record_mode="both",
    )
    assert spikes.shape[0] == 2
    assert spikes.mean() > 0


def test_input_fix_config_uses_things_eeg2():
    assert CONFIG["dataset"]["name"] == "things-eeg2"
    source = (ROOT / "scripts" / "run_input_fix.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered
