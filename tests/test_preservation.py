"""Preservation tests use made-up pulse patterns, never a stand-in image set."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.network import build_network
from src.reservoir import EchoStateReservoir
from src.spatiotemporal import flatten_binned_spikes
from src.teaching.torch_dish import build_teachable_dish
import torch


CONFIG = load_config(ROOT / "configs" / "preservation.yaml")


def test_record_modes_return_expected_bin_counts():
    dish = build_network(CONFIG)
    rng = np.random.default_rng(CONFIG["seed"])
    stim = CONFIG["stimulus"]
    dish_cfg = CONFIG["dish"]
    rates = rng.uniform(
        0.0,
        1.0,
        size=(3, int(stim["n_frames"]), int(stim["n_sites"])),
    ).astype(np.float32)
    pads = np.asarray(stim["stim_pad_indices"], dtype=np.int64)
    kwargs = dict(
        stim_pad_indices=pads,
        warmup_steps=int(dish_cfg["warmup_steps"]),
        frame_steps=int(dish_cfg["frame_steps"]),
        response_steps=int(dish_cfg["response_steps"]),
        n_bins=int(dish_cfg["n_bins"]),
    )
    n_neurons = int(dish_cfg["grid_rows"] * dish_cfg["grid_cols"])
    stimulus = dish.run_spatiotemporal(rates, record_mode="stimulus", **kwargs)
    both = dish.run_spatiotemporal(rates, record_mode="both", **kwargs)
    assert stimulus.shape == (3, int(stim["n_frames"]), n_neurons)
    assert both.shape == (
        3,
        int(stim["n_frames"]) + int(dish_cfg["n_bins"]),
        n_neurons,
    )
    assert flatten_binned_spikes(both).shape[0] == 3


def test_echo_state_reservoir_returns_one_state_per_frame():
    rng = np.random.default_rng(CONFIG["seed"])
    pulses = rng.uniform(0.0, 1.0, size=(5, 8, 8)).astype(np.float32)
    reservoir = EchoStateReservoir(n_inputs=8, config=CONFIG, seed=CONFIG["seed"])
    states = reservoir.transform(pulses)
    assert states.shape == (5, 8 * int(CONFIG["reservoir"]["n_hidden"]))
    assert np.isfinite(states).all()


def test_teachable_spatiotemporal_forward_returns_flat_binned_spikes():
    source = build_network(CONFIG)
    dish = build_teachable_dish(CONFIG, source)
    rng = np.random.default_rng(CONFIG["seed"])
    stim = CONFIG["stimulus"]
    dish_cfg = CONFIG["dish"]
    rates = torch.from_numpy(
        rng.uniform(
            0.0,
            1.0,
            size=(2, int(stim["n_frames"]), int(stim["n_sites"])),
        ).astype(np.float32)
    )
    pads = torch.as_tensor(stim["stim_pad_indices"], dtype=torch.long)
    features = dish.forward_spatiotemporal(
        rates,
        pads,
        warmup_steps=int(dish_cfg["warmup_steps"]),
        frame_steps=int(dish_cfg["frame_steps"]),
        response_steps=int(dish_cfg["response_steps"]),
        n_bins=int(dish_cfg["n_bins"]),
        record_mode="both",
    )
    n_neurons = int(dish_cfg["grid_rows"] * dish_cfg["grid_cols"])
    expected = (int(stim["n_frames"]) + int(dish_cfg["n_bins"])) * n_neurons
    assert features.shape == (2, expected)
    assert torch.all(features >= 0)


def test_preservation_config_uses_things_eeg2_and_lists_the_sweep():
    assert CONFIG["dataset"]["name"] == "things-eeg2"
    names = [row["name"] for row in CONFIG["preservation"]["sweep"]]
    assert "baseline_response" in names
    assert "record_stimulus" in names
    assert "sites_16" in names
    source = (ROOT / "scripts" / "run_preservation.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered
