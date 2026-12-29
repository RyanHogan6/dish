"""Teachable-dish amplitude tests use made-up pulse patterns, never a stand-in image set."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.network import build_network
from src.teaching.torch_dish import build_teachable_dish


CONFIG = load_config(ROOT / "configs" / "distill.yaml")


def test_amplitude_pulses_fire_once_per_frame_with_feature_strength():
    source = build_network(CONFIG)
    dish = build_teachable_dish(CONFIG, source)
    rates = torch.tensor([[[0.25, 0.50, 0.75, 1.00, 0.10, 0.20, 0.30, 0.40]]], dtype=torch.float32)
    pulses = dish._pulses(rates[0], stim_step=0, frame_steps=20, generator=None)
    np.testing.assert_allclose(pulses.numpy(), rates[0].numpy())
    silent = dish._pulses(rates[0], stim_step=1, frame_steps=20, generator=None)
    assert float(silent.abs().sum()) == 0.0


def test_electrode_links_are_frozen_in_distill_teaching():
    source = build_network(CONFIG)
    dish = build_teachable_dish(CONFIG, source)
    assert CONFIG["teaching"]["train_coupling"] is False
    assert dish.raw_coupling.requires_grad is False
    assert dish.raw_w.requires_grad is True
