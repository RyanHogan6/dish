"""Adapter tests use made-up arrays, never a stand-in image set."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adapter import DishStandIn, alter_pulses, blend_pulses, center_features, random_pulses
from src.config import load_config
from src.metrics import mean_feature_r


CONFIG = load_config(ROOT / "configs" / "adapter.yaml")


def test_altered_blend_and_random_pulses_stay_in_unit_range():
    rates = np.linspace(0.0, 1.0, 4 * 8 * 8, dtype=np.float32).reshape(4, 8, 8)
    altered = alter_pulses(rates, 0.2, seed=0)
    blended = blend_pulses(rates, seed=1)
    random = random_pulses(4, 8, 8, seed=2)
    for values in (altered, blended, random):
        assert values.shape == rates.shape
        assert float(values.min()) >= 0.0
        assert float(values.max()) <= 1.0
    assert not np.array_equal(altered, rates)


def test_centered_feature_correlation_ignores_shared_offsets():
    rng = np.random.default_rng(0)
    signal = rng.normal(size=(20, 6)).astype(np.float32)
    offset = np.linspace(2.0, 4.0, 6, dtype=np.float32)
    raw = mean_feature_r(signal + offset, signal + offset)
    centered = mean_feature_r(center_features(signal + offset), center_features(signal + offset))
    assert raw > 0.99
    assert centered > 0.99
    noise = rng.normal(size=(20, 6)).astype(np.float32)
    assert mean_feature_r(center_features(noise + offset), center_features(signal + offset)) < 0.5


def test_standin_predicts_nonnegative_means():
    model = DishStandIn(64, 32, hidden=16, depth=2)
    mean, logvar = model(torch.rand(5, 64))
    assert mean.shape == (5, 32)
    assert logvar.shape == (5, 32)
    assert torch.all(mean >= 0)


def test_adapter_config_freezes_the_0273_dish():
    assert CONFIG["dataset"]["name"] == "things-eeg2"
    assert CONFIG["encoder"]["name"] == "dinov3"
    assert CONFIG["dish"]["pulse_mode"] == "amplitude"
    assert float(CONFIG["dish"]["pulse_amplitude"]) == 36.0
    assert int(CONFIG["adapter"]["train_repeats"]) == 1
    assert int(CONFIG["adapter"]["heldout_repeats"]) == 20
    assert float(CONFIG["adapter"]["standin_pass_fraction"]) == 0.80
    source = (ROOT / "scripts" / "run_adapter_stage1.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered
    assert "heldout_repeats" in source
