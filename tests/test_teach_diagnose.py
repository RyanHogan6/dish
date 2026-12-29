"""Diagnosis tests use made-up arrays, never a stand-in image set."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_distill_teach_diagnose import _copy_ridge_to_readout, _percent_change
from src.config import load_config


CONFIG = load_config(ROOT / "configs" / "distill.yaml")


def test_frozen_readout_matches_ridge_predictions():
    rng = np.random.default_rng(0)
    inputs = rng.normal(size=(40, 12)).astype(np.float32)
    targets = rng.normal(size=(40, 5)).astype(np.float32)
    model = Ridge(alpha=10.0, fit_intercept=True)
    model.fit(inputs, targets)
    readout = _copy_ridge_to_readout(model, 12, 5, torch.device("cpu"))
    pred = readout(torch.from_numpy(inputs)).detach().numpy()
    np.testing.assert_allclose(pred, model.predict(inputs), rtol=1e-5, atol=1e-5)
    assert all(param.requires_grad is False for param in readout.parameters())


def test_percent_change_and_diagnose_config():
    before = np.array([1.0, -1.0], dtype=np.float32)
    after = np.array([1.1, -1.0], dtype=np.float32)
    assert abs(_percent_change(before, after) - 5.0) < 1e-5
    assert int(CONFIG["teaching"]["diagnose_photos"]) == 2000
    assert float(CONFIG["teaching"]["gpu_cost_cap_usd"]) == 3.0
    source = (ROOT / "scripts" / "run_distill_teach_diagnose.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered
