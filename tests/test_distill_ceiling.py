"""Ceiling-check tests use made-up arrays, never a stand-in image set."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_distill_ceiling import SmallMLP, _train_one
from src.config import load_config


CONFIG = load_config(ROOT / "configs" / "distill.yaml")


def test_small_mlp_can_fit_a_linear_map():
    rng = np.random.default_rng(0)
    train_x = rng.normal(size=(128, 8)).astype(np.float32)
    weights = rng.normal(size=(8, 4)).astype(np.float32)
    train_y = train_x @ weights
    model, epochs, score = _train_one(
        train_x,
        train_y,
        train_x,
        train_y,
        hidden=16,
        depth=1,
        lr=0.01,
        weight_decay=0.0,
        batch_size=32,
        max_epochs=40,
        patience=8,
        seed=0,
        device=torch.device("cpu"),
    )
    pred = model(torch.from_numpy(train_x)).detach().numpy()
    corr = np.corrcoef(pred[:, 0], train_y[:, 0])[0, 1]
    assert epochs >= 1
    assert score > 0.9
    assert corr > 0.9
    assert isinstance(model, SmallMLP)


def test_ceiling_config_and_script_avoid_standins():
    assert CONFIG["dataset"]["name"] == "things-eeg2"
    assert float(CONFIG["distill"]["ceiling_pass_r"]) == 0.17
    source = (ROOT / "scripts" / "run_distill_ceiling.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered
