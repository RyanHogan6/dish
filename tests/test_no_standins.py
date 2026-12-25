from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config


def test_config_uses_things_eeg2_not_standins():
    config = load_config(ROOT / "configs" / "milestone1.yaml")
    assert config["dataset"]["name"] == "things-eeg2"
    assert config["encoder"]["name"] == "dinov2"
    assert config["encoder"]["model_id"] == "facebook/dinov2-small"
    assert config["encoder"]["feature"] == "class_token"
    source = (ROOT / "scripts" / "run_milestone1.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "sklearn.datasets" not in lowered
    assert "load_digits" not in lowered


def test_milestone2_config_uses_dinov3_and_things_eeg2():
    config = load_config(ROOT / "configs" / "milestone2.yaml")
    assert config["dataset"]["name"] == "things-eeg2"
    assert config["encoder"]["name"] == "dinov3"
    assert config["encoder"]["hub_name"] == "dinov3_vits16"
    assert config["encoder"]["feature"] == "class_token"
    assert config["dish"]["n_pads"] == 64
    source = (ROOT / "scripts" / "run_milestone2.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered
