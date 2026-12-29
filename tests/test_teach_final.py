"""Final teaching-check tests use made-up tensors, never a stand-in image set."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_distill_teach_final import _perturb_teacher
from src.config import load_config
from src.network import build_network
from src.teaching.torch_dish import build_teachable_dish


CONFIG = load_config(ROOT / "configs" / "distill.yaml")


def test_perturb_changes_existing_connections_only():
    cfg = dict(CONFIG)
    cfg["dish"] = dict(CONFIG["dish"])
    cfg["dish"]["membrane_noise"] = False
    cfg["dish"]["membrane_noise_scale"] = 0.0
    cfg["teaching"] = dict(CONFIG["teaching"])
    source = build_network(cfg)
    teacher = build_teachable_dish(cfg, source)
    before = teacher.weights().detach().clone()
    mask = teacher.mask.detach().clone()
    _perturb_teacher(teacher, 0.20, seed=0)
    after = teacher.weights().detach()
    assert torch.all(after[mask == 0] == 0)
    assert torch.any(torch.abs(after[mask > 0] - before[mask > 0]) > 0)
    source_text = (ROOT / "scripts" / "run_distill_teach_final.py").read_text(encoding="utf-8")
    lowered = source_text.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered
