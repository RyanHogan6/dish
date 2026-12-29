"""Distillation input tests use made-up thumbnails, never a stand-in image set."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.pixel_pulses import fit_pixel_pulse_transform, maps_to_site_frames


CONFIG = load_config(ROOT / "configs" / "distill.yaml")


def test_pixel_layout_is_eight_sites_by_eight_frames():
    thumbs = np.arange(2 * 8 * 8, dtype=np.float32).reshape(2, 8, 8)
    frames = maps_to_site_frames(thumbs, pool_rows=2, pool_cols=4, n_frames=8)
    assert frames.shape == (2, 8, 8)
    np.testing.assert_array_equal(frames[0, :, 0], thumbs[0, 0:4, 0:2].reshape(-1))


def test_pixel_scaler_fits_training_only_and_stays_in_unit_range():
    rng = np.random.default_rng(0)
    train = rng.random((32, 8, 8), dtype=np.float32)
    test = rng.random((4, 8, 8), dtype=np.float32)
    transform = fit_pixel_pulse_transform(train, CONFIG)
    train_rates = transform.transform(train)
    test_rates = transform.transform(test)
    assert transform.fit_split_ == "train"
    assert transform.n_samples_fit_ == 32
    assert train_rates.min() >= 0.0 and train_rates.max() <= 1.0
    assert test_rates.shape == (4, 8, 8)


def test_distill_config_keeps_frozen_amplitude_dish():
    assert CONFIG["dataset"]["name"] == "things-eeg2"
    assert CONFIG["encoder"]["name"] == "dinov3"
    assert CONFIG["dish"]["pulse_mode"] == "amplitude"
    assert float(CONFIG["dish"]["pulse_amplitude"]) == 36.0
    source = (ROOT / "scripts" / "run_distill_baseline.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered
    pixel_source = (ROOT / "src" / "pixel_pulses.py").read_text(encoding="utf-8")
    assert "from src.encoders" not in pixel_source
    assert "dinov3_vits16" not in pixel_source
