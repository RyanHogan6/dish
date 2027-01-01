"""Unit tests for the unified dish pipeline interface."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import (
    CategoryReadout,
    DishPipeline,
    IdentityVisualEncoder,
    PCAMinMaxPulseEncoder,
    PCASpectrumPulseEncoder,
    PixelPCAVisualEncoder,
    RidgeReadout,
    SimulatedDishBackend,
    SitePulseEncoder,
    build_pipeline,
    build_pulse_encoder,
    build_visual_encoder,
    default_dish_mapping,
    parse_recurrence_scale,
)
from src.round3a import PADS_K64
from src.stimulus import fit_image_transform


def _toy_maps(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 2, 4, 12)).astype(np.float32)


def _toy_flat(n: int, dim: int = 80, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, dim)).astype(np.float32)


def _fast_dish(scale: float | str = 1.0, seed: int = 0) -> SimulatedDishBackend:
    mapping = default_dish_mapping(seed=seed, noise_seed=11, recurrence_scale=scale)
    mapping["dish"]["membrane_noise"] = False
    mapping["dish"]["warmup_steps"] = 2
    mapping["dish"]["frame_steps"] = 2
    mapping["dish"]["response_steps"] = 4
    mapping["dish"]["n_bins"] = 2
    mapping["dish"]["batch_size"] = 8
    return SimulatedDishBackend(mapping, recurrence_scale=scale, stim_pad_indices=PADS_K64)


def test_visual_encoder_wrappers_pass_cached_and_pixel_arrays():
    cached = IdentityVisualEncoder()
    pixels = PixelPCAVisualEncoder()
    maps = _toy_maps(5)
    flat = pixels.encode(maps)
    assert cached.encode(maps).shape == maps.shape
    assert flat.shape == (5, 2 * 4 * 12)
    built = build_visual_encoder("pixel_pca")
    np.testing.assert_array_equal(built.encode(maps), flat)
    with pytest.raises(ValueError, match="needs a config"):
        build_visual_encoder("dinov3_vits16")


def test_pulse_encoders_fit_train_only_and_reshape():
    maps = _toy_maps(72, seed=3)
    held = _toy_maps(6, seed=4)
    site = SitePulseEncoder(n_frames=8, n_sites=8, seed=0)
    site.fit(maps)
    pulses = site.transform(held)
    assert site.fit_split_ == "train"
    assert site.n_samples_fit_ == 72
    assert pulses.shape == (6, 8, 8)
    assert np.all((pulses >= 0.0) & (pulses <= 1.0))

    flat = maps.reshape(72, -1)
    held_flat = held.reshape(6, -1)
    pca = PCAMinMaxPulseEncoder(n_frames=8, n_sites=8, seed=0)
    pca.fit(flat)
    pca_pulses = pca.transform(held_flat)
    assert pca.fit_split_ == "train"
    assert pca.n_samples_fit_ == 72
    assert pca.transform_.pca.n_samples_ == 72
    assert pca.transform_.scaler.n_samples_fit_ == 72
    assert pca_pulses.shape == (6, 8, 8)

    leaked = fit_image_transform(
        np.vstack([flat, held_flat]),
        pca_dim=64,
        scale_min=0.0,
        scale_max=1.0,
        seed=0,
    )
    assert leaked.n_samples_fit_ == 78
    assert not np.allclose(pca.transform_.pca.components_, leaked.pca.components_)

    spectrum = PCASpectrumPulseEncoder(n_frames=8, n_sites=8, mixing="dct", seed=0)
    spectrum.fit(flat)
    spec_pulses = spectrum.transform(held_flat)
    assert spectrum.fit_split_ == "train"
    assert spectrum.n_samples_fit_ == 72
    assert spec_pulses.shape == (6, 8, 8)


def test_crosstalk_opt_pad_order_is_fit_on_training_pulses_only():
    maps = _toy_maps(24, seed=5)
    held = _toy_maps(5, seed=6)
    encoder = SitePulseEncoder(
        n_frames=8,
        n_sites=8,
        seed=0,
        crosstalk_opt=True,
        stim_pad_indices=PADS_K64,
    )
    encoder.fit(maps)
    assert encoder.pad_order is not None
    assert encoder.pad_order.fit_split_ == "train"
    assert encoder.pad_order.n_samples_fit_ == 24
    pulses = encoder.transform(held)
    assert pulses.shape == (5, 8, 8)
    default = SitePulseEncoder(n_frames=8, n_sites=8, seed=0)
    default.fit(maps)
    default_pulses = default.transform(held)
    perm = encoder.pad_order.permutation
    np.testing.assert_array_equal(pulses, default_pulses[:, :, perm])


def test_pulse_transform_before_fit_raises():
    encoder = PCAMinMaxPulseEncoder()
    with pytest.raises(RuntimeError, match="not fitted"):
        encoder.transform(_toy_flat(4))


def test_recurrence_scale_and_connections_off_change_wiring():
    on = _fast_dish(1.0)
    half = _fast_dish(0.50)
    quarter = _fast_dish(0.25)
    off = _fast_dish("connections_off")
    assert on.recurrent is True and on.recurrence_scale == 1.0
    assert half.recurrence_scale == 0.50
    assert quarter.recurrence_scale == 0.25
    assert off.recurrent is False and off.recurrence_scale == 0.0
    np.testing.assert_allclose(half.dish.W, on.dish.W * np.float32(0.50), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(quarter.dish.W, on.dish.W * np.float32(0.25), rtol=1e-5, atol=1e-6)
    assert np.all(off.dish.W == 0)
    recurrent_flag, scale = parse_recurrence_scale("scale_0.25")
    assert recurrent_flag is True and scale == 0.25
    with pytest.raises(ValueError, match="recurrence_scale"):
        parse_recurrence_scale(-0.1)


def test_independent_trials_reset_and_continuous_mode_carries_state():
    rng = np.random.default_rng(9)
    pulses = rng.uniform(0.0, 1.0, size=(4, 8, 8)).astype(np.float32)
    dish = _fast_dish(1.0, seed=2)

    first = dish.run(pulses[:2], continuous=False)
    second = dish.run(pulses[:2], continuous=False)
    np.testing.assert_array_equal(first.spikes, second.spikes)

    dish.reset()
    cont_a = dish.run(pulses[:2], continuous=True)
    state_after_first = {k: v.copy() for k, v in dish._state.items()}
    cont_b = dish.run(pulses[2:], continuous=True)
    assert dish._state is not None
    assert not np.allclose(state_after_first["v"], dish._state["v"])

    dish.reset()
    reset_b = dish.run(pulses[2:], continuous=False)
    assert reset_b.spikes.shape == cont_b.spikes.shape
    # Carrying membrane state changes the second pair relative to a fresh reset.
    assert not np.allclose(cont_b.spikes, reset_b.spikes)
    assert cont_a.continuous is True
    assert reset_b.continuous is False


def test_readouts_fit_on_training_rows_only():
    rng = np.random.default_rng(11)
    train_x = rng.normal(size=(30, 16)).astype(np.float32)
    held_x = rng.normal(size=(8, 16)).astype(np.float32)
    train_y = rng.normal(size=(30, 4)).astype(np.float32)
    held_y = rng.normal(size=(8, 4)).astype(np.float32)

    ridge = RidgeReadout(alpha=10.0, seed=0)
    ridge.fit(train_x, train_y)
    pred = ridge.predict(held_x)
    assert ridge.fit_split_ == "train"
    assert ridge.n_samples_fit_ == 30
    assert pred.shape == held_y.shape
    leaked = RidgeReadout(alpha=10.0, seed=0)
    leaked.fit(np.vstack([train_x, held_x]), np.vstack([train_y, held_y]))
    assert leaked.n_samples_fit_ == 38
    assert not np.allclose(ridge._fitted.model.coef_, leaked._fitted.model.coef_)

    labels = np.array([0, 1, 2] * 10, dtype=np.int64)
    cat = CategoryReadout(alpha=1.0, seed=0)
    cat.fit(train_x, labels)
    cat_pred = cat.predict(held_x)
    assert cat.fit_split_ == "train"
    assert cat.n_samples_fit_ == 30
    assert cat_pred.shape == (8,)
    assert set(np.unique(cat_pred)).issubset({0, 1, 2})


def test_pipeline_fit_run_end_to_end_pca_minmax_and_category():
    train = _toy_flat(72, dim=80, seed=12)
    held = _toy_flat(9, dim=80, seed=13)
    targets = np.linspace(0.0, 1.0, 72 * 3, dtype=np.float32).reshape(72, 3)
    labels = np.array([0, 1, 2] * 24, dtype=np.int64)

    dish = _fast_dish(0.25)
    pipeline = DishPipeline(
        visual_encoder=IdentityVisualEncoder(),
        pulse_encoder=PCAMinMaxPulseEncoder(n_frames=8, n_sites=8, seed=0),
        dish=dish,
        readout=RidgeReadout(alpha=10.0, seed=0),
    )
    with pytest.raises(RuntimeError, match="prior fit"):
        pipeline.run(held)
    pipeline.fit(train, targets)
    result = pipeline.run(held)
    assert pipeline.fit_split_ == "train"
    assert pipeline.n_samples_fit_ == 72
    assert pipeline.pulse_encoder.n_samples_fit_ == 72
    assert pipeline.readout.n_samples_fit_ == 72
    assert result.pulses.shape == (9, 8, 8)
    assert result.predictions.shape == (9, 3)
    assert result.spikes.shape[0] == 9

    cat_pipe = DishPipeline(
        visual_encoder=PixelPCAVisualEncoder(),
        pulse_encoder=build_pulse_encoder("pca_minmax", n_frames=8, n_sites=8, seed=0),
        dish=_fast_dish("connections_off"),
        readout=CategoryReadout(alpha=1.0, seed=0),
    )
    cat_pipe.fit(train, labels)
    cat_result = cat_pipe.run(held)
    assert cat_result.predictions.shape == (9,)
    assert cat_pipe.dish.recurrent is False


def test_pipeline_site_pulse_and_pca_spectrum_paths():
    maps = _toy_maps(72, seed=14)
    held = _toy_maps(7, seed=15)
    targets = np.arange(72, dtype=np.float32).reshape(72, 1)

    site_pipe = build_pipeline(
        visual="cached",
        pulse="site_pulse",
        readout="ridge",
        recurrence_scale=0.50,
        n_frames=8,
        n_sites=8,
        dish_config=default_dish_mapping(recurrence_scale=0.50),
        seed=0,
    )
    site_pipe.dish = _fast_dish(0.50)
    site_pipe.fit(maps, targets)
    site_out = site_pipe.run(held)
    assert site_out.pulses.shape == (7, 8, 8)
    assert site_pipe.pulse_encoder.fit_split_ == "train"
    assert site_pipe.dish.recurrence_scale == 0.50

    spec_pipe = DishPipeline(
        pulse_encoder=PCASpectrumPulseEncoder(
            n_frames=8, n_sites=8, mixing="dct", crosstalk_opt=True, seed=0
        ),
        dish=_fast_dish(1.0),
        readout=RidgeReadout(alpha=10.0),
    )
    spec_pipe.fit(maps.reshape(72, -1), targets)
    spec_out = spec_pipe.run(held.reshape(7, -1))
    assert spec_out.pulses.shape == (7, 8, 8)
    assert spec_pipe.pulse_encoder.pad_order is not None
    assert spec_pipe.pulse_encoder.pad_order.n_samples_fit_ == 72


def test_pipeline_fit_rejects_mismatched_target_rows():
    pipeline = DishPipeline(
        pulse_encoder=PCAMinMaxPulseEncoder(),
        dish=_fast_dish(),
        readout=RidgeReadout(),
        use_dish=False,
    )
    with pytest.raises(ValueError, match="train_targets"):
        pipeline.fit(_toy_flat(10), np.zeros((9, 2), dtype=np.float32))


def test_no_dish_pipeline_still_enforces_train_only_pulse_fit():
    train = _toy_flat(70, dim=80, seed=16)
    held = _toy_flat(4, dim=80, seed=17)
    targets = train[:, :2]
    pipeline = DishPipeline(
        pulse_encoder=PCAMinMaxPulseEncoder(n_frames=8, n_sites=8, seed=0),
        readout=RidgeReadout(alpha=1.0),
        use_dish=False,
    )
    pipeline.fit(train, targets)
    result = pipeline.run(held)
    assert result.spikes.shape == (4, 64)
    leaked = PCA(n_components=64, random_state=0).fit(np.vstack([train, held]))
    assert pipeline.pulse_encoder.transform_.pca.n_samples_ == 70
    assert not np.allclose(pipeline.pulse_encoder.transform_.pca.components_, leaked.components_)
