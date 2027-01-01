"""Unit tests for Round 3a fast diagnostic suite and Modal wiring."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.modal_app as modal_app
import scripts.run_modal as run_modal
from src.checkpoint import CheckpointStore
from src.config import load_config
from src.fast_ridge import EEGTargetSet, score_feature_matrix_targets
from src.round3a import PADS_K64, PADS_K128, _wrap_on_checkpoint, make_dish_config, simulate_dish_binned
from src.round3a_diagnostics import (
    audit_pulse_transforms,
    build_slot_permutation,
    compute_pad_geometry,
    compute_pulse_diagnostics,
    compute_raw_pca_spectrum,
    fit_k64_base_representation,
    fit_k128_pulse_layouts,
    fit_spectrum_whitening,
    plan_diagnostic_conditions,
    run_round3a_diagnostics_experiment,
)


def _fast_diag_config() -> dict:
    cfg = load_config(ROOT / "configs" / "round3a_diagnostics.yaml")
    cfg["dish"]["batch_size"] = 32
    cfg["dish"]["warmup_steps"] = 4
    cfg["dish"]["frame_steps"] = 4
    cfg["dish"]["response_steps"] = 8
    cfg["dish"]["n_bins"] = 2
    cfg["ridge"]["alpha_grid"] = [1.0, 10.0, 100.0, 1000.0]
    cfg["round3a_diagnostics"]["wiring_seeds"] = [0, 1]
    cfg["round3a_diagnostics"]["noise_seeds"] = [11]
    cfg["round3a_diagnostics"]["k128_crowding"]["vits_amp_sweep"] = [12.0, 36.0]
    cfg["round3a_diagnostics"]["k128_crowding"]["convnext_amp_sweep"] = [12.0]
    cfg["round3a_diagnostics"]["k128_crowding"]["temporal_8x16_encoders"] = ["dinov3_vits16"]
    cfg["round3a_diagnostics"]["k128_crowding"]["low_amp_k64_encoders"] = ["dinov3_vits16"]
    return cfg


def _make_coherent_synthetic_dataset(
    n_train: int = 160,
    n_test: int = 24,
    n_fit: int = 128,
    seed: int = 42,
) -> dict:
    """Build synthetic 4D (n, 2, 4, 24) maps with strong spatial coherence across the 8 sites."""
    rng = np.random.default_rng(seed)
    n_channels, n_win_times = 4, 5
    scene_dim = 12

    z_tr = rng.normal(size=(n_train, scene_dim)).astype(np.float32)
    z_te = rng.normal(size=(n_test, scene_dim)).astype(np.float32)

    # Shared scene projection broadcast across all 8 spatial sites -> realistic spatial coherence
    shared_vits = rng.normal(scale=0.8, size=(scene_dim, 24)).astype(np.float32)
    site_mod_vits = rng.normal(scale=0.25, size=(8, scene_dim, 24)).astype(np.float32)
    vits_tr = np.stack(
        [
            z_tr @ (shared_vits + site_mod_vits[s])
            + rng.normal(scale=0.2, size=(n_train, 24)).astype(np.float32)
            for s in range(8)
        ],
        axis=1,
    ).reshape(n_train, 2, 4, 24)
    vits_te = np.stack(
        [
            z_te @ (shared_vits + site_mod_vits[s])
            + rng.normal(scale=0.2, size=(n_test, 24)).astype(np.float32)
            for s in range(8)
        ],
        axis=1,
    ).reshape(n_test, 2, 4, 24)

    shared_conv = rng.normal(scale=0.6, size=(scene_dim, 24)).astype(np.float32)
    site_mod_conv = rng.normal(scale=0.35, size=(8, scene_dim, 24)).astype(np.float32)
    conv_tr = np.stack(
        [
            z_tr @ (shared_conv + site_mod_conv[s])
            + rng.normal(scale=0.6, size=(n_train, 24)).astype(np.float32)
            for s in range(8)
        ],
        axis=1,
    ).reshape(n_train, 2, 4, 24)
    conv_te = np.stack(
        [
            z_te @ (shared_conv + site_mod_conv[s])
            + rng.normal(scale=0.6, size=(n_test, 24)).astype(np.float32)
            for s in range(8)
        ],
        axis=1,
    ).reshape(n_test, 2, 4, 24)

    train_windows: dict[str, np.ndarray] = {}
    test_windows: dict[str, np.ndarray] = {}
    ceilings: dict[str, dict] = {}
    for idx, subj in enumerate(("sub-01", "sub-02")):
        w_eeg = rng.normal(scale=0.45, size=(scene_dim, n_channels * n_win_times)).astype(
            np.float32
        )
        noise_scale = 0.4 + 0.05 * idx
        train_windows[subj] = (
            z_tr @ w_eeg + rng.normal(scale=noise_scale, size=(n_train, n_channels * n_win_times))
        ).reshape(n_train, n_channels, n_win_times).astype(np.float64)
        test_windows[subj] = (
            z_te @ w_eeg + rng.normal(scale=noise_scale, size=(n_test, n_channels * n_win_times))
        ).reshape(n_test, n_channels, n_win_times).astype(np.float64)
        ceilings[subj] = {"ceiling": 0.72 + 0.03 * idx, "source": "synthetic"}

    return {
        "features": {
            "dinov3_vits16": (vits_tr.astype(np.float32), vits_te.astype(np.float32)),
            "dinov3_convnext_tiny": (conv_tr.astype(np.float32), conv_te.astype(np.float32)),
        },
        "train_windows": train_windows,
        "test_windows": test_windows,
        "ceilings": ceilings,
        "fit_idx": np.arange(0, n_fit, dtype=np.int64),
        "val_idx": np.arange(n_fit, n_train, dtype=np.int64),
    }


def test_diagnostics_config_and_pulse_transform_audit():
    cfg = load_config(ROOT / "configs" / "round3a_diagnostics.yaml")
    r3a_cfg = load_config(ROOT / "configs" / "round3a_carry.yaml")
    modal_cfg = yaml.safe_load((ROOT / "configs" / "modal.yaml").read_text(encoding="utf-8"))

    assert cfg["dataset"]["name"] == "things-eeg2"
    dcfg = cfg["round3a_diagnostics"]
    assert tuple(dcfg["pads_8"]) == PADS_K64
    assert tuple(dcfg["pads_16"]) == PADS_K128
    assert dcfg["k128_crowding"]["vits_amp_sweep"] == [12.0, 20.0, 28.0, 36.0]
    assert float(dcfg["k128_crowding"]["temporal_8x16_amplitude"]) == 36.0
    assert float(dcfg["k128_crowding"]["low_amp_k64_amplitude"]) == 12.0

    # Cache filenames match Round 3a / Round 2 so zero re-encoding occurs on Modal.
    for enc in ("dinov3_vits16", "dinov3_convnext_tiny"):
        assert (
            dcfg["finalists"][enc]["encoder"]["cache_filename"]
            == r3a_cfg["round3a"]["finalists"][enc]["encoder"]["cache_filename"]
        )

    # Full production plan has 18 conditions (8 Part 1 + 10 Part 2).
    specs = plan_diagnostic_conditions(cfg)
    keys = [s["condition_key"] for s in specs]
    assert len(keys) == len(set(keys)) == 18
    assert "dinov3_vits16_k64_base" in keys
    assert "dinov3_vits16_k64_perm_pad" in keys
    assert "dinov3_vits16_k64_perm_all64" in keys
    assert "dinov3_vits16_k64_whitened" in keys
    assert "dinov3_convnext_tiny_k64_whitened" in keys
    assert "dinov3_vits16_k128_8x16_amp36" in keys
    assert "dinov3_vits16_k128_16x8_amp12" in keys
    assert "dinov3_vits16_k128_16x8_amp20" in keys
    assert "dinov3_vits16_k128_16x8_amp28" in keys
    assert "dinov3_vits16_k128_16x8_amp36" in keys
    assert "dinov3_vits16_k64_8x8_amp12" in keys

    # Modal timeout & memory wired cleanly.
    assert int(modal_cfg["round3a_diagnostics_timeout_s"]) == 14400
    assert int(modal_cfg["round3a_diagnostics_memory_mb"]) == 32768

    # Programmatic pulse-transform audit identifies asymmetric modes & 16-pad crowding.
    audit = audit_pulse_transforms(cfg)
    assert audit["asymmetric_k64_modes"] is True
    assert audit["k64_pulse_modes_by_encoder"]["dinov3_vits16"] == "site_pulse_transform"
    assert audit["k64_pulse_modes_by_encoder"]["dinov3_convnext_tiny"] == "pca_minmax"
    finding_ids = {f["id"] for f in audit["findings"]}
    assert "asymmetric_k64_pulse_mode" in finding_ids
    assert "site_pulse_transform_axis_order" in finding_ids
    assert (
        audit["pad_geometry_16"]["mean_nearest_neighbor_coupling"]
        > audit["pad_geometry_8"]["mean_nearest_neighbor_coupling"]
    )
    assert (
        audit["pad_geometry_16"]["mean_total_crosstalk_per_pad"]
        > 2.0 * audit["pad_geometry_8"]["mean_total_crosstalk_per_pad"]
    )
    assert (
        audit["pad_geometry_16"]["mean_nearest_neighbor_distance"]
        < audit["pad_geometry_8"]["mean_nearest_neighbor_distance"]
    )

    # No stand-ins in diagnostic code.
    for path in (
        ROOT / "src" / "round3a_diagnostics.py",
        ROOT / "scripts" / "run_round3a_diagnostics.py",
    ):
        lowered = path.read_text(encoding="utf-8").lower()
        assert "mnist" not in lowered
        assert "load_digits" not in lowered


def test_predish_spectrum_and_pulse_diagnostics_capture_coherence_and_clipping():
    cfg = _fast_diag_config()
    ds = _make_coherent_synthetic_dataset(n_train=160, n_test=24)
    vits_tr, vits_te = ds["features"]["dinov3_vits16"]
    conv_tr, conv_te = ds["features"]["dinov3_convnext_tiny"]

    raw_sp = compute_raw_pca_spectrum(vits_tr, max_components=64, seed=0)
    assert raw_sp["fit_split"] == "train"
    assert raw_sp["n_components"] == 64
    ev = np.asarray(raw_sp["eigenvalues"])
    assert np.all(np.diff(ev) <= 1e-9)
    assert 1.0 <= raw_sp["participation_ratio_topk"] <= 64.0
    assert 0.0 < raw_sp["cumulative_variance_ratio_of_full"][-1] <= 1.0 + 1e-9

    site_rep = fit_k64_base_representation(
        "dinov3_vits16", vits_tr, vits_te, pulse_mode="site_pulse_transform", config=cfg
    )
    pca_rep = fit_k64_base_representation(
        "dinov3_convnext_tiny", conv_tr, conv_te, pulse_mode="pca_minmax", config=cfg
    )

    # Inject out-of-range test values to verify clipping rate detection.
    vits_te_extreme = vits_te * 6.0
    site_rep_ext = fit_k64_base_representation(
        "dinov3_vits16", vits_tr, vits_te_extreme, pulse_mode="site_pulse_transform", config=cfg
    )

    diag_site = compute_pulse_diagnostics(
        site_rep["train_pulses"], site_rep["test_pulses"], PADS_K64, pad_spread=0.18
    )
    diag_pca = compute_pulse_diagnostics(
        pca_rep["train_pulses"], pca_rep["test_pulses"], PADS_K64, pad_spread=0.18
    )
    diag_ext = compute_pulse_diagnostics(
        site_rep_ext["train_pulses"], site_rep_ext["test_pulses"], PADS_K64, pad_spread=0.18
    )

    # SitePulseTransform induces strong temporal autocorrelation across frames on the same pad,
    # whereas globally orthogonal pca_minmax has ~0 cross-frame temporal autocorrelation.
    assert diag_site["train"]["autocorrelation"]["temporal_lag1_corr"] > 0.30
    assert abs(diag_pca["train"]["autocorrelation"]["temporal_lag1_corr"]) < 0.15
    assert (
        diag_site["train"]["spectrum"]["participation_ratio"]
        < diag_pca["train"]["spectrum"]["participation_ratio"]
    )
    assert len(diag_site["train"]["autocorrelation"]["temporal_lag_curve"]) == 7
    assert diag_ext["test"]["marginals"]["frac_clipped"] > 0.15

    # Pad geometry sanity check
    g8 = compute_pad_geometry(PADS_K64, pad_spread=0.18)
    g16 = compute_pad_geometry(PADS_K128, pad_spread=0.18)
    assert g8["n_pads"] == 8 and g16["n_pads"] == 16
    assert g16["mean_nearest_neighbor_coupling"] > g8["mean_nearest_neighbor_coupling"]


def test_train_only_spectrum_whitening_equalizes_variance_without_test_leakage():
    cfg = _fast_diag_config()
    ds = _make_coherent_synthetic_dataset(n_train=180, n_test=24)
    vits_tr, vits_te = ds["features"]["dinov3_vits16"]
    vits_te_perturbed = vits_te * 40.0 + 123.0

    rep_a = fit_k64_base_representation(
        "dinov3_vits16", vits_tr, vits_te, pulse_mode="site_pulse_transform", config=cfg
    )
    rep_b = fit_k64_base_representation(
        "dinov3_vits16",
        vits_tr,
        vits_te_perturbed,
        pulse_mode="site_pulse_transform",
        config=cfg,
    )

    wt_a = fit_spectrum_whitening(
        rep_a["train_pre_minmax"],
        rep_a["train_pulses"],
        n_frames=8,
        n_sites=8,
        eps_rel=1e-6,
        max_sigma_cap=2.5,
    )
    wt_b = fit_spectrum_whitening(
        rep_b["train_pre_minmax"],
        rep_b["train_pulses"],
        n_frames=8,
        n_sites=8,
        eps_rel=1e-6,
        max_sigma_cap=2.5,
    )

    # Strictly train-only: perturbing test features leaves transform and train pulses bit-identical.
    assert wt_a.fit_split_ == "train"
    assert wt_a.n_samples_fit_ == 180
    np.testing.assert_allclose(wt_a.mean_, wt_b.mean_, atol=0.0)
    np.testing.assert_allclose(wt_a.whitening_matrix_, wt_b.whitening_matrix_, atol=0.0)
    tr_white_a = wt_a.transform(rep_a["train_pre_minmax"])
    tr_white_b = wt_b.transform(rep_b["train_pre_minmax"])
    te_white_a = wt_a.transform(rep_a["test_pre_minmax"])
    np.testing.assert_allclose(tr_white_a, tr_white_b, atol=0.0)

    # Full 64-dim subspace preserved.
    assert np.linalg.matrix_rank(wt_a.whitening_matrix_) == 64

    # Exact pre-clip ZCA variance equalization: Cov(Z_train) ~ I_64 (up to tiny eps_rel).
    z_tr = wt_a.transform_whitened(rep_a["train_pre_minmax"])
    cov_z = np.cov(z_tr, rowvar=False)
    np.testing.assert_allclose(cov_z, np.eye(64), atol=5e-3)

    # Post-mapping pulses lie in [0, 1] and dramatically flatten effective rank (PR).
    assert tr_white_a.shape == (180, 8, 8)
    assert te_white_a.shape == (24, 8, 8)
    assert float(tr_white_a.min()) >= 0.0 and float(tr_white_a.max()) <= 1.0
    assert float(te_white_a.min()) >= 0.0 and float(te_white_a.max()) <= 1.0

    diag_base = compute_pulse_diagnostics(
        rep_a["train_pulses"], rep_a["test_pulses"], PADS_K64, pad_spread=0.18
    )
    diag_white = compute_pulse_diagnostics(
        tr_white_a, te_white_a, PADS_K64, pad_spread=0.18
    )
    assert diag_white["train"]["spectrum"]["participation_ratio"] > 58.0
    assert (
        diag_white["train"]["spectrum"]["participation_ratio"]
        > 2.0 * diag_base["train"]["spectrum"]["participation_ratio"]
    )


def test_slot_permutation_invariance_of_no_dish_ridge_r():
    cfg = _fast_diag_config()
    ds = _make_coherent_synthetic_dataset(n_train=160, n_test=24, n_fit=128)
    vits_tr, vits_te = ds["features"]["dinov3_vits16"]

    rep = fit_k64_base_representation(
        "dinov3_vits16", vits_tr, vits_te, pulse_mode="site_pulse_transform", config=cfg
    )
    base_tr, base_te = rep["train_pulses"], rep["test_pulses"]

    perm_pad = build_slot_permutation(mode="pad_only", n_frames=8, n_sites=8, seed=3101)
    perm_all = build_slot_permutation(mode="all_slots", n_frames=8, n_sites=8, seed=3102)
    assert not np.array_equal(perm_pad.permutation, np.arange(8))
    assert not np.array_equal(perm_all.permutation, np.arange(64))

    pad_tr, pad_te = perm_pad.transform(base_tr), perm_pad.transform(base_te)
    all_tr, all_te = perm_all.transform(base_tr), perm_all.transform(base_te)

    # Diagnostic properties: both preserve PR; pad_only preserves temporal lag-1; all_slots breaks it.
    d_base = compute_pulse_diagnostics(base_tr, base_te, PADS_K64)
    d_pad = compute_pulse_diagnostics(pad_tr, pad_te, PADS_K64)
    d_all = compute_pulse_diagnostics(all_tr, all_te, PADS_K64)

    assert d_pad["train"]["spectrum"]["participation_ratio"] == pytest.approx(
        d_base["train"]["spectrum"]["participation_ratio"], rel=1e-9
    )
    assert d_all["train"]["spectrum"]["participation_ratio"] == pytest.approx(
        d_base["train"]["spectrum"]["participation_ratio"], rel=1e-9
    )
    assert d_pad["train"]["autocorrelation"]["temporal_lag1_corr"] == pytest.approx(
        d_base["train"]["autocorrelation"]["temporal_lag1_corr"], abs=1e-12
    )
    assert (
        abs(d_all["train"]["autocorrelation"]["temporal_lag1_corr"])
        < 0.5 * d_base["train"]["autocorrelation"]["temporal_lag1_corr"]
    )

    # Exact invariance of no-dish PrecomputedRidge EEG r and chosen alpha across all targets.
    targets = [
        EEGTargetSet(
            name=s,
            train_window=ds["train_windows"][s],
            test_window=ds["test_windows"][s],
        )
        for s in ("sub-01", "sub-02")
    ]
    alpha_grid = cfg["ridge"]["alpha_grid"]

    scores_base = score_feature_matrix_targets(
        base_tr.reshape(len(base_tr), -1),
        base_te.reshape(len(base_te), -1),
        targets,
        ds["fit_idx"],
        ds["val_idx"],
        alpha_grid,
        device="cpu",
    )
    scores_pad = score_feature_matrix_targets(
        pad_tr.reshape(len(pad_tr), -1),
        pad_te.reshape(len(pad_te), -1),
        targets,
        ds["fit_idx"],
        ds["val_idx"],
        alpha_grid,
        device="cpu",
    )
    scores_all = score_feature_matrix_targets(
        all_tr.reshape(len(all_tr), -1),
        all_te.reshape(len(all_te), -1),
        targets,
        ds["fit_idx"],
        ds["val_idx"],
        alpha_grid,
        device="cpu",
    )

    for subj in ("sub-01", "sub-02"):
        assert scores_pad[subj]["alpha"] == scores_base[subj]["alpha"]
        assert scores_all[subj]["alpha"] == scores_base[subj]["alpha"]
        assert scores_pad[subj]["eeg_r"] == pytest.approx(scores_base[subj]["eeg_r"], abs=1e-10)
        assert scores_all[subj]["eeg_r"] == pytest.approx(scores_base[subj]["eeg_r"], abs=1e-10)


def test_k128_8x16_temporal_frame_encoding_matches_16x8_no_dish_and_runs_dish():
    cfg = _fast_diag_config()
    ds = _make_coherent_synthetic_dataset(n_train=160, n_test=24, n_fit=128)
    vits_tr, vits_te = ds["features"]["dinov3_vits16"]
    vits_te_perturbed = vits_te * 25.0 - 50.0

    layouts_a = fit_k128_pulse_layouts("dinov3_vits16", vits_tr, vits_te, config=cfg)
    layouts_b = fit_k128_pulse_layouts(
        "dinov3_vits16", vits_tr, vits_te_perturbed, config=cfg
    )
    tr_8x16, te_8x16 = layouts_a["8x16"]
    tr_16x8, te_16x8 = layouts_a["16x8"]

    # Strictly train-only & exact shapes.
    assert layouts_a["meta"]["fit_split"] == "train"
    assert tr_8x16.shape == (160, 16, 8)
    assert te_8x16.shape == (24, 16, 8)
    assert tr_16x8.shape == (160, 8, 16)
    assert te_16x8.shape == (24, 8, 16)
    np.testing.assert_allclose(tr_8x16, layouts_b["8x16"][0], atol=0.0)

    # Identical flattened 128-dim pulse vector -> identical no-dish EEG r.
    np.testing.assert_array_equal(tr_8x16.reshape(160, 128), tr_16x8.reshape(160, 128))
    np.testing.assert_array_equal(te_8x16.reshape(24, 128), te_16x8.reshape(24, 128))

    target = EEGTargetSet(
        name="sub-01",
        train_window=ds["train_windows"]["sub-01"],
        test_window=ds["test_windows"]["sub-01"],
    )
    nd_8x16 = score_feature_matrix_targets(
        tr_8x16.reshape(160, 128),
        te_8x16.reshape(24, 128),
        [target],
        ds["fit_idx"],
        ds["val_idx"],
        cfg["ridge"]["alpha_grid"],
        device="cpu",
    )["sub-01"]
    nd_16x8 = score_feature_matrix_targets(
        tr_16x8.reshape(160, 128),
        te_16x8.reshape(24, 128),
        [target],
        ds["fit_idx"],
        ds["val_idx"],
        cfg["ridge"]["alpha_grid"],
        device="cpu",
    )["sub-01"]
    assert nd_8x16["eeg_r"] == pytest.approx(nd_16x8["eeg_r"], abs=1e-12)

    # Dish simulation accepts (batch, 16, 8) on 8 pads (PADS_K64) and returns (batch, 16 + n_bins, 256).
    dcfg_8x16 = make_dish_config(
        cfg, wiring_seed=0, noise_seed=11, pulse_amplitude=36.0, recurrent=True
    )
    binned_8x16, fire_8x16 = simulate_dish_binned(
        dcfg_8x16, te_8x16[:8], PADS_K64, record_mode="both", device="cpu"
    )
    assert binned_8x16.shape == (8, 16 + int(cfg["dish"]["n_bins"]), 256)
    assert np.isfinite(fire_8x16) and fire_8x16 > 0.0

    # 16-pad amplitude sweep increases firing monotonically from amp=12 -> amp=36.
    fires_16x8 = []
    for amp in (12.0, 20.0, 28.0, 36.0):
        dcfg_16 = make_dish_config(
            cfg, wiring_seed=0, noise_seed=11, pulse_amplitude=amp, recurrent=True
        )
        b16, f16 = simulate_dish_binned(
            dcfg_16, te_16x8[:8], PADS_K128, record_mode="both", device="cpu"
        )
        assert b16.shape == (8, 8 + int(cfg["dish"]["n_bins"]), 256)
        fires_16x8.append(f16)
    assert fires_16x8[-1] > fires_16x8[0]


def test_end_to_end_diagnostics_runner_checkpoint_resume_and_spike_reuse(tmp_path):
    cfg = _fast_diag_config()
    ds = _make_coherent_synthetic_dataset(n_train=150, n_test=20, n_fit=120, seed=99)

    results_dir = tmp_path / "results" / "round3"
    r1_spikes_dir = tmp_path / "results" / "round1" / "spikes"
    r3a_spikes_dir = tmp_path / "results" / "round3" / "round3a_spikes"
    r1_spikes_dir.mkdir(parents=True, exist_ok=True)
    r3a_spikes_dir.mkdir(parents=True, exist_ok=True)

    # Pre-populate one Round 1 cached spike pair (for dinov3_vits16_k64_base w0_n11)
    # and one Round 3a cached spike pair (for dinov3_convnext_tiny_k64_base w0_n11).
    vits_rep = fit_k64_base_representation(
        "dinov3_vits16",
        ds["features"]["dinov3_vits16"][0],
        ds["features"]["dinov3_vits16"][1],
        pulse_mode="site_pulse_transform",
        config=cfg,
    )
    conv_rep = fit_k64_base_representation(
        "dinov3_convnext_tiny",
        ds["features"]["dinov3_convnext_tiny"][0],
        ds["features"]["dinov3_convnext_tiny"][1],
        pulse_mode="pca_minmax",
        config=cfg,
    )
    dcfg_on = make_dish_config(
        cfg, wiring_seed=0, noise_seed=11, pulse_amplitude=36.0, recurrent=True
    )
    v_tr_sp, _ = simulate_dish_binned(
        dcfg_on, vits_rep["train_pulses"], PADS_K64, record_mode="both", device="cpu"
    )
    v_te_sp, _ = simulate_dish_binned(
        dcfg_on, vits_rep["test_pulses"], PADS_K64, record_mode="both", device="cpu"
    )
    np.save(r1_spikes_dir / "full_connections_on_dino_w0_n11_train.npy", v_tr_sp)
    np.save(r1_spikes_dir / "full_connections_on_dino_w0_n11_test.npy", v_te_sp)

    c_tr_sp, _ = simulate_dish_binned(
        dcfg_on, conv_rep["train_pulses"], PADS_K64, record_mode="both", device="cpu"
    )
    c_te_sp, _ = simulate_dish_binned(
        dcfg_on, conv_rep["test_pulses"], PADS_K64, record_mode="both", device="cpu"
    )
    np.save(
        r3a_spikes_dir / "dinov3_convnext_tiny_k64_connections_on_w0_n11_train.npy",
        c_tr_sp,
    )
    np.save(
        r3a_spikes_dir / "dinov3_convnext_tiny_k64_connections_on_w0_n11_test.npy",
        c_te_sp,
    )

    commits_run1: list[dict] = []
    # Use a 1-arg dict callback (same signature as _make_checkpoint_committer).
    summary1 = run_round3a_diagnostics_experiment(
        config=cfg,
        feature_loader=lambda name: ds["features"][name],
        loaded_subjects=["sub-01", "sub-02"],
        excluded_subjects=[],
        train_windows=ds["train_windows"],
        test_windows=ds["test_windows"],
        ceilings_resolved=ds["ceilings"],
        fit_idx=ds["fit_idx"],
        val_idx=ds["val_idx"],
        results_dir=results_dir,
        round1_spikes_dir=r1_spikes_dir,
        round3a_spikes_dir=r3a_spikes_dir,
        device="cpu",
        on_checkpoint=lambda info=None: commits_run1.append(info or {}),
    )

    # Compact fast config has 8 (Part 1) + 5 (Part 2) = 13 conditions.
    # Units = 1 predish + 13 * (1 no_dish + 2 modes * 2 seeds) = 1 + 65 = 66 units.
    assert summary1["status"] == "completed"
    assert len(summary1["conditions"]) == 13
    assert summary1["completed_units"] == 66
    assert summary1["total_units"] == 66
    # 66 units + 1 __complete__ = 67 commits.
    assert len(commits_run1) == 67

    # Verify Round 1 and Round 3a spike reuse & save_new_spikes=False leaves no new spike dumps.
    ckpt_dir = results_dir / "round3a_diagnostics_checkpoints"
    v_ckpt = json.loads(
        (ckpt_dir / "dish_dinov3_vits16_k64_base_connections_on_w0_n11.json").read_text(
            encoding="utf-8"
        )
    )["payload"]
    c_ckpt = json.loads(
        (
            ckpt_dir / "dish_dinov3_convnext_tiny_k64_base_connections_on_w0_n11.json"
        ).read_text(encoding="utf-8")
    )["payload"]
    assert v_ckpt["reused_spikes"] is True and v_ckpt["cache_source"] == "round1_cache"
    assert c_ckpt["reused_spikes"] is True and c_ckpt["cache_source"] == "round3a_cache"
    assert not (results_dir / "round3a_diagnostics_spikes").exists()

    # Verify outputs: DIAGNOSTICS.md, round3a_diagnostics.json, diagnostics_progress.md.
    diag_md = (results_dir / "DIAGNOSTICS.md").read_text(encoding="utf-8")
    assert "Pulse-Transform & Electrode-Geometry Audit" in diag_md
    assert "Part 1A: Pre-Dish Representation & Pulse Diagnostics" in diag_md
    assert "Part 1B: `k = 64` Causal Mechanism Ablations" in diag_md
    assert "Part 2: `k = 128` SNR & Electrode-Crowding Diagnostics" in diag_md
    progress_md = (results_dir / "diagnostics_progress.md").read_text(encoding="utf-8")
    assert "66/66" in progress_md
    assert (results_dir / "round3a_diagnostics.json").is_file()

    # Verify no-dish permutation invariance in the summary itself.
    v_base_nd = summary1["conditions"]["dinov3_vits16_k64_base"]["mean_across_subjects"][
        "no_dish_eeg_r"
    ]
    v_pad_nd = summary1["conditions"]["dinov3_vits16_k64_perm_pad"]["mean_across_subjects"][
        "no_dish_eeg_r"
    ]
    v_all_nd = summary1["conditions"]["dinov3_vits16_k64_perm_all64"]["mean_across_subjects"][
        "no_dish_eeg_r"
    ]
    assert v_pad_nd == pytest.approx(v_base_nd, abs=1e-10)
    assert v_all_nd == pytest.approx(v_base_nd, abs=1e-10)

    # Simulate preemption: delete 2 checkpoints and resume.
    deleted = [
        ckpt_dir / "dish_dinov3_vits16_k64_whitened_connections_on_w1_n11.json",
        ckpt_dir / "dish_dinov3_vits16_k128_8x16_amp36_connections_off_w0_n11.json",
    ]
    for path in deleted:
        assert path.is_file()
        path.unlink()

    commits_run2: list[str] = []
    summary2 = run_round3a_diagnostics_experiment(
        config=cfg,
        feature_loader=lambda name: ds["features"][name],
        loaded_subjects=["sub-01", "sub-02"],
        excluded_subjects=[],
        train_windows=ds["train_windows"],
        test_windows=ds["test_windows"],
        ceilings_resolved=ds["ceilings"],
        fit_idx=ds["fit_idx"],
        val_idx=ds["val_idx"],
        results_dir=results_dir,
        round1_spikes_dir=r1_spikes_dir,
        round3a_spikes_dir=r3a_spikes_dir,
        device="cpu",
        on_checkpoint=lambda k, _p: commits_run2.append(k),
    )
    assert commits_run2 == [
        "dish_dinov3_vits16_k64_whitened_connections_on_w1_n11",
        "dish_dinov3_vits16_k128_8x16_amp36_connections_off_w0_n11",
        "__complete__",
    ]
    for ckey in summary1["conditions"]:
        for subj in ("sub-01", "sub-02"):
            s1 = summary1["conditions"][ckey]["per_subject"][subj]
            s2 = summary2["conditions"][ckey]["per_subject"][subj]
            assert s2["no_dish_eeg_r"] == pytest.approx(s1["no_dish_eeg_r"], abs=1e-12)
            assert s2["connections_on_eeg_r"] == pytest.approx(
                s1["connections_on_eeg_r"], abs=1e-12
            )
            assert s2["connections_off_eeg_r"] == pytest.approx(
                s1["connections_off_eeg_r"], abs=1e-12
            )

    # Full resume with all checkpoints intact emits only __complete__.
    commits_run3: list[str] = []
    summary3 = run_round3a_diagnostics_experiment(
        config=cfg,
        feature_loader=lambda name: ds["features"][name],
        loaded_subjects=["sub-01", "sub-02"],
        excluded_subjects=[],
        train_windows=ds["train_windows"],
        test_windows=ds["test_windows"],
        ceilings_resolved=ds["ceilings"],
        fit_idx=ds["fit_idx"],
        val_idx=ds["val_idx"],
        results_dir=results_dir,
        round1_spikes_dir=r1_spikes_dir,
        round3a_spikes_dir=r3a_spikes_dir,
        device="cpu",
        on_checkpoint=lambda k, _p: commits_run3.append(k),
    )
    assert commits_run3 == ["__complete__"]
    assert summary3["completed_units"] == 66


def test_modal_run_round3a_diagnostics_wiring_and_checkpoint_callback_signature(
    tmp_path, monkeypatch, capsys
):
    import torch

    # 1. scripts/run_modal.py exposes round3a_diagnostics with --detach.
    recorded_cmds: list[list[str]] = []
    monkeypatch.setattr(run_modal, "_ensure_auth", lambda: None)
    monkeypatch.setattr(run_modal, "_modal_bin", lambda: "/fake/modal")
    monkeypatch.setattr(
        run_modal.subprocess,
        "run",
        lambda cmd, check, cwd, env: recorded_cmds.append(list(cmd)),
    )
    monkeypatch.setattr(sys, "argv", ["run_modal.py", "round3a_diagnostics"])
    run_modal.main()
    assert len(recorded_cmds) == 1
    assert recorded_cmds[0][:3] == ["/fake/modal", "run", "--detach"]
    assert recorded_cmds[0][recorded_cmds[0].index("--action") + 1] == "round3a_diagnostics"

    # 2. scripts/modal_app.py main(action="round3a_diagnostics") spawns detached run_round3a_diagnostics.
    spawned: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(
            modal_app,
            "run_round3a_diagnostics",
            SimpleNamespace(
                spawn=lambda: (
                    spawned.append("run_round3a_diagnostics")
                    or SimpleNamespace(object_id="fc-run_round3a_diagnostics-555")
                )
            ),
        )
        mp.setattr(modal_app, "app", SimpleNamespace(app_id="ap-diag-test"))
        capsys.readouterr()
        modal_app.main.info.raw_f(action="round3a_diagnostics")
        out = capsys.readouterr().out
        payload = json.loads(out[out.index("{") : out.rindex("}") + 1])
    assert spawned == ["run_round3a_diagnostics"]
    assert payload["function"] == "run_round3a_diagnostics"
    assert payload["call_id"] == "fc-run_round3a_diagnostics-555"
    assert payload["status"] == "spawned"

    # 3. Verify _make_checkpoint_committer("round3a_diagnostics") works end-to-end inside
    #    CheckpointStore via _wrap_on_checkpoint without TypeError.
    vol = tmp_path / "vol"
    (vol / "data" / "extracted" / "training_images").mkdir(parents=True)
    (vol / "data" / "extracted" / "test_images").mkdir(parents=True)
    (vol / "data" / "raw").mkdir(parents=True)
    (vol / "data" / "raw" / "image_metadata.npy").write_bytes(b"ok")
    (vol / "data" / "weights").mkdir(parents=True)
    (vol / "data" / "weights" / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth").write_bytes(
        b"w"
    )
    (vol / "data" / "cache").mkdir(parents=True)
    (vol / "data" / "cache" / "train_dinov3_convnext_tiny_stage2_pool2x4.npy").write_bytes(
        b"c"
    )
    (vol / "data" / "cache" / "test_dinov3_convnext_tiny_stage2_pool2x4.npy").write_bytes(
        b"c"
    )
    for idx in range(1, 11):
        sdir = vol / "data" / "extracted" / f"sub-{idx:02d}"
        sdir.mkdir(parents=True)
        (sdir / "preprocessed_eeg_training.npy").write_bytes(b"tr")
        (sdir / "preprocessed_eeg_test.npy").write_bytes(b"te")

    remote = tmp_path / "remote"
    (remote / "configs").mkdir(parents=True)
    (remote / "configs" / "round3a_diagnostics.yaml").write_text(
        (ROOT / "configs" / "round3a_diagnostics.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    events: list[str] = []

    class FakeVolume:
        def reload(self):
            events.append("reload")

        def commit(self):
            events.append("commit")

    monkeypatch.setattr(modal_app, "volume", FakeVolume())
    monkeypatch.setattr(modal_app, "VOLUME_MOUNT", str(vol))
    monkeypatch.setattr(modal_app, "REMOTE_ROOT", str(remote))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _i=0: "NVIDIA A10G (mock)")

    import scripts.run_round3a_diagnostics as diag_script

    def fake_run_round3a_diagnostics(*, config_path, device="auto", on_checkpoint=None):
        loaded = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        assert loaded["encoder"]["device"] == "cuda"
        assert loaded["paths"]["project_root"] == str(remote)
        assert device == "cuda"
        assert on_checkpoint is not None
        # Exercise the real CheckpointStore + _wrap_on_checkpoint path with the Modal committer.
        store = CheckpointStore(
            tmp_path / "mock_ckpts",
            progress_path=tmp_path / "mock_progress.md",
            total_units=2,
            on_checkpoint=_wrap_on_checkpoint(on_checkpoint),
        )
        store.save("predish_diagnostics", {"ok": True})
        store.save("no_dish_dinov3_vits16_k64_base", {"ok": True})
        out_dir = Path(remote) / "results" / "round3"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "DIAGNOSTICS.md").write_text("# Diagnostics\n", encoding="utf-8")
        (out_dir / "round3a_diagnostics.json").write_text("{}\n", encoding="utf-8")
        return {
            "status": "completed",
            "conditions": {"a": {}, "b": {}},
            "completed_units": 2,
            "total_units": 2,
        }

    monkeypatch.setattr(
        diag_script, "run_round3a_diagnostics", fake_run_round3a_diagnostics
    )
    capsys.readouterr()
    res = modal_app.run_round3a_diagnostics.local()
    out_log = capsys.readouterr().out

    assert events == ["reload", "commit", "commit", "commit"]
    assert "round3a_diagnostics" in out_log
    assert "predish_diagnostics" in out_log
    assert res["status"] == "completed"
    assert res["n_conditions"] == 2
    assert res["diagnostics_md_written"] is True
    assert res["diagnostics_json_written"] is True
