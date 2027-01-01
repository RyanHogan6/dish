"""Unit tests for Round 4 concentrated pulse packaging, crosstalk-aware pads, and 8x16 runner."""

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
from src.config import load_config
from src.fast_ridge import EEGTargetSet, score_feature_matrix_targets
from src.round3a import PADS_K64, PADS_K128
from src.round4_packaging import (
    PADS_8,
    audit_pads8_perm_pad_mechanism,
    build_round4_condition_pulses,
    build_round4_condition_specs,
    compute_pad_channel_weights,
    compute_pad_crosstalk_matrices,
    compute_round4_pulse_diagnostics,
    fit_crosstalk_aware_pad_order,
    fit_pca_spectrum_transform,
    fit_site_pulse_8x16_transform,
    render_round4_markdown,
    run_round4_packaging_experiment,
    solve_spectrum_gamma_for_target_pr,
)
from src.spatiotemporal import fit_site_pulse_transform


def _make_correlated_patch_maps(
    n_train: int,
    n_test: int,
    *,
    rows: int = 2,
    cols: int = 4,
    channels: int = 32,
    alpha: float = 0.95,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build synthetic 4D patch maps with realistic spatial correlation and power-law PC spectrum."""
    rng = np.random.default_rng(seed)
    n_total = n_train + n_test
    n_sites = rows * cols
    latent_dim = min(channels, 24)

    # Power-law shared semantic factors across spatial sites + site-specific modulations
    eig = np.arange(1, latent_dim + 1, dtype=np.float64) ** (-alpha)
    shared = rng.standard_normal((n_total, latent_dim)) * np.sqrt(eig)
    site_mod = rng.standard_normal((n_total, n_sites, latent_dim)) * (0.35 * np.sqrt(eig))
    # Random orthonormal projection into channel space
    q_mat, _ = np.linalg.qr(rng.standard_normal((channels, latent_dim)))
    site_feats = (shared[:, None, :] + site_mod) @ q_mat.T
    site_feats += rng.normal(scale=0.05, size=site_feats.shape)
    maps = site_feats.reshape(n_total, rows, cols, channels).astype(np.float32)

    return (
        maps[:n_train],
        maps[n_train:],
        shared[:n_train].astype(np.float32),
        shared[n_train:].astype(np.float32),
    )


def _mini_config(tmp_path: Path) -> dict:
    cfg = load_config(ROOT / "configs" / "round4_packaging.yaml")
    cfg["_root"] = str(tmp_path)
    cfg["paths"]["project_root"] = str(tmp_path)
    cfg["dish"]["grid_rows"] = 8
    cfg["dish"]["grid_cols"] = 8
    cfg["dish"]["warmup_steps"] = 2
    cfg["dish"]["frame_steps"] = 2
    cfg["dish"]["response_steps"] = 4
    cfg["dish"]["n_bins"] = 2
    cfg["dish"]["batch_size"] = 32
    cfg["ridge"]["alpha_grid"] = [1.0, 10.0, 100.0]
    cfg["round4_packaging"]["wiring_seeds"] = [0, 1]
    cfg["round4_packaging"]["noise_seeds"] = [11]
    cfg["round4_packaging"]["save_new_spikes"] = False
    return cfg


# ---------------------------------------------------------------------------
# 1. Crosstalk-aware / max-separation pad assignment tests
# ---------------------------------------------------------------------------


def test_pads8_audit_and_crosstalk_aware_pad_order_maximally_separates_top_channels():
    audit = audit_pads8_perm_pad_mechanism(PADS_8, pad_spread=0.18, perm_pad_seed=3101)
    assert audit["default"]["top4_max_pad_overlap"] == pytest.approx(0.730, abs=0.005)
    assert audit["perm_pad_seed_3101"]["top4_max_pad_overlap"] < audit["default"]["top4_max_pad_overlap"]
    assert audit["crosstalk_opt"]["top4_max_pad_overlap"] < 0.01
    assert set(audit["crosstalk_opt"]["top_channel_pad_indices"]) == {9, 14, 46, 49}
    assert (
        audit["crosstalk_opt"]["weighted_neuron_crosstalk"]
        < audit["perm_pad_seed_3101"]["weighted_neuron_crosstalk"]
        < audit["default"]["weighted_neuron_crosstalk"]
    )

    # Fit on synthetic pulses where pad 0..7 have strictly decaying variance
    rng = np.random.default_rng(7)
    weights_true = np.array([1.0 / (i + 1) for i in range(8)], dtype=np.float32)
    train_p = np.clip(0.5 + 0.12 * rng.standard_normal((120, 8, 8)) * weights_true, 0.0, 1.0).astype(
        np.float32
    )
    test_p = np.clip(0.5 + 0.12 * rng.standard_normal((30, 8, 8)) * weights_true, 0.0, 1.0).astype(
        np.float32
    )

    order1 = fit_crosstalk_aware_pad_order(train_p, PADS_8, pad_spread=0.18)
    order2 = fit_crosstalk_aware_pad_order(train_p, PADS_8, pad_spread=0.18)
    assert np.array_equal(order1.permutation, order2.permutation)
    assert order1.fit_split_ == "train"
    assert order1.n_samples_fit_ == 120
    assert sorted(order1.permutation.tolist()) == list(range(8))
    assert (
        order1.optimized_metrics["weighted_neuron_crosstalk"]
        < order1.default_metrics["weighted_neuron_crosstalk"]
    )
    assert order1.optimized_metrics["top4_max_pad_overlap"] < 0.01
    assert set(order1.optimized_metrics["top_channel_pad_indices"]) == {9, 14, 46, 49}

    # Applying the permutation must preserve PR, top-8 var, lag-1 autocorr, clipping, and no-dish Ridge r
    tr_opt = order1.transform(train_p)
    te_opt = order1.transform(test_p)
    assert tr_opt.shape == train_p.shape
    assert te_opt.shape == test_p.shape

    d_base = compute_round4_pulse_diagnostics(train_p, test_p, PADS_8, pad_spread=0.18)
    d_opt = compute_round4_pulse_diagnostics(tr_opt, te_opt, PADS_8, pad_spread=0.18)
    assert d_opt["train"]["participation_ratio"] == pytest.approx(
        d_base["train"]["participation_ratio"], abs=1e-6
    )
    assert d_opt["train"]["top8_var_share"] == pytest.approx(
        d_base["train"]["top8_var_share"], abs=1e-6
    )
    assert d_opt["train"]["temporal_lag1_corr"] == pytest.approx(
        d_base["train"]["temporal_lag1_corr"], abs=1e-6
    )
    assert d_opt["test"]["frac_clipped"] == pytest.approx(
        d_base["test"]["frac_clipped"], abs=1e-9
    )
    assert (
        d_opt["train"]["weighted_neuron_crosstalk"]
        < d_base["train"]["weighted_neuron_crosstalk"]
    )

    # No-dish Ridge invariance under pure pad permutation
    w_y = rng.normal(scale=0.25, size=(64, 12))
    y_tr = (train_p.reshape(120, -1) @ w_y + rng.normal(scale=0.2, size=(120, 12))).reshape(120, 3, 4)
    y_te = (test_p.reshape(30, -1) @ w_y + rng.normal(scale=0.2, size=(30, 12))).reshape(30, 3, 4)
    tgt = [EEGTargetSet(name="sub-01", train_window=y_tr, test_window=y_te)]
    fit_idx = np.arange(90, dtype=np.int64)
    val_idx = np.arange(90, 120, dtype=np.int64)
    s_base = score_feature_matrix_targets(
        train_p.reshape(120, -1), test_p.reshape(30, -1), tgt, fit_idx, val_idx, [1.0, 10.0, 100.0], device="cpu"
    )["sub-01"]
    s_opt = score_feature_matrix_targets(
        tr_opt.reshape(120, -1), te_opt.reshape(30, -1), tgt, fit_idx, val_idx, [1.0, 10.0, 100.0], device="cpu"
    )["sub-01"]
    assert s_opt["eeg_r"] == pytest.approx(s_base["eeg_r"], abs=1e-5)


def test_crosstalk_aware_pad_order_greedy_2opt_fallback_for_16_pads():
    rng = np.random.default_rng(19)
    weights = np.array([1.0 / (i + 1) for i in range(16)], dtype=np.float32)
    train_p = np.clip(0.5 + 0.12 * rng.standard_normal((80, 8, 16)) * weights, 0.0, 1.0).astype(
        np.float32
    )
    order1 = fit_crosstalk_aware_pad_order(train_p, PADS_K128, pad_spread=0.18)
    order2 = fit_crosstalk_aware_pad_order(train_p, PADS_K128, pad_spread=0.18)
    assert np.array_equal(order1.permutation, order2.permutation)
    assert sorted(order1.permutation.tolist()) == list(range(16))
    assert (
        order1.optimized_metrics["weighted_neuron_crosstalk"]
        < order1.default_metrics["weighted_neuron_crosstalk"]
    )


# ---------------------------------------------------------------------------
# 2. SitePulse8x16Transform tests
# ---------------------------------------------------------------------------


def test_site_pulse_8x16_shapes_equivalence_and_train_only_fit():
    tr_maps, te_maps, _, _ = _make_correlated_patch_maps(120, 24, rows=2, cols=4, channels=32)

    # 8x8 reduction must match SitePulseTransform bit-for-bit
    cfg = load_config(ROOT / "configs" / "round4_packaging.yaml")
    ref_8x8 = fit_site_pulse_transform(tr_maps, cfg)
    gen_8x8 = fit_site_pulse_8x16_transform(tr_maps, n_frames=8, n_pads=8, seed=int(cfg["seed"]))
    assert np.allclose(gen_8x8.transform(tr_maps), ref_8x8.transform(tr_maps), atol=1e-6)
    assert np.allclose(gen_8x8.transform(te_maps), ref_8x8.transform(te_maps), atol=1e-6)

    # 8x16 (k=128) on cached 2x4 maps -> 2 bands x 8 sites x 8 pads = (N, 16, 8)
    tfm_16 = fit_site_pulse_8x16_transform(tr_maps, n_frames=16, n_pads=8, seed=0)
    assert tfm_16.n_spatial_sites == 8
    assert tfm_16.n_bands == 2
    assert tfm_16.n_pcs == 16
    assert tfm_16.fit_split_ == "train"
    assert tfm_16.n_samples_fit_ == 120

    tr_p = tfm_16.transform(tr_maps)
    te_p = tfm_16.transform(te_maps)
    assert tr_p.shape == (120, 16, 8)
    assert te_p.shape == (24, 16, 8)
    assert float(tr_p.min()) >= 0.0 and float(tr_p.max()) <= 1.0
    assert float(te_p.min()) >= 0.0 and float(te_p.max()) <= 1.0

    # Concentrated PR (<< 128) and strong positive lag-1 temporal correlation
    diag = compute_round4_pulse_diagnostics(tr_p, te_p, PADS_8)
    assert diag["train"]["participation_ratio"] < 55.0
    assert diag["train"]["temporal_lag1_corr"] > 0.35

    # Also supports 4x4 (16 spatial sites x 8 PCs) maps seamlessly
    tr_4x4, te_4x4, _, _ = _make_correlated_patch_maps(60, 12, rows=4, cols=4, channels=24)
    tfm_4x4 = fit_site_pulse_8x16_transform(tr_4x4, n_frames=16, n_pads=8, seed=0)
    assert tfm_4x4.n_spatial_sites == 16
    assert tfm_4x4.n_bands == 1
    assert tfm_4x4.n_pcs == 8
    assert tfm_4x4.transform(te_4x4).shape == (12, 16, 8)


# ---------------------------------------------------------------------------
# 3. PCASpectrumTransform tests (spectrum shaping, DCT vs stagger, zero leakage)
# ---------------------------------------------------------------------------


def test_pca_spectrum_target_pr_shaping_dct_vs_stagger_and_global_scaling():
    # Steep ConvNeXt-like spectrum vs moderate ViT-like spectrum
    ev_steep = np.arange(1, 65, dtype=np.float64) ** (-1.8)
    g_steep = solve_spectrum_gamma_for_target_pr(ev_steep, target_pr=15.0, max_gamma=1.0)
    assert 0.0 < g_steep < 1.0
    ev_shaped = ev_steep**g_steep
    pr_shaped = float((ev_shaped.sum() ** 2) / (ev_shaped**2).sum())
    assert pr_shaped == pytest.approx(15.0, abs=0.1)

    ev_moderate = np.arange(1, 65, dtype=np.float64) ** (-0.7)
    g_mod = solve_spectrum_gamma_for_target_pr(ev_moderate, target_pr=15.0, max_gamma=1.0)
    assert g_mod == pytest.approx(1.0, abs=1e-9)

    # Fit on synthetic 4D patch maps for both 8x8 (k=64) and 8x16 (k=128)
    tr_maps, te_maps, _, _ = _make_correlated_patch_maps(240, 40, rows=2, cols=4, channels=32, alpha=1.2)
    for n_frames, k, target_pr in ((8, 64, 15.0), (16, 128, 20.0)):
        tfm_dct = fit_pca_spectrum_transform(
            tr_maps, n_frames=n_frames, n_sites=8, mixing="dct", target_pr=target_pr, seed=0
        )
        tfm_stag = fit_pca_spectrum_transform(
            tr_maps, n_frames=n_frames, n_sites=8, mixing="stagger", target_pr=target_pr, seed=0
        )
        tr_dct = tfm_dct.transform(tr_maps)
        te_dct = tfm_dct.transform(te_maps)
        tr_stag = tfm_stag.transform(tr_maps)
        te_stag = tfm_stag.transform(te_maps)

        assert tr_dct.shape == (240, n_frames, 8)
        assert te_dct.shape == (40, n_frames, 8)
        assert tr_stag.shape == (240, n_frames, 8)

        d_dct = compute_round4_pulse_diagnostics(tr_dct, te_dct, PADS_8)
        d_stag = compute_round4_pulse_diagnostics(tr_stag, te_stag, PADS_8)

        # Both concentrate variance far below flat k, with nearly identical PR
        assert d_dct["train"]["participation_ratio"] < k * 0.45
        assert d_dct["train"]["participation_ratio"] == pytest.approx(
            d_stag["train"]["participation_ratio"], rel=0.05
        )
        # DCT delivers stronger slot SNR, uniform frame variance, and strong temporal lag-1 autocorr
        assert d_dct["train"]["std"] > d_stag["train"]["std"] * 1.4
        assert d_dct["train"]["temporal_lag1_corr"] > 0.30
        assert 0.8 <= d_dct["train"]["frame0_over_last_frame_var"] <= 1.25
        # Low clipping on train
        assert d_dct["train"]["frac_clipped"] < 0.02
        # Mean centered around 0.5 for ~2.0 spikes/bin dish firing stability
        assert abs(d_dct["train"]["mean"] - 0.5) < 0.03

        # Global amplitude normalization: no per-PC inflation of tail PCs in stagger mode
        step = max(1, n_frames // 8)
        pc0_std = float(tr_stag[:, 0, 0].std())
        last_band = n_frames - 1
        last_frame = (7 * step + last_band) % n_frames
        pc_last_std = float(tr_stag[:, last_frame, 7].std())
        assert pc0_std > pc_last_std * 2.0


def test_train_only_leakage_invariance_across_all_round4_transforms(tmp_path):
    """Perturbing test features must never change train pulses, PCA, scalers, or pad orders."""
    cfg = _mini_config(tmp_path)
    tr_maps, te_maps, _, _ = _make_correlated_patch_maps(160, 24, rows=2, cols=4, channels=32)
    te_corrupted = te_maps.copy()
    te_corrupted *= 1e4
    te_corrupted += 9999.0

    test_specs = [
        {"packaging": "site_pulse_transform", "n_frames": 8, "n_sites": 8, "pad_order": "crosstalk_opt", "stim_pad_indices": list(PADS_8)},
        {"packaging": "site_pulse_8x16", "n_frames": 16, "n_sites": 8, "pad_order": "crosstalk_opt", "stim_pad_indices": list(PADS_8)},
        {"packaging": "pca_minmax", "n_frames": 16, "n_sites": 8, "pad_order": "default", "stim_pad_indices": list(PADS_8)},
        {"packaging": "pca_spectrum", "mixing": "dct", "target_pr": 15.0, "n_frames": 8, "n_sites": 8, "pad_order": "crosstalk_opt", "stim_pad_indices": list(PADS_8)},
        {"packaging": "pca_spectrum", "mixing": "dct", "target_pr": 20.0, "n_frames": 16, "n_sites": 8, "pad_order": "crosstalk_opt", "stim_pad_indices": list(PADS_8)},
        {"packaging": "pca_spectrum_stagger", "mixing": "stagger", "target_pr": 15.0, "n_frames": 8, "n_sites": 8, "pad_order": "crosstalk_opt", "stim_pad_indices": list(PADS_8)},
    ]

    for spec in test_specs:
        tr_clean, _te_clean, meta_clean = build_round4_condition_pulses(
            spec, tr_maps, te_maps, config=cfg
        )
        tr_dirty, _te_dirty, meta_dirty = build_round4_condition_pulses(
            spec, tr_maps, te_corrupted, config=cfg
        )
        assert np.array_equal(tr_clean, tr_dirty), f"Leakage detected in {spec['packaging']}"
        assert meta_clean == meta_dirty, f"Metadata leakage detected in {spec['packaging']}"
        assert meta_clean["fit_split"] == "train"
        if meta_clean["pad_assignment"] is not None:
            assert meta_clean["pad_assignment"]["fit_split"] == "train"


# ---------------------------------------------------------------------------
# 4. End-to-end runner, cached spike reuse, checkpoint/resume & markdown report
# ---------------------------------------------------------------------------


def test_round4_runner_checkpoint_resume_cached_spikes_and_report(tmp_path):
    cfg = _mini_config(tmp_path)
    n_train, n_test = 160, 20
    tr_vits, te_vits, lat_tr, lat_te = _make_correlated_patch_maps(
        n_train, n_test, rows=2, cols=4, channels=32, alpha=0.95, seed=101
    )
    tr_conv, te_conv, _, _ = _make_correlated_patch_maps(
        n_train, n_test, rows=2, cols=4, channels=32, alpha=1.7, seed=202
    )

    # Subset of 6 conditions covering all packaging modes, 8x8 & 8x16, default & crosstalk_opt,
    # and a reusable baseline.
    cfg["round4_packaging"]["conditions"] = [
        {
            "condition_key": "dinov3_vits16_site_8x8",
            "encoder": "dinov3_vits16",
            "packaging": "site_pulse_transform",
            "n_frames": 8,
            "n_sites": 8,
            "pad_order": "default",
        },
        {
            "condition_key": "dinov3_vits16_site_8x8_xpad",
            "encoder": "dinov3_vits16",
            "packaging": "site_pulse_transform",
            "n_frames": 8,
            "n_sites": 8,
            "pad_order": "crosstalk_opt",
        },
        {
            "condition_key": "dinov3_vits16_pca_minmax_8x8",
            "encoder": "dinov3_vits16",
            "packaging": "pca_minmax",
            "n_frames": 8,
            "n_sites": 8,
            "pad_order": "default",
        },
        {
            "condition_key": "dinov3_vits16_pca_spectrum_8x8_xpad",
            "encoder": "dinov3_vits16",
            "packaging": "pca_spectrum",
            "mixing": "dct",
            "n_frames": 8,
            "n_sites": 8,
            "pad_order": "crosstalk_opt",
        },
        {
            "condition_key": "dinov3_vits16_site_8x16_xpad",
            "encoder": "dinov3_vits16",
            "packaging": "site_pulse_8x16",
            "n_frames": 16,
            "n_sites": 8,
            "pad_order": "crosstalk_opt",
        },
        {
            "condition_key": "dinov3_convnext_tiny_pca_spectrum_8x16_xpad",
            "encoder": "dinov3_convnext_tiny",
            "packaging": "pca_spectrum",
            "mixing": "dct",
            "n_frames": 16,
            "n_sites": 8,
            "pad_order": "crosstalk_opt",
        },
    ]

    rng = np.random.default_rng(55)
    subjects = ["sub-01", "sub-02"]
    train_windows = {}
    test_windows = {}
    ceilings = {}
    for idx, subj in enumerate(subjects):
        w_e = rng.normal(scale=0.3, size=(lat_tr.shape[1], 4 * 5))
        tr_y = (lat_tr @ w_e + rng.normal(scale=0.4, size=(n_train, 20))).reshape(n_train, 4, 5).astype(np.float32)
        te_y = (lat_te @ w_e + rng.normal(scale=0.4, size=(n_test, 20))).reshape(n_test, 4, 5).astype(np.float32)
        train_windows[subj] = tr_y
        test_windows[subj] = te_y
        ceilings[subj] = {"ceiling": 0.70 + 0.02 * idx, "source": "synthetic"}

    fit_idx = np.arange(0, 128, dtype=np.int64)
    val_idx = np.arange(128, n_train, dtype=np.int64)

    # Pre-populate one cached Round 1 spike pair for dinov3_vits16_site_8x8 (w=0, n=11, on)
    r1_spikes = tmp_path / "r1_spikes"
    r1_spikes.mkdir(parents=True)
    fake_tr_sp = rng.uniform(0.0, 2.0, size=(n_train, 10, 64)).astype(np.float16)
    fake_te_sp = rng.uniform(0.0, 2.0, size=(n_test, 10, 64)).astype(np.float16)
    np.save(r1_spikes / "full_connections_on_dino_w0_n11_train.npy", fake_tr_sp)
    np.save(r1_spikes / "full_connections_on_dino_w0_n11_test.npy", fake_te_sp)

    def _loader(enc_name: str):
        if enc_name == "dinov3_vits16":
            return tr_vits, te_vits
        return tr_conv, te_conv

    out_dir = tmp_path / "results" / "round4"

    # First run: interrupt after 4 checkpoints (using 1-arg callback like _make_checkpoint_committer)
    first_commits: list[dict] = []

    def _interrupting_cb(info: dict | None = None) -> None:
        first_commits.append(dict(info or {}))
        if len(first_commits) >= 4:
            raise KeyboardInterrupt("simulated preemption")

    with pytest.raises(KeyboardInterrupt, match="simulated preemption"):
        run_round4_packaging_experiment(
            config=cfg,
            feature_loader=_loader,
            loaded_subjects=subjects,
            excluded_subjects=[],
            train_windows=train_windows,
            test_windows=test_windows,
            ceilings_resolved=ceilings,
            fit_idx=fit_idx,
            val_idx=val_idx,
            results_dir=out_dir,
            round1_spikes_dir=r1_spikes,
            device="cpu",
            on_checkpoint=_interrupting_cb,
        )
    assert len(first_commits) == 4

    # Second run: resume cleanly from the 4 existing checkpoints
    resume_commits: list[dict] = []

    def _resume_cb(info: dict | None = None) -> None:
        resume_commits.append(dict(info or {}))

    summary = run_round4_packaging_experiment(
        config=cfg,
        feature_loader=_loader,
        loaded_subjects=subjects,
        excluded_subjects=[],
        train_windows=train_windows,
        test_windows=test_windows,
        ceilings_resolved=ceilings,
        fit_idx=fit_idx,
        val_idx=val_idx,
        results_dir=out_dir,
        round1_spikes_dir=r1_spikes,
        device="cpu",
        on_checkpoint=_resume_cb,
    )

    # 6 conditions * (1 no_dish + 2 modes * 2 wirings * 1 noise) = 30 total units
    assert summary["status"] == "completed"
    assert summary["total_units"] == 30
    assert summary["completed_units"] == 30
    # Only the remaining 26 units + final __complete__ commit should fire during resume
    unit_commits = [c for c in resume_commits if c.get("key") != "__complete__"]
    assert len(unit_commits) == 26
    assert resume_commits[-1]["key"] == "__complete__"

    # Verify cached Round 1 spike reuse was recorded for w=0, n=11 on dinov3_vits16_site_8x8
    ckpt_raw = json.loads(
        (
            out_dir
            / "round4_packaging_checkpoints"
            / "dish_dinov3_vits16_site_8x8_connections_on_w0_n11.json"
        ).read_text(encoding="utf-8")
    )
    ckpt_reused = ckpt_raw.get("payload", ckpt_raw)
    assert ckpt_reused["reused_spikes"] is True
    assert ckpt_reused["cache_source"] == "round1_cache"

    # Verify artifacts & report sections
    json_path = out_dir / "round4_packaging.json"
    md_path = out_dir / "ROUND4_PACKAGING.md"
    assert json_path.is_file()
    assert md_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "## 1. `PADS_8` Electrode-Geometry Audit & Crosstalk-Aware Pad Placement" in md_text
    assert "## 2. Pre-Dish Pulse Diagnostics (Train & Test)" in md_text
    assert "## 3. Full Condition Results" in md_text
    assert "## 4. Factor-Isolated Paired-Seed Contrasts" in md_text
    assert "dinov3_vits16_site_8x16_xpad" in md_text
    assert "dinov3_convnext_tiny_pca_spectrum_8x16_xpad" in md_text

    # Re-rendering from loaded JSON works identically
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert render_round4_markdown(loaded) == md_text

    # Key comparisons present
    assert "vits_site_8x8_xpad_vs_default" in summary["comparisons"]
    assert "vits_spectrum_8x8_xpad_vs_flat" in summary["comparisons"]
    assert "vits_site_8x16_vs_8x8" in summary["comparisons"]


# ---------------------------------------------------------------------------
# 5. Config & Modal wiring tests
# ---------------------------------------------------------------------------


def test_round4_config_and_default_condition_matrix():
    cfg = load_config(ROOT / "configs" / "round4_packaging.yaml")
    assert cfg["dataset"]["name"] == "things-eeg2"
    assert cfg["dish"]["batch_size"] == 512
    r4 = cfg["round4_packaging"]
    assert r4["results_subdir"] == "round4"
    assert r4["wiring_seeds"] == [0, 1, 2]
    assert r4["noise_seeds"] == [11]
    assert r4["pads_8"] == list(PADS_K64)
    assert r4["pulse_amplitude"] == pytest.approx(36.0)
    assert r4["reuse_cached_spikes"] is True
    assert r4["save_new_spikes"] is False

    specs = build_round4_condition_specs(cfg)
    assert len(specs) == 18
    keys = [s["condition_key"] for s in specs]
    assert len(set(keys)) == 18
    # 4 reusable 8x8 baselines + 14 newly simulated conditions
    reusable = [s for s in specs if s.get("reusable_baseline")]
    assert len(reusable) == 4
    assert all(s["n_sites"] == 8 and s["pulse_amplitude"] == 36.0 for s in specs)
    assert sum(1 for s in specs if s["k"] == 64) == 11
    assert sum(1 for s in specs if s["k"] == 128) == 7


def test_modal_wiring_exposes_round4_packaging_detached_and_commits(tmp_path, monkeypatch, capsys):
    import torch

    # 1. scripts/run_modal.py accepts round4_packaging with --detach
    recorded_cmds: list[list[str]] = []
    monkeypatch.setattr(run_modal, "_ensure_auth", lambda: None)
    monkeypatch.setattr(run_modal, "_modal_bin", lambda: "/fake/modal")
    monkeypatch.setattr(
        run_modal.subprocess,
        "run",
        lambda cmd, check, cwd, env: recorded_cmds.append(list(cmd)),
    )
    monkeypatch.setattr(sys, "argv", ["run_modal.py", "round4_packaging"])
    run_modal.main()
    assert len(recorded_cmds) == 1
    assert recorded_cmds[0][:3] == ["/fake/modal", "run", "--detach"]
    assert recorded_cmds[0][recorded_cmds[0].index("--action") + 1] == "round4_packaging"

    # 2. scripts/modal_app.py main() spawns run_round4_packaging
    spawned: list[str] = []
    monkeypatch.setattr(
        modal_app,
        "run_round4_packaging",
        SimpleNamespace(
            spawn=lambda: (
                spawned.append("run_round4_packaging"),
                SimpleNamespace(object_id="fc-round4-999"),
            )[1]
        ),
    )
    monkeypatch.setattr(modal_app, "app", SimpleNamespace(app_id="ap-test-r4"))
    modal_app.main.info.raw_f(action="round4_packaging")
    out = capsys.readouterr().out
    payload = json.loads(out[out.index("{") : out.rindex("}") + 1])
    assert payload["function"] == "run_round4_packaging"
    assert payload["call_id"] == "fc-round4-999"
    assert payload["status"] == "spawned"
    assert spawned == ["run_round4_packaging"]

    # 3. run_round4_packaging.local() wires reload, cuda runtime config, on_checkpoint, and final commit
    vol = tmp_path / "vol"
    remote = tmp_path / "remote"
    (remote / "configs").mkdir(parents=True)
    (remote / "configs" / "round4_packaging.yaml").write_text(
        (ROOT / "configs" / "round4_packaging.yaml").read_text(encoding="utf-8"),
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
    monkeypatch.setattr(
        modal_app,
        "_require_round4_packaging_data",
        lambda: {
            "vits_maps_cached": True,
            "convnext_maps_cached": True,
            "round1_spikes_dir_present": True,
            "round3a_spikes_dir_present": True,
            "round3a_2x2_spikes_dir_present": True,
        },
    )

    def fake_run_round4_packaging(*, config_path, device="auto", on_checkpoint=None):
        loaded_cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        assert loaded_cfg["encoder"]["device"] == "cuda"
        assert loaded_cfg["paths"]["project_root"] == str(remote)
        assert device == "cuda"
        assert on_checkpoint is not None
        on_checkpoint({"key": "no_dish_dinov3_vits16_site_8x8"})
        r4_dir = Path(remote) / "results" / "round4"
        r4_dir.mkdir(parents=True, exist_ok=True)
        (r4_dir / "ROUND4_PACKAGING.md").write_text("# Round 4\n", encoding="utf-8")
        (r4_dir / "round4_packaging.json").write_text("{}", encoding="utf-8")
        return {
            "status": "completed",
            "conditions": {"a": {}},
            "completed_units": 7,
            "total_units": 7,
        }

    import scripts.run_round4_packaging as r4_script

    monkeypatch.setattr(r4_script, "run_round4_packaging", fake_run_round4_packaging)
    # Restore real Modal Function object so .local() runs
    monkeypatch.undo()
    monkeypatch.setattr(modal_app, "volume", FakeVolume())
    monkeypatch.setattr(modal_app, "VOLUME_MOUNT", str(vol))
    monkeypatch.setattr(modal_app, "REMOTE_ROOT", str(remote))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _i=0: "NVIDIA A10G (mock)")
    monkeypatch.setattr(
        modal_app,
        "_require_round4_packaging_data",
        lambda: {
            "vits_maps_cached": True,
            "convnext_maps_cached": True,
            "round1_spikes_dir_present": True,
            "round3a_spikes_dir_present": True,
            "round3a_2x2_spikes_dir_present": True,
        },
    )
    monkeypatch.setattr(r4_script, "run_round4_packaging", fake_run_round4_packaging)

    res = modal_app.run_round4_packaging.local()
    assert events == ["reload", "commit", "commit"]
    assert res["status"] == "completed"
    assert res["round4_md_written"] is True
    assert res["round4_json_written"] is True
