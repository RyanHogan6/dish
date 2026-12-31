"""Fast synthetic unit tests for Gate 3a / Round 3a carry-through and Modal wiring."""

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
from src.round3a import (
    PADS_K64,
    PADS_K128,
    _wrap_on_checkpoint,
    build_finalist_pulses,
    build_paired_comparison,
    calibrate_matched_score_noise,
    calibrate_pulse_amplitude_val_only,
    evaluate_sanity_check,
    run_round3a_experiment,
    summarize_condition,
)


def _fast_round3a_config() -> dict:
    cfg = load_config(ROOT / "configs" / "round3a_carry.yaml")
    # Shrink simulation steps for fast CPU unit tests while keeping 16x16 / 64-pad dish.
    cfg["dish"]["batch_size"] = 32
    cfg["dish"]["warmup_steps"] = 4
    cfg["dish"]["frame_steps"] = 4
    cfg["dish"]["response_steps"] = 8
    cfg["dish"]["n_bins"] = 2
    cfg["ridge"]["alpha_grid"] = [1.0, 10.0, 100.0, 1000.0]
    cfg["round3a"]["wiring_seeds"] = [0, 1]
    cfg["round3a"]["noise_seeds"] = [11, 22]
    cfg["round3a"]["width_configs"][128]["amplitude_grid"] = [8.0, 20.0, 44.0]
    return cfg


def _make_synthetic_dataset(
    n_train: int = 160,
    n_test: int = 24,
    n_fit: int = 128,
    seed: int = 7,
) -> dict:
    rng = np.random.default_rng(seed)
    n_channels, n_win_times = 4, 5
    latent_dim = 20

    # Shared latent visual signal so dinov3_vits16 > dinov3_convnext_tiny on EEG r.
    z_tr = rng.normal(size=(n_train, latent_dim)).astype(np.float32)
    z_te = rng.normal(size=(n_test, latent_dim)).astype(np.float32)

    # 4D patch maps: (n, 2, 4, 24) -> flattened 192 >= 128, 8 pooled sites x 24 channels.
    proj_vits = rng.normal(scale=0.6, size=(latent_dim, 2 * 4 * 24)).astype(np.float32)
    vits_tr = (z_tr @ proj_vits + rng.normal(scale=0.25, size=(n_train, 2 * 4 * 24))).reshape(
        n_train, 2, 4, 24
    ).astype(np.float32)
    vits_te = (z_te @ proj_vits + rng.normal(scale=0.25, size=(n_test, 2 * 4 * 24))).reshape(
        n_test, 2, 4, 24
    ).astype(np.float32)

    proj_conv = rng.normal(scale=0.45, size=(latent_dim, 2 * 4 * 24)).astype(np.float32)
    conv_tr = (z_tr @ proj_conv + rng.normal(scale=0.95, size=(n_train, 2 * 4 * 24))).reshape(
        n_train, 2, 4, 24
    ).astype(np.float32)
    conv_te = (z_te @ proj_conv + rng.normal(scale=0.95, size=(n_test, 2 * 4 * 24))).reshape(
        n_test, 2, 4, 24
    ).astype(np.float32)

    train_windows: dict[str, np.ndarray] = {}
    test_windows: dict[str, np.ndarray] = {}
    ceilings: dict[str, dict] = {}
    for idx, subj in enumerate(("sub-01", "sub-02")):
        w_eeg = rng.normal(scale=0.4, size=(latent_dim, n_channels * n_win_times)).astype(np.float32)
        noise_scale = 0.45 + 0.05 * idx
        tr_y = (
            z_tr @ w_eeg + rng.normal(scale=noise_scale, size=(n_train, n_channels * n_win_times))
        ).reshape(n_train, n_channels, n_win_times).astype(np.float64)
        te_y = (
            z_te @ w_eeg + rng.normal(scale=noise_scale, size=(n_test, n_channels * n_win_times))
        ).reshape(n_test, n_channels, n_win_times).astype(np.float64)
        train_windows[subj] = tr_y
        test_windows[subj] = te_y
        ceilings[subj] = {"ceiling": 0.75 + 0.03 * idx, "source": "synthetic"}

    return {
        "features": {
            "dinov3_vits16": (vits_tr, vits_te),
            "dinov3_convnext_tiny": (conv_tr, conv_te),
        },
        "train_windows": train_windows,
        "test_windows": test_windows,
        "ceilings": ceilings,
        "fit_idx": np.arange(0, n_fit, dtype=np.int64),
        "val_idx": np.arange(n_fit, n_train, dtype=np.int64),
    }


def test_round3a_config_uses_things_eeg2_and_exact_round2_cache_filenames():
    cfg = load_config(ROOT / "configs" / "round3a_carry.yaml")
    r2_cfg = load_config(ROOT / "configs" / "round2_selection.yaml")
    modal_cfg = yaml.safe_load((ROOT / "configs" / "modal.yaml").read_text(encoding="utf-8"))

    assert cfg["dataset"]["name"] == "things-eeg2"
    r3a = cfg["round3a"]
    assert r3a["widths"] == [64, 128]
    assert r3a["wiring_seeds"] == [0, 1, 2, 3, 4]
    assert r3a["noise_seeds"] == [11, 22, 33]
    assert r3a["reuse_round1_dino_k64_spikes"] is True
    assert r3a["round1_spikes_dir"] == "results/round1/spikes"
    assert r3a["round1_summary_path"] == "results/round1/round1_subjects.json"

    assert tuple(r3a["width_configs"][64]["stim_pad_indices"]) == PADS_K64
    assert float(r3a["width_configs"][64]["pulse_amplitude"]) == 36.0
    assert tuple(r3a["width_configs"][128]["stim_pad_indices"]) == PADS_K128
    assert len(set(r3a["width_configs"][128]["stim_pad_indices"])) == 16
    assert r3a["width_configs"][128]["calibrate_amplitude"] is True
    assert float(r3a["width_configs"][128]["target_firing_rate"]) == 2.0

    # Exact cache filenames match Round 2 so zero unnecessary re-encoding occurs.
    assert (
        r3a["finalists"]["dinov3_vits16"]["encoder"]["cache_filename"]
        == r2_cfg["round2"]["encoders"]["dinov3_vits16"]["encoder"]["cache_filename"]
        == "dinov3_vits16_mid7_pool2x4.npy"
    )
    assert (
        r3a["finalists"]["dinov3_convnext_tiny"]["encoder"]["cache_filename"]
        == r2_cfg["round2"]["encoders"]["dinov3_convnext_tiny"]["encoder"]["cache_filename"]
        == "dinov3_convnext_tiny_stage2_pool2x4.npy"
    )

    # Mandatory sanity check bounds.
    sc = r3a["sanity_check"]
    assert sc["subject"] == "sub-01"
    assert float(sc["min_dish_r"]) == pytest.approx(0.309355)
    assert float(sc["max_dish_r"]) == pytest.approx(0.338311)

    # Modal config timeout/memory for round3a.
    assert int(modal_cfg["round3a_timeout_s"]) == 28800
    assert int(modal_cfg["round3a_memory_mb"]) == 32768

    # No stand-ins in Round 3a code.
    for path in (ROOT / "src" / "round3a.py", ROOT / "scripts" / "run_round3a.py"):
        lowered = path.read_text(encoding="utf-8").lower()
        assert "mnist" not in lowered
        assert "load_digits" not in lowered


def test_pulse_transforms_are_train_only_for_k64_and_k128():
    cfg = _fast_round3a_config()
    ds = _make_synthetic_dataset(n_train=150, n_test=20)
    vits_tr, vits_te = ds["features"]["dinov3_vits16"]
    vits_te_perturbed = vits_te * 25.0 + 100.0

    # 1. Exact Round 1 site_pulse_transform for dinov3_vits16 at k=64.
    tr_a, te_a, meta_a = build_finalist_pulses(
        "dinov3_vits16",
        vits_tr,
        vits_te,
        k=64,
        config=cfg,
        pulse_mode="site_pulse_transform",
        n_frames=8,
        n_sites=8,
    )
    tr_b, _, _ = build_finalist_pulses(
        "dinov3_vits16",
        vits_tr,
        vits_te_perturbed,
        k=64,
        config=cfg,
        pulse_mode="site_pulse_transform",
        n_frames=8,
        n_sites=8,
    )
    assert tr_a.shape == (150, 8, 8)
    assert te_a.shape == (20, 8, 8)
    assert meta_a["fit_split"] == "train"
    assert meta_a["n_samples_fit"] == 150
    np.testing.assert_allclose(tr_a, tr_b, atol=0.0)
    assert float(tr_a.min()) >= 0.0 and float(tr_a.max()) <= 1.0

    # 2. Train-only PCA + [0, 1] min-max at k=128 -> (n, 8, 16).
    tr_128_a, te_128_a, meta_128 = build_finalist_pulses(
        "dinov3_convnext_tiny",
        vits_tr,
        vits_te,
        k=128,
        config=cfg,
        pulse_mode="pca_minmax",
        n_frames=8,
        n_sites=16,
    )
    tr_128_b, _, _ = build_finalist_pulses(
        "dinov3_convnext_tiny",
        vits_tr,
        vits_te_perturbed,
        k=128,
        config=cfg,
        pulse_mode="pca_minmax",
        n_frames=8,
        n_sites=16,
    )
    assert tr_128_a.shape == (150, 8, 16)
    assert te_128_a.shape == (20, 8, 16)
    assert meta_128["fit_split"] == "train"
    assert meta_128["n_samples_fit"] == 150
    np.testing.assert_allclose(tr_128_a, tr_128_b, atol=0.0)
    assert float(tr_128_a.min()) >= 0.0 and float(tr_128_a.max()) <= 1.0


def test_k128_16pad_amplitude_calibration_is_val_only_and_selects_closest_firing():
    cfg = _fast_round3a_config()
    rng = np.random.default_rng(123)
    val_pulses = rng.uniform(0.2, 0.8, size=(12, 8, 16)).astype(np.float32)

    grid = [4.0, 12.0, 28.0, 56.0]
    cal = calibrate_pulse_amplitude_val_only(
        cfg,
        val_pulses,
        PADS_K128,
        target_firing=2.0,
        amplitude_grid=grid,
        wiring_seed=0,
        noise_seed=11,
        record_mode="both",
        device="cpu",
    )
    assert cal["fit_split"] == "val_only"
    assert cal["n_val_samples"] == 12
    assert cal["stim_pad_indices"] == list(PADS_K128)
    assert len(cal["sweep"]) == len(grid)

    # Higher amplitude must produce higher firing rate, and chosen amp minimizes |fire - 2.0|.
    fires = [row["firing_rate"] for row in cal["sweep"]]
    assert fires[-1] > fires[0]
    expected_best = min(cal["sweep"], key=lambda r: (r["abs_gap"], r["pulse_amplitude"]))
    assert cal["pulse_amplitude"] == expected_best["pulse_amplitude"]
    assert cal["tune_firing_rate"] == pytest.approx(expected_best["firing_rate"])

    # Determinism check.
    cal2 = calibrate_pulse_amplitude_val_only(
        cfg,
        val_pulses,
        PADS_K128,
        target_firing=2.0,
        amplitude_grid=grid,
        wiring_seed=0,
        noise_seed=11,
        record_mode="both",
        device="cpu",
    )
    assert cal2["pulse_amplitude"] == cal["pulse_amplitude"]
    assert cal2["tune_firing_rate"] == pytest.approx(cal["tune_firing_rate"])


def test_equal_k64_matched_score_noise_calibration_keeps_rank64_and_no_test_leakage():
    cfg = _fast_round3a_config()
    ds = _make_synthetic_dataset(n_train=180, n_test=24, n_fit=140, seed=19)
    vits_tr, vits_te = ds["features"]["dinov3_vits16"]
    conv_tr, conv_te = ds["features"]["dinov3_convnext_tiny"]

    src_tr, src_te, _ = build_finalist_pulses(
        "dinov3_vits16",
        vits_tr,
        vits_te,
        k=64,
        config=cfg,
        pulse_mode="site_pulse_transform",
        n_frames=8,
        n_sites=8,
    )
    tgt_tr, _, _ = build_finalist_pulses(
        "dinov3_convnext_tiny",
        conv_tr,
        conv_te,
        k=64,
        config=cfg,
        pulse_mode="pca_minmax",
        n_frames=8,
        n_sites=8,
    )

    m_tr, m_te, cal = calibrate_matched_score_noise(
        src_tr,
        tgt_tr,
        ds["train_windows"]["sub-01"],
        ds["fit_idx"],
        ds["val_idx"],
        cfg["ridge"]["alpha_grid"],
        tolerance=0.01,
        noise_seed=2026,
        device="cpu",
        source_test_pulses=src_te,
    )
    assert m_te is not None
    assert m_tr.shape == src_tr.shape == (180, 8, 8)
    assert m_te.shape == src_te.shape == (24, 8, 8)
    assert float(m_tr.min()) >= 0.0 and float(m_tr.max()) <= 1.0
    assert float(m_te.min()) >= 0.0 and float(m_te.max()) <= 1.0

    # Source must be stronger than target, noise degrades it within <= 0.01.
    assert cal["source_val_eeg_r"] > cal["target_val_eeg_r"]
    assert cal["sigma"] > 0.0
    assert cal["abs_gap"] <= 0.01
    assert cal["within_tolerance"] is True
    assert cal["fit_split"] == "train_val_only"

    # Full rank 64 preserved (NO k=1 collapse).
    assert cal["k"] == 64
    assert cal["rank_stats"]["matrix_rank"] == 64
    assert cal["rank_stats"]["effective_rank"] > 10.0

    # Zero test leakage: corrupting test pulses cannot change sigma or matched_train.
    m_tr_2, _, cal_2 = calibrate_matched_score_noise(
        src_tr,
        tgt_tr,
        ds["train_windows"]["sub-01"],
        ds["fit_idx"],
        ds["val_idx"],
        cfg["ridge"]["alpha_grid"],
        tolerance=0.01,
        noise_seed=2026,
        device="cpu",
        source_test_pulses=np.ones_like(src_te),
    )
    assert cal_2["sigma"] == pytest.approx(cal["sigma"], abs=0.0)
    np.testing.assert_allclose(m_tr_2, m_tr, atol=0.0)


def test_sanity_check_pass_fail_unit_and_loud_stop_guard(tmp_path):
    # Direct boundary checks.
    assert evaluate_sanity_check([{"eeg_r": 0.309355}])["passed"] is True
    assert evaluate_sanity_check([{"eeg_r": 0.325100}])["passed"] is True
    assert evaluate_sanity_check([{"eeg_r": 0.338311}])["passed"] is True
    assert evaluate_sanity_check([{"eeg_r": 0.309300}])["passed"] is False
    assert evaluate_sanity_check([{"eeg_r": 0.338400}])["passed"] is False
    assert evaluate_sanity_check([{"eeg_r": float("nan")}])["passed"] is False
    assert evaluate_sanity_check([])["passed"] is False

    # End-to-end guard: impossible bounds must fail loudly before loading convnext or k=128.
    cfg = _fast_round3a_config()
    cfg["round3a"]["sanity_check"]["min_dish_r"] = 0.95
    cfg["round3a"]["sanity_check"]["max_dish_r"] = 0.99
    ds = _make_synthetic_dataset(n_train=140, n_test=20, n_fit=112, seed=3)

    loaded_encoders: list[str] = []

    def _loader(enc_name: str):
        loaded_encoders.append(enc_name)
        return ds["features"][enc_name]

    commit_keys: list[str] = []
    results_dir = tmp_path / "round3_fail"
    with pytest.raises(RuntimeError, match="SANITY CHECK FAILED"):
        run_round3a_experiment(
            config=cfg,
            feature_loader=_loader,
            loaded_subjects=["sub-01", "sub-02"],
            excluded_subjects=[],
            train_windows=ds["train_windows"],
            test_windows=ds["test_windows"],
            ceilings_resolved=ds["ceilings"],
            fit_idx=ds["fit_idx"],
            val_idx=ds["val_idx"],
            results_dir=results_dir,
            device="cpu",
            on_checkpoint=lambda k, _p: commit_keys.append(k),
        )

    # Stopped immediately after dinov3_vits16 k=64 connections_on; never touched convnext!
    assert loaded_encoders == ["dinov3_vits16"]
    assert "__sanity_check_failed__" in commit_keys
    saved = json.loads((results_dir / "round3a_carry.json").read_text(encoding="utf-8"))
    assert saved["status"] == "sanity_check_failed"
    assert saved["sanity_check"]["passed"] is False
    gate_md = (results_dir / "GATE3A.md").read_text(encoding="utf-8")
    assert "**FAIL**" in gate_md


def test_paired_seed_win_stats_raw_and_kept_fraction():
    ceilings = {"sub-01": {"ceiling": 0.8}, "sub-02": {"ceiling": 0.7}}
    no_dish_a = {
        "sub-01": {"eeg_r": 0.50, "alpha": 100.0, "val_eeg_r": 0.48},
        "sub-02": {"eeg_r": 0.40, "alpha": 100.0, "val_eeg_r": 0.38},
        "average": {"eeg_r": 0.55, "alpha": 100.0, "val_eeg_r": 0.52},
    }
    no_dish_b = {
        "sub-01": {"eeg_r": 0.40, "alpha": 100.0, "val_eeg_r": 0.39},
        "sub-02": {"eeg_r": 0.35, "alpha": 100.0, "val_eeg_r": 0.34},
        "average": {"eeg_r": 0.45, "alpha": 100.0, "val_eeg_r": 0.44},
    }

    def _rec(w, n, s1, s2, avg):
        return {
            "wiring_seed": w,
            "noise_seed": n,
            "train_firing_rate": 2.0,
            "test_firing_rate": 1.9,
            "targets": {
                "sub-01": {"eeg_r": s1, "alpha": 100.0, "val_eeg_r": s1},
                "sub-02": {"eeg_r": s2, "alpha": 100.0, "val_eeg_r": s2},
                "average": {"eeg_r": avg, "alpha": 100.0, "val_eeg_r": avg},
            },
        }

    # On sub-01: A raw beats B on 3/4 seeds, but B kept fraction (0.30/0.40=0.75) beats A (0.32/0.50=0.64) on 3/4 seeds!
    on_a = [
        _rec(0, 11, 0.32, 0.28, 0.36),
        _rec(0, 22, 0.33, 0.29, 0.37),
        _rec(1, 11, 0.31, 0.27, 0.35),
        _rec(1, 22, 0.29, 0.26, 0.34),
    ]
    on_b = [
        _rec(0, 11, 0.30, 0.20, 0.31),
        _rec(0, 22, 0.30, 0.21, 0.31),
        _rec(1, 11, 0.30, 0.20, 0.31),
        _rec(1, 22, 0.30, 0.21, 0.31),
    ]
    off_a = [_rec(w, n, 0.42, 0.34, 0.46) for w, n in ((0, 11), (0, 22), (1, 11), (1, 22))]
    off_b = [_rec(w, n, 0.34, 0.30, 0.38) for w, n in ((0, 11), (0, 22), (1, 11), (1, 22))]

    meta_a = {"condition_key": "A", "encoder": "a", "k": 64, "n_sites": 8, "pulse_amplitude": 36.0}
    meta_b = {"condition_key": "B", "encoder": "b", "k": 64, "n_sites": 8, "pulse_amplitude": 36.0}
    conds = {
        "A": summarize_condition(meta_a, no_dish_a, on_a, off_a, ["sub-01", "sub-02"], ceilings),
        "B": summarize_condition(meta_b, no_dish_b, on_b, off_b, ["sub-01", "sub-02"], ceilings),
    }

    comp = build_paired_comparison(
        name="test_comp",
        label="Test",
        condition_a="A",
        condition_b="B",
        conditions=conds,
        loaded_subjects=["sub-01", "sub-02"],
    )
    assert comp["per_subject"]["sub-01"]["connections_on_raw"]["wins"] == 3
    assert comp["per_subject"]["sub-01"]["connections_on_raw"]["pairs"] == 4
    assert comp["per_subject"]["sub-01"]["connections_on_raw"]["majority"] is True
    assert comp["per_subject"]["sub-01"]["connections_on_kept"]["wins"] == 0
    assert comp["per_subject"]["sub-01"]["connections_on_kept"]["majority"] is False
    assert comp["per_subject"]["sub-02"]["connections_on_raw"]["wins"] == 4
    assert comp["per_subject"]["sub-02"]["connections_on_kept"]["wins"] == 4
    assert comp["aggregate"]["n_subjects_a_beats_b_on_raw"] == 2
    assert comp["aggregate"]["n_subjects_a_beats_b_on_kept"] == 1
    assert comp["aggregate"]["total_seed_wins_on_raw"] == 7
    assert comp["aggregate"]["total_seed_wins_on_kept"] == 4
    assert comp["aggregate"]["total_seed_pairs"] == 8
    assert conds["A"]["per_subject"]["sub-01"]["delta_on_minus_off"] < 0.0


def test_end_to_end_round3a_checkpoint_resume_idempotency_and_r1_spike_reuse(tmp_path):
    cfg = _fast_round3a_config()
    # Allow synthetic sub-01 dish r to pass sanity check.
    cfg["round3a"]["sanity_check"]["min_dish_r"] = -0.5
    cfg["round3a"]["sanity_check"]["max_dish_r"] = 1.0
    ds = _make_synthetic_dataset(n_train=150, n_test=20, n_fit=120, seed=11)

    # Pre-seed one Round 1 spike pair for dinov3_vits16_k64 connections_on w=0, n=11.
    r1_spikes_dir = tmp_path / "r1_spikes"
    r1_spikes_dir.mkdir(parents=True)
    rng = np.random.default_rng(99)
    n_bins_out = 8 + int(cfg["dish"]["n_bins"])
    np.save(
        r1_spikes_dir / "full_connections_on_dino_w0_n11_train.npy",
        rng.integers(0, 4, size=(150, n_bins_out, 256)).astype(np.float16),
    )
    np.save(
        r1_spikes_dir / "full_connections_on_dino_w0_n11_test.npy",
        rng.integers(0, 4, size=(20, n_bins_out, 256)).astype(np.float16),
    )

    results_dir = tmp_path / "results_round3"
    commits_run1: list[str] = []
    # Pass a 0-arg callback (like volume.commit) to verify 0-arg adaptation!
    summary1 = run_round3a_experiment(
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
        device="cpu",
        on_checkpoint=lambda: commits_run1.append("commit"),
    )

    # 5 conditions x (1 no_dish + 2 modes x 4 seeds) = 45 units.
    assert summary1["status"] == "completed"
    assert summary1["sanity_check"]["passed"] is True
    assert summary1["completed_units"] == 45
    assert summary1["total_units"] == 45
    # 45 units + 2 amp calibs + 1 noise calib + 1 finish = 49 commits.
    assert len(commits_run1) == 49
    assert set(summary1["conditions"].keys()) == {
        "dinov3_vits16_k64",
        "dinov3_convnext_tiny_k64",
        "dinov3_vits16_matched_k64",
        "dinov3_vits16_k128",
        "dinov3_convnext_tiny_k128",
    }
    assert set(summary1["comparisons"].keys()) == {
        "matched_width_k64",
        "matched_width_k128",
        "matched_score_equal_k64",
    }
    assert set(summary1["amplitude_calibrations"].keys()) == {
        "dinov3_vits16_k128",
        "dinov3_convnext_tiny_k128",
    }
    assert summary1["matched_score_calibration"]["rank_stats"]["matrix_rank"] == 64

    # Verify Round 1 spike reuse on w0_n11.
    ckpt_w0_n11 = json.loads(
        (
            results_dir
            / "round3a_checkpoints"
            / "dish_dinov3_vits16_k64_connections_on_w0_n11.json"
        ).read_text(encoding="utf-8")
    )["payload"]
    assert ckpt_w0_n11["reused_spikes"] is True
    assert ckpt_w0_n11["cache_source"] == "round1_cache"

    # Verify GATE3A.md and round3a_progress.md contain required sections.
    gate_md = (results_dir / "GATE3A.md").read_text(encoding="utf-8")
    assert "Matched Width `k = 64`" in gate_md
    assert "Matched Width `k = 128`" in gate_md
    assert "Matched Score at Equal Width `k = 64`" in gate_md
    assert "Calibrated" in gate_md or "Amplitude Calibration" in gate_md
    progress_md = (results_dir / "round3a_progress.md").read_text(encoding="utf-8")
    assert "45/45" in progress_md
    assert "fire=" in progress_md

    # Simulate preemption: delete 2 checkpoints (keep spike caches) and resume.
    deleted_ckpts = [
        results_dir / "round3a_checkpoints" / "dish_dinov3_convnext_tiny_k64_connections_off_w1_n22.json",
        results_dir / "round3a_checkpoints" / "dish_dinov3_vits16_k128_connections_on_w0_n11.json",
    ]
    for path in deleted_ckpts:
        assert path.is_file()
        path.unlink()

    commits_run2: list[str] = []
    summary2 = run_round3a_experiment(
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
        device="cpu",
        on_checkpoint=lambda k, _p: commits_run2.append(k),
    )
    # Only the 2 deleted checkpoints + final __complete__ commit should fire!
    assert commits_run2 == [
        "dish_dinov3_convnext_tiny_k64_connections_off_w1_n22",
        "dish_dinov3_vits16_k128_connections_on_w0_n11",
        "__complete__",
    ]
    # Exact numerical idempotency across every condition and subject.
    for cond_key in summary1["conditions"]:
        for subj in ("sub-01", "sub-02"):
            s1 = summary1["conditions"][cond_key]["per_subject"][subj]
            s2 = summary2["conditions"][cond_key]["per_subject"][subj]
            assert s2["no_dish_eeg_r"] == pytest.approx(s1["no_dish_eeg_r"], abs=1e-12)
            assert s2["connections_on_eeg_r"] == pytest.approx(s1["connections_on_eeg_r"], abs=1e-12)
            assert s2["connections_off_eeg_r"] == pytest.approx(s1["connections_off_eeg_r"], abs=1e-12)

    # Full resume with all checkpoints intact should only emit __complete__.
    commits_run3: list[str] = []
    summary3 = run_round3a_experiment(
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
        device="cpu",
        on_checkpoint=lambda k, _p: commits_run3.append(k),
    )
    assert commits_run3 == ["__complete__"]
    assert summary3["completed_units"] == 45


def test_modal_run_round3a_wiring_cli_detached_and_on_checkpoint_hook(
    tmp_path, monkeypatch, capsys
):
    import torch

    # 1. scripts/run_modal.py exposes round3a with --detach.
    recorded_cmds: list[list[str]] = []
    monkeypatch.setattr(run_modal, "_ensure_auth", lambda: None)
    monkeypatch.setattr(run_modal, "_modal_bin", lambda: "/fake/modal")
    monkeypatch.setattr(
        run_modal.subprocess,
        "run",
        lambda cmd, check, cwd, env: recorded_cmds.append(list(cmd)),
    )
    monkeypatch.setattr(sys, "argv", ["run_modal.py", "round3a"])
    run_modal.main()
    assert len(recorded_cmds) == 1
    assert recorded_cmds[0][:3] == ["/fake/modal", "run", "--detach"]
    assert recorded_cmds[0][recorded_cmds[0].index("--action") + 1] == "round3a"

    # 2. scripts/modal_app.py main(action="round3a") spawns detached run_round3a.
    spawned: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(
            modal_app,
            "run_round3a",
            SimpleNamespace(
                spawn=lambda: (
                    spawned.append("run_round3a")
                    or SimpleNamespace(object_id="fc-run_round3a-777")
                )
            ),
        )
        mp.setattr(modal_app, "app", SimpleNamespace(app_id="ap-r3a-test"))
        capsys.readouterr()
        modal_app.main.info.raw_f(action="round3a")
        out = capsys.readouterr().out
        payload = json.loads(out[out.index("{") : out.rindex("}") + 1])
    assert spawned == ["run_round3a"]
    assert payload["function"] == "run_round3a"
    assert payload["call_id"] == "fc-run_round3a-777"
    assert payload["status"] == "spawned"

    # 3. _require_round3a_data validates 10 subjects and ConvNeXt cache/weights.
    vol = tmp_path / "vol"
    (vol / "data" / "extracted" / "training_images").mkdir(parents=True)
    (vol / "data" / "extracted" / "test_images").mkdir(parents=True)
    (vol / "data" / "raw").mkdir(parents=True)
    (vol / "data" / "raw" / "image_metadata.npy").write_bytes(b"ok")
    (vol / "data" / "weights").mkdir(parents=True)
    (vol / "data" / "weights" / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth").write_bytes(b"w")
    (vol / "data" / "cache").mkdir(parents=True)
    (vol / "data" / "cache" / "train_dinov3_convnext_tiny_stage2_pool2x4.npy").write_bytes(b"c")
    (vol / "data" / "cache" / "test_dinov3_convnext_tiny_stage2_pool2x4.npy").write_bytes(b"c")
    for idx in range(1, 11):
        sdir = vol / "data" / "extracted" / f"sub-{idx:02d}"
        sdir.mkdir(parents=True)
        (sdir / "preprocessed_eeg_training.npy").write_bytes(b"tr")
        (sdir / "preprocessed_eeg_test.npy").write_bytes(b"te")
    monkeypatch.setattr(modal_app, "VOLUME_MOUNT", str(vol))
    status = modal_app._require_round3a_data()
    assert status["convnext_maps_cached"] is True

    # 4. run_round3a.local() wires reload, CUDA runtime config, _make_checkpoint_committer("round3a"), and final commit.
    remote = tmp_path / "remote"
    (remote / "configs").mkdir(parents=True)
    (remote / "configs" / "round3a_carry.yaml").write_text(
        (ROOT / "configs" / "round3a_carry.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    events: list[str] = []

    class FakeVolume:
        def reload(self):
            events.append("reload")

        def commit(self):
            events.append("commit")

    fake_vol = FakeVolume()
    monkeypatch.setattr(modal_app, "volume", fake_vol)
    monkeypatch.setattr(modal_app, "VOLUME_MOUNT", str(vol))
    monkeypatch.setattr(modal_app, "REMOTE_ROOT", str(remote))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _i=0: "NVIDIA A10G (mock)")

    import scripts.run_round3a as r3a_script

    def fake_run_round3a(*, config_path, device="auto", on_checkpoint=None):
        loaded = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        assert loaded["encoder"]["device"] == "cuda"
        assert loaded["paths"]["project_root"] == str(remote)
        assert device == "cuda"
        assert on_checkpoint is not None
        wrapped = _wrap_on_checkpoint(on_checkpoint)
        assert wrapped is not None
        wrapped("no_dish_dinov3_vits16_k64", Path("/tmp/no_dish.json"))
        wrapped("dish_dinov3_vits16_k64_connections_on_w0_n11", Path("/tmp/w0.json"))
        out_dir = Path(remote) / "results" / "round3"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "GATE3A.md").write_text("# Gate 3a\n", encoding="utf-8")
        (out_dir / "round3a_carry.json").write_text("{}\n", encoding="utf-8")
        return {
            "status": "completed",
            "sanity_check": {"passed": True, "mean_eeg_r": 0.3251},
            "completed_units": 155,
            "total_units": 155,
        }

    monkeypatch.setattr(r3a_script, "run_round3a", fake_run_round3a)
    res = modal_app.run_round3a.local()
    assert events == ["reload", "commit", "commit", "commit"]
    assert res["status"] == "completed"
    assert res["sanity_check_passed"] is True
    assert res["sub01_k64_on_r"] == pytest.approx(0.3251)
    assert res["gate3a_written"] is True
    assert res["carry_json_written"] is True


def test_wrap_on_checkpoint_supports_committer_zero_arg_and_modal_self_signature(
    monkeypatch, capsys
):
    import inspect

    # 1. Modal _make_checkpoint_committer("round3a") (1-arg optional dict) commits cleanly.
    commits: list[str] = []

    class FakeVolume:
        def commit(self):
            commits.append("volume_commit")

    monkeypatch.setattr(modal_app, "volume", FakeVolume())
    committer = modal_app._make_checkpoint_committer("round3a")
    wrapped_committer = _wrap_on_checkpoint(committer)
    assert wrapped_committer is not None
    wrapped_committer("no_dish_dinov3_vits16_k64", Path("/tmp/ckpt.json"))
    out = capsys.readouterr().out
    assert commits == ["volume_commit"]
    assert "round3a" in out
    assert "no_dish_dinov3_vits16_k64" in out

    # 2. Strict 0-arg def commit(): ... succeeds without TypeError.
    zero_calls: list[str] = []

    def commit():
        zero_calls.append("zero_arg_commit")

    wrapped_zero = _wrap_on_checkpoint(commit)
    assert wrapped_zero is not None
    wrapped_zero("no_dish_dinov3_vits16_k64", Path("/tmp/ckpt.json"))
    assert zero_calls == ["zero_arg_commit"]

    # 3. Bound synchronicity-style wrapper whose inspect.signature() reports (self)
    #    but whose underlying method takes 0 user arguments (reproduces Modal Volume.commit).
    sync_calls: list[str] = []

    class SynchronicityLikeCommit:
        __signature__ = inspect.Signature(
            [inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        )

        def __call__(self):
            sync_calls.append("synchronicity_commit")

    fake_sync_commit = SynchronicityLikeCommit()
    assert str(inspect.signature(fake_sync_commit)) == "(self)"
    wrapped_sync = _wrap_on_checkpoint(fake_sync_commit)
    assert wrapped_sync is not None
    wrapped_sync("no_dish_dinov3_vits16_k64", Path("/tmp/ckpt.json"))
    assert sync_calls == ["synchronicity_commit"]

    # 4. 2-arg CheckpointStore callback receives (key, path).
    two_arg_calls: list[tuple[str, Path]] = []

    def two_arg(key: str, path: Path) -> None:
        two_arg_calls.append((key, path))

    wrapped_two = _wrap_on_checkpoint(two_arg)
    assert wrapped_two is not None
    wrapped_two("block_k", Path("/tmp/block_k.json"))
    assert two_arg_calls == [("block_k", Path("/tmp/block_k.json"))]
