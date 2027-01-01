"""Fast synthetic unit tests for the Round 3a k=64 2x2 packaging control and Modal wiring."""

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
    _wrap_on_checkpoint,
    build_finalist_pulses,
    build_paired_comparison,
    summarize_condition,
)
from src.round3a_2x2 import (
    CELL_CONVNEXT_PCA,
    CELL_CONVNEXT_SITE,
    CELL_VIT_PCA,
    CELL_VIT_SITE,
    classify_2x2_verdict,
    compute_2x2_decomposition,
    compute_pulse_geometry_diagnostics,
    load_and_validate_reused_cells,
    render_gate3a_2x2_markdown,
    run_round3a_2x2_experiment,
)


def _fast_2x2_config(*, full_5x3_seeds: bool = True) -> dict:
    cfg = load_config(ROOT / "configs" / "round3a_2x2.yaml")
    cfg["dish"]["batch_size"] = 32
    cfg["dish"]["warmup_steps"] = 2
    cfg["dish"]["frame_steps"] = 2
    cfg["dish"]["response_steps"] = 4
    cfg["dish"]["n_bins"] = 2
    cfg["ridge"]["alpha_grid"] = [1.0, 10.0, 100.0, 1000.0]
    if full_5x3_seeds:
        cfg["round3a_2x2"]["wiring_seeds"] = [0, 1, 2, 3, 4]
        cfg["round3a_2x2"]["noise_seeds"] = [11, 22, 33]
    else:
        cfg["round3a_2x2"]["wiring_seeds"] = [0, 1]
        cfg["round3a_2x2"]["noise_seeds"] = [11, 22]
    return cfg


def _make_synthetic_4d_dataset(
    n_train: int = 84,
    n_test: int = 16,
    n_fit: int = 68,
    mid_channels: int = 24,
    subjects: tuple[str, ...] = ("sub-01", "sub-02"),
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n_channels, n_win_times = 4, 4
    latent_dim = 16

    z_tr = rng.normal(size=(n_train, latent_dim)).astype(np.float32)
    z_te = rng.normal(size=(n_test, latent_dim)).astype(np.float32)

    flat_dim = 2 * 4 * mid_channels
    proj_vits = rng.normal(scale=0.6, size=(latent_dim, flat_dim)).astype(np.float32)
    vits_tr = (z_tr @ proj_vits + rng.normal(scale=0.25, size=(n_train, flat_dim))).reshape(
        n_train, 2, 4, mid_channels
    ).astype(np.float32)
    vits_te = (z_te @ proj_vits + rng.normal(scale=0.25, size=(n_test, flat_dim))).reshape(
        n_test, 2, 4, mid_channels
    ).astype(np.float32)

    proj_conv = rng.normal(scale=0.45, size=(latent_dim, flat_dim)).astype(np.float32)
    conv_tr = (z_tr @ proj_conv + rng.normal(scale=0.85, size=(n_train, flat_dim))).reshape(
        n_train, 2, 4, mid_channels
    ).astype(np.float32)
    conv_te = (z_te @ proj_conv + rng.normal(scale=0.85, size=(n_test, flat_dim))).reshape(
        n_test, 2, 4, mid_channels
    ).astype(np.float32)

    train_windows: dict[str, np.ndarray] = {}
    test_windows: dict[str, np.ndarray] = {}
    ceilings: dict[str, dict] = {}
    for idx, subj in enumerate(subjects):
        w_eeg = rng.normal(scale=0.4, size=(latent_dim, n_channels * n_win_times)).astype(np.float32)
        noise_scale = 0.45 + 0.04 * idx
        train_windows[subj] = (
            z_tr @ w_eeg + rng.normal(scale=noise_scale, size=(n_train, n_channels * n_win_times))
        ).reshape(n_train, n_channels, n_win_times).astype(np.float64)
        test_windows[subj] = (
            z_te @ w_eeg + rng.normal(scale=noise_scale, size=(n_test, n_channels * n_win_times))
        ).reshape(n_test, n_channels, n_win_times).astype(np.float64)
        ceilings[subj] = {"ceiling": 0.72 + 0.02 * idx, "source": "synthetic"}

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


def _make_synthetic_condition_summary(
    *,
    cond_key: str,
    encoder: str,
    family: str,
    transform_kind: str,
    subjects: list[str],
    ceilings: dict[str, dict],
    wiring_seeds: list[int],
    noise_seeds: list[int],
    no_dish_r: float,
    on_r: float,
    off_r: float,
) -> dict:
    no_dish_scores = {
        s: {"eeg_r": float(no_dish_r + 0.005 * i), "alpha": 100.0, "val_eeg_r": float(no_dish_r)}
        for i, s in enumerate(subjects)
    }
    no_dish_scores["average"] = {
        "eeg_r": float(no_dish_r + 0.05),
        "alpha": 100.0,
        "val_eeg_r": float(no_dish_r + 0.04),
    }

    def _rows(base_r: float) -> list[dict]:
        rows = []
        for wi, w in enumerate(wiring_seeds):
            for ni, n in enumerate(noise_seeds):
                jitter = 0.002 * (wi - 2) + 0.001 * (ni - 1)
                targets = {
                    s: {
                        "eeg_r": float(base_r + 0.005 * i + jitter),
                        "alpha": 100.0,
                        "val_eeg_r": float(base_r + jitter),
                    }
                    for i, s in enumerate(subjects)
                }
                targets["average"] = {
                    "eeg_r": float(base_r + 0.04 + jitter),
                    "alpha": 100.0,
                    "val_eeg_r": float(base_r + 0.03 + jitter),
                }
                rows.append(
                    {
                        "wiring_seed": int(w),
                        "noise_seed": int(n),
                        "train_firing_rate": 2.05,
                        "test_firing_rate": 2.01,
                        "targets": targets,
                    }
                )
        return rows

    meta = {
        "condition_key": cond_key,
        "encoder": encoder,
        "family": family,
        "role": "finalist_a" if encoder == "dinov3_vits16" else "finalist_b",
        "control": False,
        "k": 64,
        "n_frames": 8,
        "n_sites": 8,
        "stim_pad_indices": list(PADS_K64),
        "pulse_amplitude": 36.0,
        "calibrate_amplitude": False,
        "pulse_transform": {
            "encoder": encoder,
            "transform_kind": transform_kind,
            "k": 64,
            "n_frames": 8,
            "n_sites": 8,
            "n_samples_fit": 16540,
            "fit_split": "train",
        },
    }
    return summarize_condition(meta, no_dish_scores, _rows(on_r), _rows(off_r), subjects, ceilings)


def _write_synthetic_round3a_carry(
    path: Path,
    *,
    subjects: list[str],
    ceilings: dict[str, dict],
    wiring_seeds: list[int],
    noise_seeds: list[int],
    vits_transform_kind: str = "site_pulse_transform",
    conv_transform_kind: str = "pca_minmax",
    status: str = "completed",
) -> Path:
    payload = {
        "experiment": "round3a_carry",
        "status": status,
        "wiring_seeds": wiring_seeds,
        "noise_seeds": noise_seeds,
        "loaded_subjects": subjects,
        "conditions": {
            CELL_VIT_SITE: _make_synthetic_condition_summary(
                cond_key=CELL_VIT_SITE,
                encoder="dinov3_vits16",
                family="pretrained_transformer",
                transform_kind=vits_transform_kind,
                subjects=subjects,
                ceilings=ceilings,
                wiring_seeds=wiring_seeds,
                noise_seeds=noise_seeds,
                no_dish_r=0.45,
                on_r=0.315,  # 70% kept
                off_r=0.380,
            ),
            CELL_CONVNEXT_PCA: _make_synthetic_condition_summary(
                cond_key=CELL_CONVNEXT_PCA,
                encoder="dinov3_convnext_tiny",
                family="convolutional",
                transform_kind=conv_transform_kind,
                subjects=subjects,
                ceilings=ceilings,
                wiring_seeds=wiring_seeds,
                noise_seeds=noise_seeds,
                no_dish_r=0.40,
                on_r=0.208,  # 52% kept (+18 pp diagonal gap)
                off_r=0.290,
            ),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def test_round3a_2x2_config_and_modal_settings_and_no_standins():
    cfg = load_config(ROOT / "configs" / "round3a_2x2.yaml")
    r3a_cfg = load_config(ROOT / "configs" / "round3a_carry.yaml")
    modal_cfg = yaml.safe_load((ROOT / "configs" / "modal.yaml").read_text(encoding="utf-8"))

    assert cfg["dataset"]["name"] == "things-eeg2"
    c2 = cfg["round3a_2x2"]
    assert int(c2["k"]) == 64
    assert int(c2["n_sites"]) == 8
    assert int(c2["n_frames"]) == 8
    assert tuple(c2["stim_pad_indices"]) == PADS_K64
    assert float(c2["pulse_amplitude"]) == 36.0
    assert c2["wiring_seeds"] == [0, 1, 2, 3, 4]
    assert c2["noise_seeds"] == [11, 22, 33]
    assert c2["round3a_carry_path"] == "results/round3/round3a_carry.json"
    assert c2["round1_summary_path"] == "results/round1/round1_subjects.json"

    assert c2["reused_cells"]["vit_site"]["condition_key"] == CELL_VIT_SITE
    assert c2["reused_cells"]["vit_site"]["pulse_mode"] == "site_pulse_transform"
    assert c2["reused_cells"]["convnext_pca"]["condition_key"] == CELL_CONVNEXT_PCA
    assert c2["reused_cells"]["convnext_pca"]["pulse_mode"] == "pca_minmax"

    assert c2["missing_cells"]["vit_pca"]["condition_key"] == CELL_VIT_PCA
    assert c2["missing_cells"]["vit_pca"]["pulse_mode"] == "pca_minmax"
    assert c2["missing_cells"]["convnext_site"]["condition_key"] == CELL_CONVNEXT_SITE
    assert c2["missing_cells"]["convnext_site"]["pulse_mode"] == "site_pulse_transform"

    # Cache filenames must match Round 3a / Round 2 caches verbatim.
    for enc in ("dinov3_vits16", "dinov3_convnext_tiny"):
        assert (
            c2["finalists"][enc]["encoder"]["cache_filename"]
            == r3a_cfg["round3a"]["finalists"][enc]["encoder"]["cache_filename"]
        )

    assert int(modal_cfg["round3a_2x2_timeout_s"]) == 14400
    assert int(modal_cfg["round3a_2x2_memory_mb"]) == 32768

    for path in (ROOT / "src" / "round3a_2x2.py", ROOT / "scripts" / "run_round3a_2x2.py"):
        lowered = path.read_text(encoding="utf-8").lower()
        assert "mnist" not in lowered
        assert "load_digits" not in lowered


def test_both_packaging_transforms_work_on_2x4x384_arrays_strictly_train_only():
    cfg = load_config(ROOT / "configs" / "round3a_2x2.yaml")
    rng = np.random.default_rng(101)
    # Exact (n, 2, 4, 384) cache shape shared by both ViT mid7 and ConvNeXt stage2.
    tr_maps = rng.normal(size=(80, 2, 4, 384)).astype(np.float32)
    te_maps = rng.normal(size=(16, 2, 4, 384)).astype(np.float32)
    te_corrupted = te_maps * 50.0 - 250.0

    for enc_name in ("dinov3_vits16", "dinov3_convnext_tiny"):
        for mode in ("site_pulse_transform", "pca_minmax"):
            tr_a, te_a, meta = build_finalist_pulses(
                enc_name,
                tr_maps,
                te_maps,
                k=64,
                config=cfg,
                pulse_mode=mode,
                n_frames=8,
                n_sites=8,
            )
            tr_b, _, _ = build_finalist_pulses(
                enc_name,
                tr_maps,
                te_corrupted,
                k=64,
                config=cfg,
                pulse_mode=mode,
                n_frames=8,
                n_sites=8,
            )
            assert tr_a.shape == (80, 8, 8)
            assert te_a.shape == (16, 8, 8)
            assert tr_a.dtype == np.float32
            assert te_a.dtype == np.float32
            assert meta["transform_kind"] == mode
            assert meta["fit_split"] == "train"
            assert meta["n_samples_fit"] == 80
            assert float(tr_a.min()) >= 0.0 and float(tr_a.max()) <= 1.0
            assert float(te_a.min()) >= 0.0 and float(te_a.max()) <= 1.0
            # Strictly train-only: corrupting test inputs cannot alter train pulses by even 1 ULP.
            np.testing.assert_allclose(tr_a, tr_b, atol=0.0)


def test_pulse_geometry_diagnostics_rank_spectral_and_cross_pad_correlation():
    rng = np.random.default_rng(7)

    # Case 1: Identical signal broadcast across all 8 pads (rank 1 across pads per frame, rank 1 total).
    base = rng.uniform(0.0, 1.0, size=(200, 1, 1))
    rank1_pulses = np.broadcast_to(base, (200, 8, 8)).copy().astype(np.float32)
    g1 = compute_pulse_geometry_diagnostics(rank1_pulses)
    assert g1["fit_split"] == "train"
    assert g1["n_samples"] == 200
    assert g1["n_dims"] == 64
    assert g1["matrix_rank"] == 1
    assert g1["effective_rank"] == pytest.approx(1.0, abs=1e-6)
    assert g1["top1_pc_var_share"] == pytest.approx(1.0, abs=1e-6)
    assert g1["top4_pc_var_share"] == pytest.approx(1.0, abs=1e-6)
    assert g1["top8_pc_var_share"] == pytest.approx(1.0, abs=1e-6)
    assert g1["mean_pairwise_pad_corr"] == pytest.approx(1.0, abs=1e-6)
    assert len(g1["per_frame_mean_pad_corr"]) == 8

    # Case 2: Independent isotropic 64-d pulses -> full rank 64, high effective rank, ~0 pad correlation.
    iso = rng.normal(size=(600, 8, 8)).astype(np.float32)
    g2 = compute_pulse_geometry_diagnostics(iso)
    assert g2["matrix_rank"] == 64
    assert g2["effective_rank"] > 50.0
    assert 0.0 < g2["top1_pc_var_share"] < g2["top4_pc_var_share"] < g2["top8_pc_var_share"] <= 1.0
    assert abs(g2["mean_pairwise_pad_corr"]) < 0.05

    # Case 3: Constant zero-variance pad must not produce NaN.
    with_const = iso.copy()
    with_const[:, :, 0] = 0.5
    g3 = compute_pulse_geometry_diagnostics(with_const)
    assert np.isfinite(g3["mean_pairwise_pad_corr"])
    assert np.isfinite(g3["effective_rank"])
    assert g3["matrix_rank"] == 56


def test_load_and_validate_reused_cells_rejects_mismatched_transform_or_missing_file(tmp_path):
    subjects = ["sub-01", "sub-02"]
    ceilings = {"sub-01": {"ceiling": 0.75}, "sub-02": {"ceiling": 0.77}}
    reused_specs = {
        "vit_site": {
            "condition_key": CELL_VIT_SITE,
            "encoder": "dinov3_vits16",
            "pulse_mode": "site_pulse_transform",
        },
        "convnext_pca": {
            "condition_key": CELL_CONVNEXT_PCA,
            "encoder": "dinov3_convnext_tiny",
            "pulse_mode": "pca_minmax",
        },
    }

    with pytest.raises(FileNotFoundError):
        load_and_validate_reused_cells(
            tmp_path / "does_not_exist.json",
            reused_specs=reused_specs,
            expected_subjects=subjects,
            expected_wiring_seeds=[0, 1],
            expected_noise_seeds=[11, 22],
            expected_pads=PADS_K64,
            expected_amplitude=36.0,
        )

    # Wrong transform_kind on ViT cell must fail loudly.
    bad_transform = _write_synthetic_round3a_carry(
        tmp_path / "bad_transform.json",
        subjects=subjects,
        ceilings=ceilings,
        wiring_seeds=[0, 1],
        noise_seeds=[11, 22],
        vits_transform_kind="pca_minmax",
    )
    with pytest.raises(ValueError, match="transform_kind mismatch"):
        load_and_validate_reused_cells(
            bad_transform,
            reused_specs=reused_specs,
            expected_subjects=subjects,
            expected_wiring_seeds=[0, 1],
            expected_noise_seeds=[11, 22],
            expected_pads=PADS_K64,
            expected_amplitude=36.0,
        )

    # Incomplete carry run must fail loudly.
    bad_status = _write_synthetic_round3a_carry(
        tmp_path / "bad_status.json",
        subjects=subjects,
        ceilings=ceilings,
        wiring_seeds=[0, 1],
        noise_seeds=[11, 22],
        status="sanity_check_failed",
    )
    with pytest.raises(ValueError, match="status='completed'"):
        load_and_validate_reused_cells(
            bad_status,
            reused_specs=reused_specs,
            expected_subjects=subjects,
            expected_wiring_seeds=[0, 1],
            expected_noise_seeds=[11, 22],
            expected_pads=PADS_K64,
            expected_amplitude=36.0,
        )

    # Valid carry file succeeds.
    good_path = _write_synthetic_round3a_carry(
        tmp_path / "good.json",
        subjects=subjects,
        ceilings=ceilings,
        wiring_seeds=[0, 1],
        noise_seeds=[11, 22],
    )
    reused = load_and_validate_reused_cells(
        good_path,
        reused_specs=reused_specs,
        expected_subjects=subjects,
        expected_wiring_seeds=[0, 1],
        expected_noise_seeds=[11, 22],
        expected_pads=PADS_K64,
        expected_amplitude=36.0,
    )
    assert set(reused.keys()) == {CELL_VIT_SITE, CELL_CONVNEXT_PCA}
    assert reused[CELL_VIT_SITE]["meta"]["reused"] is True
    assert reused[CELL_CONVNEXT_PCA]["meta"]["packaging"] == "pca_minmax"


def test_2x2_decomposition_exact_identities_and_verdict_classification():
    subjects = [f"sub-{i:02d}" for i in range(1, 11)]
    ceilings = {s: {"ceiling": 0.75, "source": "synthetic"} for s in subjects}
    w_seeds = [0, 1, 2, 3, 4]
    n_seeds = [11, 22, 33]

    def _build_case(vs_kept: float, vp_kept: float, cs_kept: float, cp_kept: float):
        # Use uniform no_dish_r = 0.50 on all subjects so kept_fraction_on is exact.
        def _cond(key, enc, fam, kind, kept):
            no_dish_scores = {
                s: {"eeg_r": 0.50, "alpha": 100.0, "val_eeg_r": 0.48} for s in subjects
            }
            no_dish_scores["average"] = {"eeg_r": 0.55, "alpha": 100.0, "val_eeg_r": 0.53}
            on_r = 0.50 * kept
            off_r = 0.50 * min(0.95, kept + 0.10)
            on_rows = [
                {
                    "wiring_seed": w,
                    "noise_seed": n,
                    "train_firing_rate": 2.0,
                    "test_firing_rate": 2.0,
                    "targets": {
                        **{s: {"eeg_r": on_r, "alpha": 100.0, "val_eeg_r": on_r} for s in subjects},
                        "average": {"eeg_r": on_r + 0.03, "alpha": 100.0, "val_eeg_r": on_r + 0.02},
                    },
                }
                for w in w_seeds
                for n in n_seeds
            ]
            off_rows = [
                {
                    "wiring_seed": w,
                    "noise_seed": n,
                    "train_firing_rate": 1.8,
                    "test_firing_rate": 1.8,
                    "targets": {
                        **{s: {"eeg_r": off_r, "alpha": 100.0, "val_eeg_r": off_r} for s in subjects},
                        "average": {"eeg_r": off_r + 0.03, "alpha": 100.0, "val_eeg_r": off_r + 0.02},
                    },
                }
                for w in w_seeds
                for n in n_seeds
            ]
            meta = {
                "condition_key": key,
                "encoder": enc,
                "family": fam,
                "k": 64,
                "n_sites": 8,
                "pulse_amplitude": 36.0,
                "packaging": kind,
                "pulse_transform": {"transform_kind": kind},
            }
            return summarize_condition(meta, no_dish_scores, on_rows, off_rows, subjects, ceilings)

        conds = {
            CELL_VIT_SITE: _cond(CELL_VIT_SITE, "dinov3_vits16", "pretrained_transformer", "site_pulse_transform", vs_kept),
            CELL_VIT_PCA: _cond(CELL_VIT_PCA, "dinov3_vits16", "pretrained_transformer", "pca_minmax", vp_kept),
            CELL_CONVNEXT_SITE: _cond(CELL_CONVNEXT_SITE, "dinov3_convnext_tiny", "convolutional", "site_pulse_transform", cs_kept),
            CELL_CONVNEXT_PCA: _cond(CELL_CONVNEXT_PCA, "dinov3_convnext_tiny", "convolutional", "pca_minmax", cp_kept),
        }
        comps = {
            "arch_under_site": build_paired_comparison(
                name="arch_under_site",
                label="Arch (site)",
                condition_a=CELL_VIT_SITE,
                condition_b=CELL_CONVNEXT_SITE,
                conditions=conds,
                loaded_subjects=subjects,
            ),
            "arch_under_pca": build_paired_comparison(
                name="arch_under_pca",
                label="Arch (pca)",
                condition_a=CELL_VIT_PCA,
                condition_b=CELL_CONVNEXT_PCA,
                conditions=conds,
                loaded_subjects=subjects,
            ),
            "packaging_within_vit": build_paired_comparison(
                name="packaging_within_vit",
                label="Pack (ViT)",
                condition_a=CELL_VIT_SITE,
                condition_b=CELL_VIT_PCA,
                conditions=conds,
                loaded_subjects=subjects,
            ),
            "packaging_within_convnext": build_paired_comparison(
                name="packaging_within_convnext",
                label="Pack (ConvNeXt)",
                condition_a=CELL_CONVNEXT_SITE,
                condition_b=CELL_CONVNEXT_PCA,
                conditions=conds,
                loaded_subjects=subjects,
            ),
        }
        decomp = compute_2x2_decomposition(conds, subjects)
        verdict = classify_2x2_verdict(decomp, comps)
        return decomp, comps, verdict

    # 1. Pure packaging effect: site=0.70, pca=0.52 regardless of architecture.
    d_pack, c_pack, v_pack = _build_case(0.70, 0.52, 0.70, 0.52)
    kp = d_pack["mean_across_subjects"]["kept_fraction_on"]
    assert kp["main_architecture"] == pytest.approx(0.0, abs=1e-12)
    assert kp["main_packaging"] == pytest.approx(0.18, abs=1e-12)
    assert kp["interaction"] == pytest.approx(0.0, abs=1e-12)
    assert kp["main_architecture"] + kp["main_packaging"] == pytest.approx(
        kp["diagonal_vit_site_minus_convnext_pca"], abs=1e-12
    )
    assert c_pack["packaging_within_vit"]["aggregate"]["total_seed_pairs"] == 150
    assert c_pack["packaging_within_vit"]["aggregate"]["total_seed_wins_on_kept"] == 150
    assert v_pack["driver"] == "packaging"
    assert v_pack["has_material_interaction"] is False
    assert "150/150" in v_pack["summary"]

    # 2. Pure architecture effect: ViT=0.70, ConvNeXt=0.52 regardless of packaging.
    d_arch, c_arch, v_arch = _build_case(0.70, 0.70, 0.52, 0.52)
    ka = d_arch["mean_across_subjects"]["kept_fraction_on"]
    assert ka["main_architecture"] == pytest.approx(0.18, abs=1e-12)
    assert ka["main_packaging"] == pytest.approx(0.0, abs=1e-12)
    assert ka["interaction"] == pytest.approx(0.0, abs=1e-12)
    assert c_arch["arch_under_site"]["aggregate"]["total_seed_wins_on_kept"] == 150
    assert c_arch["arch_under_pca"]["aggregate"]["total_seed_wins_on_kept"] == 150
    assert v_arch["driver"] == "architecture"

    # 3. Both effects + material interaction: VS=0.72, VP=0.58, CS=0.56, CP=0.50.
    #    arch_site=+0.16, arch_pca=+0.08 -> main_arch=+0.12
    #    pack_vit=+0.14,  pack_conv=+0.06 -> main_pack=+0.10
    #    interaction = +0.08, diagonal = +0.22 = 0.12 + 0.10.
    d_both, _, v_both = _build_case(0.72, 0.58, 0.56, 0.50)
    kb = d_both["mean_across_subjects"]["kept_fraction_on"]
    assert kb["main_architecture"] == pytest.approx(0.12, abs=1e-12)
    assert kb["main_packaging"] == pytest.approx(0.10, abs=1e-12)
    assert kb["interaction"] == pytest.approx(0.08, abs=1e-12)
    assert kb["diagonal_vit_site_minus_convnext_pca"] == pytest.approx(0.22, abs=1e-12)
    assert kb["main_architecture"] + kb["main_packaging"] == pytest.approx(
        kb["diagonal_vit_site_minus_convnext_pca"], abs=1e-12
    )
    assert (kb["vit_site"] - kb["vit_pca"]) - (kb["convnext_site"] - kb["convnext_pca"]) == pytest.approx(
        kb["interaction"], abs=1e-12
    )
    assert (kb["vit_site"] - kb["convnext_site"]) - (kb["vit_pca"] - kb["convnext_pca"]) == pytest.approx(
        kb["interaction"], abs=1e-12
    )
    assert v_both["driver"] == "both"
    assert v_both["has_material_interaction"] is True

    # 4. Negligible differences -> "neither".
    _, _, v_none = _build_case(0.60, 0.605, 0.598, 0.602)
    assert v_none["driver"] == "neither"


def test_end_to_end_round3a_2x2_reuses_2_cells_runs_62_units_and_resumes_idempotently(tmp_path):
    cfg = _fast_2x2_config(full_5x3_seeds=True)
    subjects = ["sub-01", "sub-02"]
    ds = _make_synthetic_4d_dataset(n_train=84, n_test=16, n_fit=68, mid_channels=16, subjects=tuple(subjects), seed=13)

    results_dir = tmp_path / "results_round3"
    carry_path = _write_synthetic_round3a_carry(
        results_dir / "round3a_carry.json",
        subjects=subjects,
        ceilings=ds["ceilings"],
        wiring_seeds=[0, 1, 2, 3, 4],
        noise_seeds=[11, 22, 33],
    )
    carry_bytes_before = carry_path.read_bytes()

    commits_run1: list[str] = []
    summary1 = run_round3a_2x2_experiment(
        config=cfg,
        feature_loader=lambda enc: ds["features"][enc],
        loaded_subjects=subjects,
        excluded_subjects=[],
        train_windows=ds["train_windows"],
        test_windows=ds["test_windows"],
        ceilings_resolved=ds["ceilings"],
        fit_idx=ds["fit_idx"],
        val_idx=ds["val_idx"],
        results_dir=results_dir,
        round3a_carry_path=carry_path,
        device="cpu",
        on_checkpoint=lambda k, _p: commits_run1.append(k),
    )

    # Exact 62 units: 2 missing cells x (1 no_dish + 2 modes x 15 seeds) = 62 units!
    assert summary1["status"] == "completed"
    assert summary1["completed_units"] == 62
    assert summary1["total_units"] == 62
    # 62 unit checkpoints + 1 __complete__ commit = 63 callbacks.
    assert len(commits_run1) == 63
    assert commits_run1[-1] == "__complete__"

    # Verify reused vs computed cells.
    assert summary1["reused_cells"] == [CELL_VIT_SITE, CELL_CONVNEXT_PCA]
    assert summary1["computed_cells"] == [CELL_VIT_PCA, CELL_CONVNEXT_SITE]
    assert set(summary1["conditions"].keys()) == {
        CELL_VIT_SITE,
        CELL_VIT_PCA,
        CELL_CONVNEXT_SITE,
        CELL_CONVNEXT_PCA,
    }
    assert set(summary1["pulse_geometry"].keys()) == {
        CELL_VIT_SITE,
        CELL_VIT_PCA,
        CELL_CONVNEXT_SITE,
        CELL_CONVNEXT_PCA,
    }
    assert set(summary1["comparisons"].keys()) == {
        "arch_under_site",
        "arch_under_pca",
        "packaging_within_vit",
        "packaging_within_convnext",
    }

    # Verify ZERO checkpoints or spike files were created for the 2 reused cells.
    ckpt_files = sorted(p.name for p in (results_dir / "round3a_2x2_checkpoints").glob("*.json"))
    assert len(ckpt_files) == 62
    assert not any(f"_{CELL_VIT_SITE}_" in name or name == f"no_dish_{CELL_VIT_SITE}.json" for name in ckpt_files)
    assert not any(f"_{CELL_CONVNEXT_PCA}_" in name or name == f"no_dish_{CELL_CONVNEXT_PCA}.json" for name in ckpt_files)

    spike_files = sorted((results_dir / "round3a_2x2_spikes").glob("*.npy"))
    # 2 missing cells x 2 modes x 15 seeds x 2 splits (train/test) = 120 float16 files.
    assert len(spike_files) == 120
    sample_spike = np.load(spike_files[0])
    assert sample_spike.dtype == np.float16

    # round3a_carry.json MUST remain strictly untouched.
    assert carry_path.read_bytes() == carry_bytes_before

    # Verify outputs: round3a_2x2.json, GATE3A_2X2.md, round3a_2x2_progress.md.
    saved_json = json.loads((results_dir / "round3a_2x2.json").read_text(encoding="utf-8"))
    assert saved_json["total_units"] == 62
    assert saved_json["verdict"]["driver"] in {"architecture", "packaging", "both", "neither"}

    gate_md = (results_dir / "GATE3A_2X2.md").read_text(encoding="utf-8")
    assert "Verdict & 2×2 Main-Effect Decomposition" in gate_md
    assert "Full 2×2 Summary Table" in gate_md
    assert "Pulse Geometry Diagnostics" in gate_md
    assert "Architecture Effect under `site_pulse_transform`" in gate_md
    assert "Architecture Effect under `pca_minmax`" in gate_md
    assert "Packaging Effect within ViT" in gate_md
    assert "Packaging Effect within ConvNeXt" in gate_md

    progress_md = (results_dir / "round3a_2x2_progress.md").read_text(encoding="utf-8")
    assert "62/62" in progress_md
    assert "fire=" in progress_md

    # Simulate preemption: delete 2 checkpoints (keep spikes) and resume.
    del_paths = [
        results_dir / "round3a_2x2_checkpoints" / f"dish_{CELL_VIT_PCA}_connections_on_w0_n11.json",
        results_dir / "round3a_2x2_checkpoints" / f"dish_{CELL_CONVNEXT_SITE}_connections_off_w4_n33.json",
    ]
    for p in del_paths:
        assert p.is_file()
        p.unlink()

    commits_run2: list[str] = []
    summary2 = run_round3a_2x2_experiment(
        config=cfg,
        feature_loader=lambda enc: ds["features"][enc],
        loaded_subjects=subjects,
        excluded_subjects=[],
        train_windows=ds["train_windows"],
        test_windows=ds["test_windows"],
        ceilings_resolved=ds["ceilings"],
        fit_idx=ds["fit_idx"],
        val_idx=ds["val_idx"],
        results_dir=results_dir,
        round3a_carry_path=carry_path,
        device="cpu",
        on_checkpoint=lambda k, _p: commits_run2.append(k),
    )
    assert commits_run2 == [
        f"dish_{CELL_VIT_PCA}_connections_on_w0_n11",
        f"dish_{CELL_CONVNEXT_SITE}_connections_off_w4_n33",
        "__complete__",
    ]
    for cond_key in summary1["conditions"]:
        for subj in subjects:
            s1 = summary1["conditions"][cond_key]["per_subject"][subj]
            s2 = summary2["conditions"][cond_key]["per_subject"][subj]
            assert s2["no_dish_eeg_r"] == pytest.approx(s1["no_dish_eeg_r"], abs=1e-12)
            assert s2["connections_on_eeg_r"] == pytest.approx(s1["connections_on_eeg_r"], abs=1e-12)
            assert s2["connections_off_eeg_r"] == pytest.approx(s1["connections_off_eeg_r"], abs=1e-12)

    # Full resume with all 62 checkpoints intact should only fire __complete__.
    commits_run3: list[str] = []
    summary3 = run_round3a_2x2_experiment(
        config=cfg,
        feature_loader=lambda enc: ds["features"][enc],
        loaded_subjects=subjects,
        excluded_subjects=[],
        train_windows=ds["train_windows"],
        test_windows=ds["test_windows"],
        ceilings_resolved=ds["ceilings"],
        fit_idx=ds["fit_idx"],
        val_idx=ds["val_idx"],
        results_dir=results_dir,
        round3a_carry_path=carry_path,
        device="cpu",
        on_checkpoint=lambda k, _p: commits_run3.append(k),
    )
    assert commits_run3 == ["__complete__"]
    assert summary3["completed_units"] == 62


def test_modal_run_round3a_2x2_wiring_cli_detached_and_committer(
    tmp_path, monkeypatch, capsys
):
    import torch

    # 1. scripts/run_modal.py exposes round3a_2x2 with --detach.
    recorded_cmds: list[list[str]] = []
    monkeypatch.setattr(run_modal, "_ensure_auth", lambda: None)
    monkeypatch.setattr(run_modal, "_modal_bin", lambda: "/fake/modal")
    monkeypatch.setattr(
        run_modal.subprocess,
        "run",
        lambda cmd, check, cwd, env: recorded_cmds.append(list(cmd)),
    )
    monkeypatch.setattr(sys, "argv", ["run_modal.py", "round3a_2x2"])
    run_modal.main()
    assert len(recorded_cmds) == 1
    assert recorded_cmds[0][:3] == ["/fake/modal", "run", "--detach"]
    assert recorded_cmds[0][recorded_cmds[0].index("--action") + 1] == "round3a_2x2"

    # 2. scripts/modal_app.py main(action="round3a_2x2") spawns detached run_round3a_2x2.
    spawned: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(
            modal_app,
            "run_round3a_2x2",
            SimpleNamespace(
                spawn=lambda: (
                    spawned.append("run_round3a_2x2")
                    or SimpleNamespace(object_id="fc-run_round3a_2x2-888")
                )
            ),
        )
        mp.setattr(modal_app, "app", SimpleNamespace(app_id="ap-r3a2x2-test"))
        capsys.readouterr()
        modal_app.main.info.raw_f(action="round3a_2x2")
        out = capsys.readouterr().out
        payload = json.loads(out[out.index("{") : out.rindex("}") + 1])
    assert spawned == ["run_round3a_2x2"]
    assert payload["function"] == "run_round3a_2x2"
    assert payload["call_id"] == "fc-run_round3a_2x2-888"
    assert payload["status"] == "spawned"

    # 3. _require_round3a_2x2_data validates 10 subjects, caches, AND round3a_carry.json.
    vol = tmp_path / "vol"
    (vol / "data" / "extracted" / "training_images").mkdir(parents=True)
    (vol / "data" / "extracted" / "test_images").mkdir(parents=True)
    (vol / "data" / "raw").mkdir(parents=True)
    (vol / "data" / "raw" / "image_metadata.npy").write_bytes(b"ok")
    (vol / "data" / "weights").mkdir(parents=True)
    (vol / "data" / "weights" / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth").write_bytes(b"w")
    (vol / "data" / "cache").mkdir(parents=True)
    (vol / "data" / "cache" / "train_dinov3_vits16_mid7_pool2x4.npy").write_bytes(b"v")
    (vol / "data" / "cache" / "test_dinov3_vits16_mid7_pool2x4.npy").write_bytes(b"v")
    (vol / "data" / "cache" / "train_dinov3_convnext_tiny_stage2_pool2x4.npy").write_bytes(b"c")
    (vol / "data" / "cache" / "test_dinov3_convnext_tiny_stage2_pool2x4.npy").write_bytes(b"c")
    for idx in range(1, 11):
        sdir = vol / "data" / "extracted" / f"sub-{idx:02d}"
        sdir.mkdir(parents=True)
        (sdir / "preprocessed_eeg_training.npy").write_bytes(b"tr")
        (sdir / "preprocessed_eeg_test.npy").write_bytes(b"te")

    monkeypatch.setattr(modal_app, "VOLUME_MOUNT", str(vol))
    with pytest.raises(FileNotFoundError, match="round3a_carry.json"):
        modal_app._require_round3a_2x2_data()

    carry_vol_path = vol / "results" / "round3" / "round3a_carry.json"
    carry_vol_path.parent.mkdir(parents=True, exist_ok=True)
    carry_vol_path.write_text("{}\n", encoding="utf-8")
    status = modal_app._require_round3a_2x2_data()
    assert status["round3a_carry_present"] is True
    assert status["vits_maps_cached"] is True
    assert status["convnext_maps_cached"] is True

    # 4. run_round3a_2x2.local() wires reload, CUDA runtime config, _make_checkpoint_committer("round3a_2x2"), and commit.
    remote = tmp_path / "remote"
    (remote / "configs").mkdir(parents=True)
    (remote / "configs" / "round3a_2x2.yaml").write_text(
        (ROOT / "configs" / "round3a_2x2.yaml").read_text(encoding="utf-8"),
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

    import scripts.run_round3a_2x2 as r3a_2x2_script

    def fake_run_round3a_2x2(*, config_path, device="auto", on_checkpoint=None):
        loaded = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        assert loaded["encoder"]["device"] == "cuda"
        assert loaded["paths"]["project_root"] == str(remote)
        assert device == "cuda"
        assert on_checkpoint is not None
        wrapped = _wrap_on_checkpoint(on_checkpoint)
        assert wrapped is not None
        wrapped(f"no_dish_{CELL_VIT_PCA}", Path("/tmp/no_dish.json"))
        wrapped(f"dish_{CELL_CONVNEXT_SITE}_connections_on_w0_n11", Path("/tmp/w0.json"))
        out_dir = Path(remote) / "results" / "round3"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "GATE3A_2X2.md").write_text("# Gate 3a 2x2\n", encoding="utf-8")
        (out_dir / "round3a_2x2.json").write_text("{}\n", encoding="utf-8")
        return {
            "status": "completed",
            "verdict": {"driver": "packaging"},
            "completed_units": 62,
            "total_units": 62,
        }

    monkeypatch.setattr(r3a_2x2_script, "run_round3a_2x2", fake_run_round3a_2x2)
    capsys.readouterr()
    res = modal_app.run_round3a_2x2.local()
    out = capsys.readouterr().out
    assert events == ["reload", "commit", "commit", "commit"]
    assert "modal volume.commit() after round3a_2x2 (key=no_dish_dinov3_vits16_pca_k64)" in out
    assert "modal volume.commit() after round3a_2x2 (key=dish_dinov3_convnext_tiny_site_k64_connections_on_w0_n11)" in out
    assert res["status"] == "completed"
    assert res["driver"] == "packaging"
    assert res["completed_units"] == 62
    assert res["total_units"] == 62
    assert res["gate3a_2x2_written"] is True
    assert res["summary_json_written"] is True

    # 5. Verify modal_app.py never passes raw volume.commit as on_checkpoint to run_round3a_2x2.
    modal_source = (ROOT / "scripts" / "modal_app.py").read_text(encoding="utf-8")
    assert 'on_checkpoint=_make_checkpoint_committer("round3a_2x2")' in modal_source
    assert "on_checkpoint=volume.commit" not in modal_source
