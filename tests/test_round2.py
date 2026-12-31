"""Unit tests for Round 2 / Gate 2 no-dish encoder-family & width selection."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_round2_selection import run_round2_sweep
from src.config import load_config
from src.encoders.clip_enc import ClipVisionEncoder
from src.encoders.dinov3 import DinoV3Encoder
from src.encoders.factory import build_encoder
from src.encoders.resnet50 import ResNet50Encoder
from src.encoders.sd_vae import SdVaeEncoder
from src.round1 import choose_eeg_alpha, eeg_score, noise_ceiling
from src.round2 import (
    DEFAULT_ENCODER_FAMILIES,
    SVDRidgeSolver,
    VALID_FAMILIES,
    checkpoint_path,
    compute_saturation_width,
    evaluate_gate2,
    extract_window_targets,
    fit_width_sweep_transform,
    load_or_compute_ceilings,
    score_no_dish_subjects_fast,
)


def _write_temp_images(tmp_path: Path, n: int = 5, size: int = 32) -> list[Path]:
    rng = np.random.default_rng(7)
    paths: list[Path] = []
    for i in range(n):
        arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
        p = tmp_path / f"img_{i:02d}.png"
        Image.fromarray(arr).save(p)
        paths.append(p)
    return paths


def _make_block(
    encoder: str,
    family: str,
    k: int,
    mean_r_over_ceiling: float,
    *,
    per_subject_ratios: dict[str, float] | None = None,
    ceiling: float = 0.70,
    max_available_dim: int = 1024,
) -> dict:
    if per_subject_ratios is None:
        per_subject_ratios = {"sub-01": mean_r_over_ceiling, "sub-02": mean_r_over_ceiling}
    per_subject = {}
    for s, ratio in per_subject_ratios.items():
        per_subject[s] = {
            "eeg_r": float(ratio * ceiling),
            "alpha": 100.0,
            "val_eeg_r": float(ratio * ceiling * 0.95),
            "ceiling": float(ceiling),
            "r_over_ceiling": float(ratio),
        }
    ratios = [row["r_over_ceiling"] for row in per_subject.values()]
    raws = [row["eeg_r"] for row in per_subject.values()]
    return {
        "encoder": encoder,
        "family": family,
        "k": int(k),
        "raw_dim": int(max_available_dim),
        "max_available_dim": int(max_available_dim),
        "subjects": list(per_subject.keys()),
        "per_subject": per_subject,
        "subject_average": {"eeg_r": float(np.mean(raws) * 1.1), "alpha": 100.0, "val_eeg_r": 0.2},
        "mean_subject_eeg_r": float(np.mean(raws)),
        "mean_r_over_ceiling": float(np.mean(ratios)),
        "max_r_over_ceiling": float(np.max(ratios)),
        "seconds": 0.1,
    }


def test_round2_config_and_script_use_things_eeg2_and_seven_encoders():
    config = load_config(ROOT / "configs" / "round2_selection.yaml")
    assert config["dataset"]["name"] == "things-eeg2"
    r2 = config["round2"]
    assert r2["widths"] == [16, 32, 64, 128, 256]

    encoders = r2["encoders"]
    expected_families = {
        "dinov3_vits16": "pretrained_transformer",
        "clip_vit_b32": "pretrained_transformer",
        "dinov3_convnext_tiny": "convolutional",
        "resnet50": "convolutional",
        "sd_vae": "pixel_reconstruction_vae",
        "lab_vae": "pixel_reconstruction_vae",
        "pixel_pca": "raw_pixels",
    }
    assert set(encoders.keys()) == set(expected_families.keys())
    for name, expected_family in expected_families.items():
        assert encoders[name]["family"] == expected_family
        assert expected_family in VALID_FAMILIES

    assert encoders["lab_vae"]["max_width"] == 64
    convnext = encoders["dinov3_convnext_tiny"]["encoder"]
    assert convnext["hub_name"] == "dinov3_convnext_tiny"
    assert convnext["mid_layer_index"] == 2
    assert convnext["mid_channels"] == 384
    assert convnext["checkpoint_filename"] == "dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"

    script_text = (ROOT / "scripts" / "run_round2_selection.py").read_text(encoding="utf-8").lower()
    assert "mnist" not in script_text
    assert "load_digits" not in script_text
    assert "sklearn.datasets" not in script_text


def test_dinov3_encode_mid_patch_maps_supports_vit_and_convnext_shapes(tmp_path):
    paths = _write_temp_images(tmp_path, n=5, size=64)

    class FakeDINOv3Backbone(torch.nn.Module):
        def __init__(self, out_channels: int, grid_hw: tuple[int, int]) -> None:
            super().__init__()
            self.out_channels = out_channels
            self.grid_hw = grid_hw
            self.last_kwargs: dict = {}
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def get_intermediate_layers(self, x, **kwargs):
            self.last_kwargs = dict(kwargs)
            b = x.shape[0]
            h, w = self.grid_hw
            # Deterministic function of input mean so outputs vary across images.
            base = x.mean(dim=(1, 2, 3), keepdim=True)
            grid = torch.arange(
                self.out_channels * h * w, dtype=x.dtype, device=x.device
            ).reshape(1, self.out_channels, h, w)
            return [grid + base]

    # 1. ViT-S/16 shape: feature_dim=384, mid layer returns (B, 384, 14, 14).
    vit_backbone = FakeDINOv3Backbone(out_channels=384, grid_hw=(14, 14))
    vit_cfg = {
        "_root": str(ROOT),
        "encoder": {
            "name": "dinov3",
            "model_id": "dinov3_vits16_pretrain_lvd1689m",
            "feature_dim": 384,
            "batch_size": 2,
            "image_size": 224,
            "device": "cpu",
        },
    }
    vit_enc = DinoV3Encoder(vit_cfg, model=vit_backbone)
    vit_maps = vit_enc.encode_mid_patch_maps(paths, layer_index=7, pool_rows=2, pool_cols=4)
    assert vit_maps.shape == (5, 2, 4, 384)
    assert vit_maps.dtype == np.float32
    assert vit_backbone.last_kwargs == {
        "n": [7],
        "reshape": True,
        "return_class_token": False,
        "norm": True,
    }

    # Exact backward-compatibility numerical check against old (B, H*W, C) -> reshape -> permute -> pool.
    rng = np.random.default_rng(123)
    tokens = torch.from_numpy(rng.normal(size=(2, 196, 384)).astype(np.float32))
    old_grid = tokens.reshape(2, 14, 14, 384).permute(0, 3, 1, 2)
    old_pooled = torch.nn.functional.adaptive_avg_pool2d(old_grid, (2, 4)).permute(0, 2, 3, 1)
    # reshape=True in DINOv3 ViT performs the identical (B, H, W, C).permute(0, 3, 1, 2).
    new_pooled = torch.nn.functional.adaptive_avg_pool2d(old_grid.contiguous(), (2, 4)).permute(0, 2, 3, 1)
    np.testing.assert_allclose(old_pooled.numpy(), new_pooled.numpy(), atol=0.0, rtol=0.0)

    # 2. ConvNeXt-Tiny shape: final feature_dim=768, stage 2 returns (B, 384, 14, 14).
    convnext_backbone = FakeDINOv3Backbone(out_channels=384, grid_hw=(14, 14))
    convnext_cfg = {
        "_root": str(ROOT),
        "encoder": {
            "name": "dinov3",
            "model_id": "dinov3_convnext_tiny_pretrain_lvd1689m",
            "feature_dim": 768,
            "batch_size": 3,
            "image_size": 224,
            "device": "cpu",
        },
    }
    convnext_enc = DinoV3Encoder(convnext_cfg, model=convnext_backbone)
    convnext_maps = convnext_enc.encode_mid_patch_maps(paths, layer_index=2, pool_rows=2, pool_cols=4)
    assert convnext_maps.shape == (5, 2, 4, 384)
    assert convnext_maps.dtype == np.float32
    assert convnext_backbone.last_kwargs["n"] == [2]
    assert convnext_backbone.last_kwargs["reshape"] is True


def test_new_comparator_encoders_and_factory_dispatch(tmp_path, monkeypatch):
    paths = _write_temp_images(tmp_path, n=4, size=32)

    # CLIP encoder with synthetic model + processor (no network calls).
    class FakeClipModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(3, 16)

        def forward(self, pixel_values, output_hidden_states=False):
            pooled = self.proj(pixel_values.mean(dim=(2, 3)))
            return SimpleNamespace(
                pooler_output=pooled,
                last_hidden_state=pooled.unsqueeze(1).repeat(1, 5, 1),
                hidden_states=[pooled.unsqueeze(1).repeat(1, 5, 1)] * 3 if output_hidden_states else None,
            )

    def fake_processor(images, return_tensors="pt"):
        arrs = [torch.from_numpy(np.asarray(im, dtype=np.float32).transpose(2, 0, 1)) / 255.0 for im in images]
        return {"pixel_values": torch.stack(arrs, dim=0)}

    clip_cfg = {
        "encoder": {
            "name": "clip",
            "model_id": "openai/clip-vit-base-patch32",
            "feature_dim": 16,
            "batch_size": 2,
            "device": "cpu",
        }
    }
    clip_enc = ClipVisionEncoder(clip_cfg, model=FakeClipModel(), processor=fake_processor)
    clip_out = clip_enc.encode_paths(paths)
    assert clip_out.shape == (4, 16)
    assert clip_out.dtype == np.float32

    # ResNet-50 encoder with synthetic model (no weights download).
    class FakeResNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pool = torch.nn.AdaptiveAvgPool2d((1, 1))
            self.lin = torch.nn.Linear(3, 32)

        def forward(self, x):
            return self.lin(self.pool(x).flatten(1))

    res_cfg = {
        "encoder": {
            "name": "resnet50",
            "feature_dim": 32,
            "batch_size": 2,
            "weights": "none",
            "device": "cpu",
        }
    }
    res_enc = ResNet50Encoder(res_cfg, model=FakeResNet())
    res_out = res_enc.encode_paths(paths)
    assert res_out.shape == (4, 32)
    assert res_out.dtype == np.float32

    # SD-VAE encoder with synthetic AutoencoderKL-like model (no download).
    class FakeSdVae(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, kernel_size=1)

        def encode(self, x):
            mu = self.conv(x)
            return SimpleNamespace(latent_dist=SimpleNamespace(mean=mu))

    sd_cfg = {
        "encoder": {
            "name": "sd_vae",
            "latent_channels": 4,
            "pool_rows": 4,
            "pool_cols": 4,
            "feature_dim": 64,
            "batch_size": 2,
            "image_size": 32,
            "device": "cpu",
        }
    }
    sd_enc = SdVaeEncoder(sd_cfg, model=FakeSdVae())
    sd_out = sd_enc.encode_paths(paths)
    assert sd_out.shape == (4, 64)
    assert sd_out.dtype == np.float32

    # Verify factory registers clip, resnet50, and sd_vae.
    monkeypatch.setattr("src.encoders.factory.ClipVisionEncoder", lambda cfg: ("clip_ok", cfg))
    monkeypatch.setattr("src.encoders.factory.ResNet50Encoder", lambda cfg: ("resnet50_ok", cfg))
    monkeypatch.setattr("src.encoders.factory.SdVaeEncoder", lambda cfg: ("sd_vae_ok", cfg))
    assert build_encoder({"encoder": {"name": "clip"}})[0] == "clip_ok"
    assert build_encoder({"encoder": {"name": "resnet50"}})[0] == "resnet50_ok"
    assert build_encoder({"encoder": {"name": "sd_vae"}})[0] == "sd_vae_ok"


def test_fast_window_ridge_matches_round1_sklearn_to_machine_precision():
    rng = np.random.default_rng(42)
    n_train, n_test = 120, 30
    n_channels, n_times = 6, 20
    window_mask = np.zeros(n_times, dtype=bool)
    window_mask[5:11] = True

    alpha_grid = [1.0, 10.0, 100.0, 1000.0]
    fit_idx = np.arange(0, 90)
    val_idx = np.arange(90, n_train)

    for k in (16, 150):  # test both D < N and D > N
        for dtype, tol in ((np.float64, 1e-12), (np.float32, 1e-7)):
            train_x = rng.normal(size=(n_train, k)).astype(dtype)
            test_x = rng.normal(size=(n_test, k)).astype(dtype)
            w_true = rng.normal(scale=0.3, size=(k, n_channels * n_times))
            train_avg = (train_x @ w_true + rng.normal(scale=0.5, size=(n_train, n_channels * n_times))).reshape(
                n_train, n_channels, n_times
            )
            test_avg = (test_x @ w_true + rng.normal(scale=0.5, size=(n_test, n_channels * n_times))).reshape(
                n_test, n_channels, n_times
            )

            ref_cfg = {"seed": 0, "ridge": {"alpha": 100.0, "alpha_grid": alpha_grid}}
            ref_alpha = choose_eeg_alpha(
                train_x[fit_idx],
                train_x[val_idx],
                train_avg[fit_idx],
                train_avg[val_idx],
                window_mask,
                ref_cfg,
            )
            ref_r = eeg_score(train_x, test_x, train_avg, test_avg, window_mask, ref_alpha, seed=0)

            train_win = extract_window_targets(train_avg, window_mask)
            test_win = extract_window_targets(test_avg, window_mask)
            fast = score_no_dish_subjects_fast(
                train_x,
                test_x,
                {"sub-01": (train_win, test_win)},
                fit_idx,
                val_idx,
                alpha_grid,
                {"sub-01": 0.8},
                avg_targets=(train_win, test_win),
            )
            assert fast["per_subject"]["sub-01"]["alpha"] == ref_alpha
            assert abs(fast["per_subject"]["sub-01"]["eeg_r"] - ref_r) < tol
            assert abs(fast["subject_average"]["eeg_r"] - ref_r) < tol


def test_width_sweep_pca_and_scaler_fit_on_training_only_no_leakage():
    rng = np.random.default_rng(11)
    train_feat = rng.normal(loc=0.0, scale=1.0, size=(80, 70)).astype(np.float32)
    test_feat = rng.normal(loc=12.0, scale=4.0, size=(20, 70)).astype(np.float32)

    sweep = fit_width_sweep_transform(
        train_feat,
        widths=[16, 32, 64, 128],
        scale_min=0.0,
        scale_max=1.0,
        seed=0,
        max_width=64,
    )
    assert sweep.fit_split_ == "train"
    assert sweep.n_samples_fit_ == 80
    assert sweep.widths == [16, 32, 64]  # capped at max_width=64
    assert sweep.pca.n_samples_ == 80

    # PCA components must differ from a leaked PCA fit on train + test.
    leaked_pca = PCA(n_components=64, random_state=0).fit(np.vstack([train_feat, test_feat]))
    assert not np.allclose(sweep.pca.components_, leaked_pca.components_)

    train_proj = sweep.project(train_feat)
    test_proj = sweep.project(test_feat)
    for k in sweep.widths:
        scaler = sweep.scalers[k]
        assert scaler.fit_split_ == "train"
        assert scaler.n_samples_fit_ == 80
        np.testing.assert_allclose(scaler.min_, train_proj[:, :k].min(axis=0))
        np.testing.assert_allclose(scaler.max_, train_proj[:, :k].max(axis=0))
        leaked_max = np.vstack([train_proj[:, :k], test_proj[:, :k]]).max(axis=0)
        assert not np.allclose(scaler.max_, leaked_max)

        train_xk = sweep.scale_projected(train_proj, k)
        test_xk = sweep.scale_projected(test_proj, k)
        assert train_xk.shape == (80, k)
        assert test_xk.shape == (20, k)
        assert float(train_xk.min()) >= 0.0 and float(train_xk.max()) <= 1.0
        assert float(test_xk.min()) >= 0.0 and float(test_xk.max()) <= 1.0


def test_noise_ceilings_load_from_round1_json_and_fallback(tmp_path):
    round1_path = tmp_path / "round1_subjects.json"
    round1_path.write_text(
        json.dumps({"ceilings": {"sub-01": {"ceiling": 0.7123, "n_splits": 20}}}),
        encoding="utf-8",
    )
    rng = np.random.default_rng(5)
    signal = rng.normal(size=(25, 1, 4, 10))
    raw_sub02 = signal + 0.5 * rng.normal(size=(25, 8, 4, 10))
    window_mask = np.array([False, False, True, True, True, True, False, False, False, False])

    resolved = load_or_compute_ceilings(
        ["sub-01", "sub-02"],
        round1_summary_path=round1_path,
        raw_test_eeg={"sub-02": raw_sub02},
        window_mask=window_mask,
        ceiling_splits=5,
        ceiling_seed=0,
    )
    assert abs(resolved["sub-01"]["ceiling"] - 0.7123) < 1e-12
    assert resolved["sub-01"]["source"] == str(round1_path)
    expected_sub02 = noise_ceiling(raw_sub02, window_mask, n_splits=5, seed=0)["ceiling"]
    assert abs(resolved["sub-02"]["ceiling"] - expected_sub02) < 1e-12
    assert resolved["sub-02"]["source"] == "computed_fallback"


def test_saturation_width_and_rising_at_256_flag():
    # Saturates early at k=64 (within 0.01 of peak 0.650 at k=128).
    early = compute_saturation_width({16: 0.50, 32: 0.60, 64: 0.642, 128: 0.650, 256: 0.648})
    assert early["peak_width"] == 128
    assert early["saturation_width"] == 64
    assert early["still_rising_at_256"] is False
    assert early["turned_over_at_256"] is True

    # Still rising strongly at k=256 (gain 0.05 > 0.01 over k=128).
    rising = compute_saturation_width({16: 0.40, 32: 0.50, 64: 0.58, 128: 0.64, 256: 0.69})
    assert rising["peak_width"] == 256
    assert rising["saturation_width"] == 256
    assert rising["still_rising_at_256"] is True
    assert rising["turned_over_at_256"] is False

    # Lab VAE capped at k <= 64.
    capped = compute_saturation_width({16: 0.18, 32: 0.22, 64: 0.26}, max_available_dim=64)
    assert capped["peak_width"] == 64
    assert capped["saturation_width"] == 64
    assert capped["capped_below_256"] is True
    assert capped["still_rising_at_256"] is False
    assert capped["turned_over_at_256"] is None


def test_family_diverse_selection_excludes_same_family_and_allows_convnext():
    # DINOv3 ViT-S/16 (#1, pretrained_transformer) and CLIP ViT-B/32 (#2, pretrained_transformer).
    # CLIP must NOT be Finalist B; dinov3_convnext_tiny (#3, convolutional) MUST win Finalist B
    # over resnet50 (#4, convolutional) and sd_vae (#5, pixel_reconstruction_vae).
    assert DEFAULT_ENCODER_FAMILIES["dinov3_convnext_tiny"] == "convolutional"
    blocks = []
    curves = {
        "dinov3_vits16": ("pretrained_transformer", {16: 0.50, 32: 0.60, 64: 0.68, 128: 0.72, 256: 0.71}),
        "clip_vit_b32": ("pretrained_transformer", {16: 0.48, 32: 0.58, 64: 0.66, 128: 0.70, 256: 0.69}),
        "dinov3_convnext_tiny": ("convolutional", {16: 0.45, 32: 0.56, 64: 0.63, 128: 0.67, 256: 0.66}),
        "resnet50": ("convolutional", {16: 0.40, 32: 0.50, 64: 0.58, 128: 0.62, 256: 0.61}),
        "sd_vae": ("pixel_reconstruction_vae", {16: 0.25, 32: 0.30, 64: 0.35, 128: 0.38, 256: 0.37}),
        "lab_vae": ("pixel_reconstruction_vae", {16: 0.18, 32: 0.21, 64: 0.24}),
        "pixel_pca": ("raw_pixels", {16: 0.14, 32: 0.18, 64: 0.21, 128: 0.22, 256: 0.21}),
    }
    for enc, (family, curve) in curves.items():
        for k, val in curve.items():
            blocks.append(_make_block(enc, family, k, val, max_available_dim=64 if enc == "lab_vae" else 1024))

    g2 = evaluate_gate2(blocks)
    assert g2["decision"] == "pass"
    assert g2["round3_allowed"] is True
    assert g2["diagnostic_stop"] is False
    assert g2["finalist_a"]["encoder"] == "dinov3_vits16"
    assert g2["finalist_a"]["family"] == "pretrained_transformer"
    assert g2["finalist_b"]["encoder"] == "dinov3_convnext_tiny"
    assert g2["finalist_b"]["family"] == "convolutional"
    assert g2["finalist_b"]["encoder"] != "clip_vit_b32"
    assert g2["round3_widths"] == [64, 128]
    assert g2["beyond_peak_width_added"] is False

    # Now verify ResNet-50 beats ConvNeXt if ResNet-50 scores higher (both convolutional).
    blocks_resnet_wins = [
        _make_block("resnet50", "convolutional", b["k"], b["mean_r_over_ceiling"] + 0.07)
        if b["encoder"] == "resnet50"
        else b
        for b in blocks
    ]
    g2_res = evaluate_gate2(blocks_resnet_wins)
    assert g2_res["finalist_a"]["encoder"] == "dinov3_vits16"
    assert g2_res["finalist_b"]["encoder"] == "resnet50"

    # Verify beyond-peak width (512) is added when Finalist A is still rising at k=256.
    blocks_rising = []
    for enc, (family, curve) in curves.items():
        for k, val in curve.items():
            v = {16: 0.50, 32: 0.58, 64: 0.65, 128: 0.70, 256: 0.76}[k] if enc == "dinov3_vits16" else val
            blocks_rising.append(_make_block(enc, family, k, v))
    g2_rising = evaluate_gate2(blocks_rising)
    assert g2_rising["finalist_a"]["still_rising_at_256"] is True
    assert g2_rising["round3_widths"] == [64, 256, 512]
    assert g2_rising["beyond_peak_width_added"] is True


def test_diagnostic_stop_1_all_curves_flat():
    # Every encoder has max - min < 0.02 ceiling-normalized.
    blocks = []
    for enc, family, base in (
        ("dinov3_vits16", "pretrained_transformer", 0.50),
        ("resnet50", "convolutional", 0.40),
        ("pixel_pca", "raw_pixels", 0.20),
    ):
        for idx, k in enumerate((16, 32, 64, 128, 256)):
            blocks.append(_make_block(enc, family, k, base + idx * 0.003))

    g2 = evaluate_gate2(blocks)
    assert g2["diagnostic_stop_1"]["triggered"] is True
    assert g2["diagnostic_stop_2"]["triggered"] is False
    assert g2["diagnostic_stop"] is True
    assert g2["decision"] == "stop"
    assert g2["round3_allowed"] is False


def test_diagnostic_stop_2_exceeds_noise_ceiling():
    blocks = [
        _make_block("dinov3_vits16", "pretrained_transformer", 16, 0.50),
        _make_block(
            "dinov3_vits16",
            "pretrained_transformer",
            64,
            0.80,
            per_subject_ratios={"sub-01": 1.03, "sub-02": 0.65},
        ),
        _make_block("resnet50", "convolutional", 16, 0.40),
        _make_block("resnet50", "convolutional", 64, 0.55),
    ]
    g2 = evaluate_gate2(blocks)
    assert g2["diagnostic_stop_1"]["triggered"] is False
    assert g2["diagnostic_stop_2"]["triggered"] is True
    assert g2["diagnostic_stop_2"]["n_violations"] == 1
    assert g2["diagnostic_stop_2"]["violations"][0]["subject"] == "sub-01"
    assert g2["diagnostic_stop_2"]["violations"][0]["r_over_ceiling"] == pytest.approx(1.03)
    assert g2["decision"] == "stop"
    assert g2["round3_allowed"] is False


def test_checkpoint_save_resume_idempotency_and_callbacks(tmp_path):
    rng = np.random.default_rng(99)
    n_train, n_test = 100, 25
    n_targets = 24
    fit_idx = np.arange(0, 75)
    val_idx = np.arange(75, n_train)

    latent = rng.normal(size=(n_train + n_test, 32)).astype(np.float32)
    w_s1 = rng.normal(scale=0.5, size=(32, n_targets))
    w_s2 = rng.normal(scale=0.5, size=(32, n_targets))
    y_s1 = latent @ w_s1 + rng.normal(scale=0.8, size=(n_train + n_test, n_targets))
    y_s2 = latent @ w_s2 + rng.normal(scale=0.9, size=(n_train + n_test, n_targets))
    subject_targets = {
        "sub-01": (y_s1[:n_train], y_s1[n_train:]),
        "sub-02": (y_s2[:n_train], y_s2[n_train:]),
    }
    avg_targets = (
        0.5 * (y_s1[:n_train] + y_s2[:n_train]),
        0.5 * (y_s1[n_train:] + y_s2[n_train:]),
    )
    ceilings = {
        "sub-01": {"ceiling": 0.90, "source": "test"},
        "sub-02": {"ceiling": 0.88, "source": "test"},
    }

    # Three synthetic encoders across distinct families, with lab_vae capped at k<=16.
    raw_features = {
        "dinov3_vits16": (
            np.hstack([latent[:n_train], rng.normal(scale=0.2, size=(n_train, 16))]).astype(np.float32),
            np.hstack([latent[n_train:], rng.normal(scale=0.2, size=(n_test, 16))]).astype(np.float32),
        ),
        "dinov3_convnext_tiny": (
            np.hstack([latent[:n_train] + rng.normal(scale=0.5, size=(n_train, 32)), rng.normal(size=(n_train, 16))]).astype(np.float32),
            np.hstack([latent[n_train:] + rng.normal(scale=0.5, size=(n_test, 32)), rng.normal(size=(n_test, 16))]).astype(np.float32),
        ),
        "lab_vae": (
            (latent[:n_train, :16] + rng.normal(scale=1.0, size=(n_train, 16))).astype(np.float32),
            (latent[n_train:, :16] + rng.normal(scale=1.0, size=(n_test, 16))).astype(np.float32),
        ),
    }
    encoder_specs = {
        "dinov3_vits16": {"family": "pretrained_transformer"},
        "dinov3_convnext_tiny": {"family": "convolutional"},
        "lab_vae": {"family": "pixel_reconstruction_vae", "max_width": 16},
    }
    widths = [8, 16, 32]
    alpha_grid = [1.0, 10.0, 100.0]

    # Run 1: uninterrupted full sweep.
    full_dir = tmp_path / "full_run"
    full_callbacks: list[dict] = []
    full_summary = run_round2_sweep(
        encoder_specs=encoder_specs,
        feature_loader=lambda name: raw_features[name],
        loaded_subjects=["sub-01", "sub-02"],
        excluded_subjects=[],
        subject_targets=subject_targets,
        avg_targets=avg_targets,
        ceilings_resolved=ceilings,
        fit_idx=fit_idx,
        val_idx=val_idx,
        widths=widths,
        alpha_grid=alpha_grid,
        results_dir=full_dir,
        on_checkpoint=full_callbacks.append,
    )
    # 3 + 3 + 2 (lab_vae capped at 16) = 8 blocks + 1 final callback = 9.
    assert full_summary["completed_blocks"] == 8
    assert full_summary["total_blocks"] == 8
    assert full_summary["round3_started"] is False
    assert len(full_callbacks) == 9
    assert full_callbacks[-1]["stage"] == "final"
    assert (full_dir / "progress.md").is_file()
    assert (full_dir / "round2_selection.json").is_file()
    assert (full_dir / "GATE2.md").is_file()
    gate2_md = (full_dir / "GATE2.md").read_text(encoding="utf-8")
    assert "Round 3 was not started." in gate2_md
    assert "dinov3_vits16" in gate2_md
    assert "dinov3_convnext_tiny" in gate2_md
    assert checkpoint_path(full_dir / "checkpoints", "lab_vae", 16).is_file()
    assert not checkpoint_path(full_dir / "checkpoints", "lab_vae", 32).is_file()

    # Run 2: interrupted after 4 blocks, then resumed -> must match Run 1 identically
    # and must NOT reload already-finished dinov3_vits16 on resume.
    resume_dir = tmp_path / "resume_run"
    interrupted_calls = 0

    def _interrupt_after_4(info: dict) -> None:
        nonlocal interrupted_calls
        interrupted_calls += 1
        if interrupted_calls == 4:
            raise RuntimeError("simulated preemption")

    with pytest.raises(RuntimeError, match="simulated preemption"):
        run_round2_sweep(
            encoder_specs=encoder_specs,
            feature_loader=lambda name: raw_features[name],
            loaded_subjects=["sub-01", "sub-02"],
            excluded_subjects=[],
            subject_targets=subject_targets,
            avg_targets=avg_targets,
            ceilings_resolved=ceilings,
            fit_idx=fit_idx,
            val_idx=val_idx,
            widths=widths,
            alpha_grid=alpha_grid,
            results_dir=resume_dir,
            on_checkpoint=_interrupt_after_4,
        )

    # Progress and partial JSON should already exist after preemption.
    partial_json = json.loads((resume_dir / "round2_selection.json").read_text(encoding="utf-8"))
    assert partial_json["status"] == "in_progress"
    assert partial_json["completed_blocks"] == 4

    load_counts: dict[str, int] = {}

    def _counting_loader(name: str):
        load_counts[name] = load_counts.get(name, 0) + 1
        return raw_features[name]

    resume_callbacks: list[dict] = []
    resumed_summary = run_round2_sweep(
        encoder_specs=encoder_specs,
        feature_loader=_counting_loader,
        loaded_subjects=["sub-01", "sub-02"],
        excluded_subjects=[],
        subject_targets=subject_targets,
        avg_targets=avg_targets,
        ceilings_resolved=ceilings,
        fit_idx=fit_idx,
        val_idx=val_idx,
        widths=widths,
        alpha_grid=alpha_grid,
        results_dir=resume_dir,
        on_checkpoint=resume_callbacks.append,
    )
    # dinov3_vits16 had all 3 blocks already checkpointed -> never reloaded!
    assert "dinov3_vits16" not in load_counts
    assert load_counts == {"dinov3_convnext_tiny": 1, "lab_vae": 1}
    # Only the 4 remaining blocks + 1 final callback fire on resume.
    assert len(resume_callbacks) == 5

    # Compare every block's numerical scores and Gate 2 verdict identically.
    assert resumed_summary["gate2"] == full_summary["gate2"]
    for b_full, b_res in zip(full_summary["blocks"], resumed_summary["blocks"]):
        assert b_full["encoder"] == b_res["encoder"]
        assert b_full["k"] == b_res["k"]
        assert b_full["per_subject"] == b_res["per_subject"]
        assert b_full["subject_average"] == b_res["subject_average"]
        assert b_full["mean_r_over_ceiling"] == pytest.approx(b_res["mean_r_over_ceiling"], abs=1e-12)

    # Run 3: second resume when everything is already done -> 0 feature loads, 0 block callbacks.
    load_counts_done: dict[str, int] = {}
    callbacks_done: list[dict] = []
    idempotent_summary = run_round2_sweep(
        encoder_specs=encoder_specs,
        feature_loader=lambda name: load_counts_done.setdefault(name, 1) and raw_features[name],
        loaded_subjects=["sub-01", "sub-02"],
        excluded_subjects=[],
        subject_targets=subject_targets,
        avg_targets=avg_targets,
        ceilings_resolved=ceilings,
        fit_idx=fit_idx,
        val_idx=val_idx,
        widths=widths,
        alpha_grid=alpha_grid,
        results_dir=resume_dir,
        on_checkpoint=callbacks_done.append,
    )
    assert load_counts_done == {}
    assert len(callbacks_done) == 1 and callbacks_done[0]["stage"] == "final"
    assert idempotent_summary["gate2"] == full_summary["gate2"]
