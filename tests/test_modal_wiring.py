"""Unit tests for Modal A10 wiring: Phase 0 parity, Round 2, and Round 3b memory curve."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.modal_app as modal_app
import scripts.run_modal as run_modal
from src.config import load_config
from src.fast_ridge import EEGTargetSet
from src.metrics import accuracy_over_time, window_mean
from src.targets import fit_standardizer_on_training


def _sklearn_eeg_score(
    train_x: np.ndarray,
    test_x: np.ndarray,
    train_avg: np.ndarray,
    test_avg: np.ndarray,
    window_mask: np.ndarray,
    alpha: float,
) -> float:
    flat = train_avg.reshape(train_avg.shape[0], -1)
    standardizer = fit_standardizer_on_training(flat)
    model = Ridge(alpha=float(alpha), fit_intercept=True, random_state=0)
    model.fit(train_x, standardizer.transform(flat))
    pred = model.predict(test_x) * standardizer.scale_ + standardizer.mean_
    pred = pred.reshape(test_x.shape[0], train_avg.shape[1], train_avg.shape[2])
    return float(window_mean(accuracy_over_time(pred, test_avg), window_mask))


def _sklearn_choose_alpha(
    train_x: np.ndarray,
    val_x: np.ndarray,
    train_avg: np.ndarray,
    val_avg: np.ndarray,
    window_mask: np.ndarray,
    alpha_grid: list[float],
    default_alpha: float = 100.0,
) -> float:
    best_alpha = float(default_alpha)
    best = -1e9
    for alpha in alpha_grid:
        score = _sklearn_eeg_score(train_x, val_x, train_avg, val_avg, window_mask, alpha)
        if score > best:
            best = score
            best_alpha = float(alpha)
    return best_alpha


def _build_synthetic_round1_parity_fixture(tmp_path: Path):
    rng = np.random.default_rng(2026)
    n_train, n_test = 90, 20
    n_channels, n_times = 4, 14
    window_mask = np.zeros(n_times, dtype=bool)
    window_mask[3:9] = True
    fit_idx = np.arange(0, 70, dtype=np.int64)
    val_idx = np.arange(70, n_train, dtype=np.int64)
    alpha_grid = [1.0, 10.0, 100.0, 1000.0]

    latent_tr = rng.normal(size=(n_train, 10))
    latent_te = rng.normal(size=(n_test, 10))
    w_eeg = rng.normal(scale=0.25, size=(10, n_channels * n_times))
    train_avg = (latent_tr @ w_eeg + rng.normal(scale=0.6, size=(n_train, n_channels * n_times))).reshape(
        n_train, n_channels, n_times
    )
    test_avg = (latent_te @ w_eeg + rng.normal(scale=0.6, size=(n_test, n_channels * n_times))).reshape(
        n_test, n_channels, n_times
    )
    target = EEGTargetSet(
        name="sub-01",
        train_window=np.ascontiguousarray(train_avg[:, :, window_mask]),
        test_window=np.ascontiguousarray(test_avg[:, :, window_mask]),
    )

    round1_dir = tmp_path / "results" / "round1"
    spike_dir = round1_dir / "spikes"
    spike_dir.mkdir(parents=True, exist_ok=True)

    # Synthetic DINO pulses for no-dish parity check.
    w_pulse = rng.normal(scale=0.5, size=(10, 16))
    dino_tr_p = (latent_tr @ w_pulse + rng.normal(scale=0.3, size=(n_train, 16))).reshape(n_train, 4, 4).astype(np.float32)
    dino_te_p = (latent_te @ w_pulse + rng.normal(scale=0.3, size=(n_test, 16))).reshape(n_test, 4, 4).astype(np.float32)
    dino_tr_x = dino_tr_p.reshape(n_train, -1)
    dino_te_x = dino_te_p.reshape(n_test, -1)
    nd_alpha = _sklearn_choose_alpha(
        dino_tr_x[fit_idx], dino_tr_x[val_idx], train_avg[fit_idx], train_avg[val_idx], window_mask, alpha_grid
    )
    nd_r = _sklearn_eeg_score(dino_tr_x, dino_te_x, train_avg, test_avg, window_mask, nd_alpha)

    on_rows = []
    off_rows = []
    for condition, target_rows in (("connections_on", on_rows), ("connections_off", off_rows)):
        for wiring in (0, 1):
            for noise_seed in (11, 22):
                w_sp = rng.normal(scale=0.3, size=(10, 24))
                tr_sp = (latent_tr @ w_sp + rng.normal(scale=0.5, size=(n_train, 24))).reshape(
                    n_train, 3, 8
                ).astype(np.float16)
                te_sp = (latent_te @ w_sp + rng.normal(scale=0.5, size=(n_test, 24))).reshape(
                    n_test, 3, 8
                ).astype(np.float16)
                stem = f"full_{condition}_dino_w{wiring}_n{noise_seed}"
                np.save(spike_dir / f"{stem}_train.npy", tr_sp)
                np.save(spike_dir / f"{stem}_test.npy", te_sp)

                tr_x = tr_sp.reshape(n_train, -1).astype(np.float32)
                te_x = te_sp.reshape(n_test, -1).astype(np.float32)
                alpha = _sklearn_choose_alpha(
                    tr_x[fit_idx], tr_x[val_idx], train_avg[fit_idx], train_avg[val_idx], window_mask, alpha_grid
                )
                score = _sklearn_eeg_score(tr_x, te_x, train_avg, test_avg, window_mask, alpha)
                target_rows.append(
                    {
                        "wiring_seed": wiring,
                        "noise_seed": noise_seed,
                        "eeg_r": float(score),
                        "alpha": float(alpha),
                    }
                )

    on_mean = float(np.mean([r["eeg_r"] for r in on_rows]))
    off_mean = float(np.mean([r["eeg_r"] for r in off_rows]))

    repro_path = round1_dir / "sub01_reproduction.json"
    repro_payload = {
        "no_dish_eeg_r": float(nd_r),
        "dish_eeg_r": on_mean,
        "no_dish_ok": True,
        "dish_ok": True,
        "passed": True,
        "dish_rows": on_rows,
    }
    repro_path.write_text(json.dumps(repro_payload, indent=2) + "\n", encoding="utf-8")

    round1_subjects_path = round1_dir / "round1_subjects.json"
    round1_subjects_payload = {
        "experiment": "round1_subjects",
        "per_subject": {
            "sub-01": {
                "full": {
                    "dino": {
                        "no_dish_eeg_r": float(nd_r),
                        "no_dish_alpha": float(nd_alpha),
                        "dish_eeg_r": on_mean,
                        "dish_rows": on_rows,
                        "connections_off_eeg_r": off_mean,
                        "connections_off_rows": off_rows,
                    }
                }
            }
        },
    }
    round1_subjects_path.write_text(
        json.dumps(round1_subjects_payload, indent=2) + "\n", encoding="utf-8"
    )

    gate1_path = round1_dir / "GATE1.md"
    gate1_path.write_text("# Round 1 gate\n\nOriginal immutable content.\n", encoding="utf-8")

    return {
        "round1_dir": round1_dir,
        "spike_dir": spike_dir,
        "target": target,
        "fit_idx": fit_idx,
        "val_idx": val_idx,
        "alpha_grid": alpha_grid,
        "repro_path": repro_path,
        "round1_subjects_path": round1_subjects_path,
        "gate1_path": gate1_path,
        "pulses": {"dino": (dino_tr_p, dino_te_p)},
    }


def test_modal_image_and_requirements_include_round2_deps_and_persistent_cache(tmp_path, monkeypatch):
    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "diffusers>=0.25,<1" in reqs
    assert "safetensors>=0.4" in reqs

    source = (ROOT / "scripts" / "modal_app.py").read_text(encoding="utf-8")
    assert '"HF_HOME": f"{VOLUME_MOUNT}/data/hf_cache"' in source
    assert '"TORCH_HOME": f"{VOLUME_MOUNT}/data/hf_cache/torch"' in source

    monkeypatch.setattr(modal_app, "VOLUME_MOUNT", str(tmp_path))
    env_map = modal_app._configure_model_cache()
    assert env_map["HF_HOME"] == str(tmp_path / "data" / "hf_cache")
    assert env_map["TORCH_HOME"] == str(tmp_path / "data" / "hf_cache" / "torch")
    assert Path(env_map["HF_HOME"]).is_dir()
    assert Path(env_map["TORCH_HOME"]).is_dir()


def test_modal_cli_and_wrapper_expose_phase0_round2_round3_memory_detached(monkeypatch, capsys):
    # 1. Verify scripts/run_modal.py accepts all three new actions and adds --detach.
    recorded_cmds: list[list[str]] = []
    monkeypatch.setattr(run_modal, "_ensure_auth", lambda: None)
    monkeypatch.setattr(run_modal, "_modal_bin", lambda: "/fake/modal")
    monkeypatch.setattr(
        run_modal.subprocess,
        "run",
        lambda cmd, check, cwd, env: recorded_cmds.append(list(cmd)),
    )

    for action in ("phase0_parity", "round2", "round3_memory", "round1"):
        monkeypatch.setattr(sys, "argv", ["run_modal.py", action])
        run_modal.main()

    assert len(recorded_cmds) == 4
    for cmd, action in zip(
        recorded_cmds, ("phase0_parity", "round2", "round3_memory", "round1")
    ):
        assert cmd[:3] == ["/fake/modal", "run", "--detach"]
        assert "--action" in cmd
        assert cmd[cmd.index("--action") + 1] == action

    # 2. Verify scripts/modal_app.py main() spawns detached functions and prints call_id + app_id.
    spawned: list[str] = []

    def _make_fake_fn(name: str):
        def _spawn():
            spawned.append(name)
            return SimpleNamespace(object_id=f"fc-{name}-123")

        return SimpleNamespace(spawn=_spawn)

    monkeypatch.setattr(modal_app, "run_phase0_parity", _make_fake_fn("run_phase0_parity"))
    monkeypatch.setattr(modal_app, "run_round2", _make_fake_fn("run_round2"))
    monkeypatch.setattr(modal_app, "run_round3_memory", _make_fake_fn("run_round3_memory"))
    monkeypatch.setattr(modal_app, "app", SimpleNamespace(app_id="ap-test-999"))

    raw_main = modal_app.main.info.raw_f
    for action, expected_fn in (
        ("phase0_parity", "run_phase0_parity"),
        ("round2", "run_round2"),
        ("round3_memory", "run_round3_memory"),
    ):
        capsys.readouterr()
        raw_main(action=action)
        out = capsys.readouterr().out
        start = out.index("{")
        end = out.rindex("}") + 1
        payload = json.loads(out[start:end])
        assert payload["function"] == expected_fn
        assert payload["call_id"] == f"fc-{expected_fn}-123"
        assert payload["app_id"] == "ap-test-999"
        assert payload["status"] == "spawned"
        assert payload["app_name"] == modal_app.MODAL_CFG["app_name"]

    assert spawned == ["run_phase0_parity", "run_round2", "run_round3_memory"]


def test_configs_match_dish_data_paths_and_runtime_config_sets_cuda(tmp_path, monkeypatch):
    r2_cfg = load_config(ROOT / "configs" / "round2_selection.yaml")
    encoders = r2_cfg["round2"]["encoders"]
    assert (
        encoders["dinov3_vits16"]["encoder"]["checkpoint_path"]
        == "data/weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
    )
    assert (
        encoders["dinov3_vits16"]["encoder"]["cache_filename"]
        == "dinov3_vits16_mid7_pool2x4.npy"
    )
    assert (
        encoders["dinov3_convnext_tiny"]["encoder"]["checkpoint_path"]
        == "data/weights/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"
    )
    assert encoders["lab_vae"]["weights_path"] == "results/vae_repaired.pt"
    assert r2_cfg["round2"]["round1_summary_path"] == "results/round1/round1_subjects.json"

    r3_cfg = load_config(ROOT / "configs" / "round3_memory.yaml")
    assert r3_cfg["encoder"]["cache_filename"] == "dinov3_vits16_mid7_pool2x4.npy"
    assert r3_cfg["round3_memory"]["record_mode"] == "response"
    assert r3_cfg["dish"]["record_mode"] == "response"

    monkeypatch.setattr(modal_app, "REMOTE_ROOT", str(ROOT))
    for cfg_name in ("round1_subjects.yaml", "round2_selection.yaml", "round3_memory.yaml"):
        runtime_path = modal_app._runtime_config(cfg_name)
        loaded = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
        assert loaded["encoder"]["device"] == "cuda"
        assert loaded["paths"]["project_root"] == str(ROOT)
        assert loaded["encoder"]["batch_size"] == int(modal_app.MODAL_CFG["encoder_batch_size"])


def test_require_round2_data_validates_all_weights_vae_and_ten_subjects(tmp_path, monkeypatch):
    vol = tmp_path / "vol"
    (vol / "data" / "extracted" / "training_images").mkdir(parents=True)
    (vol / "data" / "extracted" / "test_images").mkdir(parents=True)
    (vol / "data" / "raw").mkdir(parents=True)
    (vol / "data" / "raw" / "image_metadata.npy").write_bytes(b"ok")
    (vol / "data" / "weights").mkdir(parents=True)
    vits = vol / "data" / "weights" / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
    convnext = vol / "data" / "weights" / "dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"
    vits.write_bytes(b"vits")
    convnext.write_bytes(b"convnext")
    (vol / "results").mkdir(parents=True)
    (vol / "results" / "vae_repaired.pt").write_bytes(b"vae")
    for idx in range(1, 11):
        sdir = vol / "data" / "extracted" / f"sub-{idx:02d}"
        sdir.mkdir(parents=True)
        (sdir / "preprocessed_eeg_training.npy").write_bytes(b"tr")
        (sdir / "preprocessed_eeg_test.npy").write_bytes(b"te")

    monkeypatch.setattr(modal_app, "VOLUME_MOUNT", str(vol))
    modal_app._require_round2_data()

    convnext.unlink()
    with pytest.raises(FileNotFoundError, match="dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"):
        modal_app._require_round2_data()

    convnext.write_bytes(b"convnext")
    (vol / "data" / "extracted" / "sub-10" / "preprocessed_eeg_test.npy").unlink()
    with pytest.raises(FileNotFoundError, match="sub-10"):
        modal_app._require_round2_data()


def test_modal_entrypoints_wire_reload_link_cuda_on_checkpoint_and_final_commit(
    tmp_path, monkeypatch
):
    import torch

    vol = tmp_path / "vol"
    remote = tmp_path / "remote"
    (remote / "configs").mkdir(parents=True)
    for cfg_name in ("round1_subjects.yaml", "round2_selection.yaml", "round3_memory.yaml"):
        (remote / "configs" / cfg_name).write_text(
            (ROOT / "configs" / cfg_name).read_text(encoding="utf-8"),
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

    # 1. Test run_round2.local()
    monkeypatch.setattr(modal_app, "_require_round2_data", lambda: None)

    def fake_run_round2_selection(cfg_path, *, on_checkpoint=None):
        cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
        assert cfg["encoder"]["device"] == "cuda"
        assert cfg["paths"]["project_root"] == str(remote)
        assert on_checkpoint is not None
        on_checkpoint({"stage": "block", "encoder": "dinov3_vits16", "k": 64, "completed": 1, "total": 2})
        on_checkpoint({"stage": "final", "completed": 2, "total": 2})
        gate_file = Path(remote) / "results" / "round2" / "GATE2.md"
        gate_file.parent.mkdir(parents=True, exist_ok=True)
        gate_file.write_text("# Gate 2\n", encoding="utf-8")
        return {
            "status": "completed",
            "completed_blocks": 2,
            "total_blocks": 2,
            "gate2": {
                "decision": "pass",
                "round3_allowed": True,
                "finalist_a": {"encoder": "dinov3_vits16"},
                "finalist_b": {"encoder": "dinov3_convnext_tiny"},
                "round3_widths": [64, 128],
            },
        }

    import scripts.run_round2_selection as r2_script

    monkeypatch.setattr(r2_script, "run_round2_selection", fake_run_round2_selection)
    events.clear()
    r2_res = modal_app.run_round2.local()
    assert events == ["reload", "commit", "commit", "commit"]
    assert r2_res["round3_started"] is False
    assert r2_res["gate2_written"] is True
    assert r2_res["decision"] == "pass"

    # 2. Test run_round3_memory.local()
    monkeypatch.setattr(
        modal_app,
        "_require_round3_memory_data",
        lambda: {"train_maps_cached": True, "test_maps_cached": True},
    )

    def fake_run_round3_memory(*, config_path, device="auto", on_checkpoint=None):
        cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        assert cfg["encoder"]["device"] == "cuda"
        assert cfg["paths"]["project_root"] == str(remote)
        assert device == "cuda"
        assert on_checkpoint is not None
        on_checkpoint({"stimulus_type": "photo", "condition": "connections_on", "delay_ms": 100, "wiring_seed": 0, "completed": 1, "total": 100})
        on_checkpoint({"final": True, "completed": 100, "total": 100})
        gate_file = Path(remote) / "results" / "round3" / "GATE3B.md"
        gate_file.parent.mkdir(parents=True, exist_ok=True)
        gate_file.write_text("# Gate 3b\n", encoding="utf-8")
        return {
            "status": "completed",
            "completed_blocks": 100,
            "total_blocks": 100,
            "verdict": {
                "decision": "fail",
                "round3c_allowed": False,
                "round3c_started": False,
                "network_level_memory": False,
                "memory_attribution": "none",
                "passing_delays_ms": [],
            },
        }

    import scripts.run_round3_memory as r3_script

    monkeypatch.setattr(r3_script, "run_round3_memory", fake_run_round3_memory)
    events.clear()
    r3_res = modal_app.run_round3_memory.local()
    assert events == ["reload", "commit", "commit", "commit"]
    assert r3_res["round3c_started"] is False
    assert r3_res["gate3b_written"] is True
    assert r3_res["decision"] == "fail"

    # 3. Test run_phase0_parity.local()
    monkeypatch.setattr(modal_app, "_require_phase0_parity_data", lambda: None)

    import src.data.things_eeg2 as things_mod
    import src.data.splits as splits_mod
    import src.data.pairing as pairing_mod
    import scripts.run_noise_wiring as nw_mod
    import scripts.run_round1_subjects as r1_mod

    fake_eeg = SimpleNamespace(times_s=np.linspace(0.0, 0.5, 10))
    monkeypatch.setattr(
        things_mod,
        "load_things_eeg2",
        lambda _cfg: SimpleNamespace(train_images=["a", "b"], train_eeg=fake_eeg, test_eeg=fake_eeg),
    )
    monkeypatch.setattr(nw_mod, "_val_concepts", lambda _imgs, _n: set())
    monkeypatch.setattr(splits_mod, "held_out_concepts_from_training", lambda _imgs, _vc: ([0], [1]))
    monkeypatch.setattr(r1_mod, "_window", lambda _cfg, _t: np.ones(10, dtype=bool))
    monkeypatch.setattr(pairing_mod, "averaged_eeg", lambda _e: np.zeros((2, 2, 10), dtype=np.float32))

    def fake_verify(**kwargs):
        assert kwargs["device"] == "cuda"
        assert kwargs["tolerance"] == 1e-5
        assert kwargs["on_checkpoint"] is not None
        kwargs["on_checkpoint"]({"stage": "final", "completed": 15, "passed": True})
        return {
            "max_abs_diff": 1.2e-7,
            "passed": True,
            "tolerance": 1e-5,
            "elapsed_seconds": 3.5,
            "n_spike_runs_scored": 15,
            "n_comparisons": 17,
            "round1_subjects_checked": True,
        }

    monkeypatch.setattr(modal_app, "verify_phase0_parity", fake_verify)
    events.clear()
    p0_res = modal_app.run_phase0_parity.local()
    assert events == ["reload", "commit", "commit"]
    assert p0_res["passed"] is True
    assert p0_res["max_abs_diff"] <= 1e-5
    assert p0_res["output_path"] == "results/round1/phase0_parity.json"


def test_phase0_parity_passes_on_matching_scores_without_modifying_gate1_or_round1_json(tmp_path):
    fx = _build_synthetic_round1_parity_fixture(tmp_path)
    gate1_before = fx["gate1_path"].read_bytes()
    round1_before = fx["round1_subjects_path"].read_bytes()
    repro_before = fx["repro_path"].read_bytes()

    commits: list[dict] = []
    output_path = fx["round1_dir"] / "phase0_parity.json"
    report = modal_app.verify_phase0_parity(
        spike_dir=fx["spike_dir"],
        target=fx["target"],
        fit_idx=fx["fit_idx"],
        val_idx=fx["val_idx"],
        alpha_grid=fx["alpha_grid"],
        default_alpha=100.0,
        sub01_reproduction_path=fx["repro_path"],
        round1_subjects_path=fx["round1_subjects_path"],
        output_path=output_path,
        pulses=fx["pulses"],
        tolerance=1e-5,
        device="cpu",
        on_checkpoint=commits.append,
    )

    assert report["passed"] is True
    assert report["max_abs_diff"] <= 1e-5
    assert report["elapsed_seconds"] >= 0.0
    assert report["round1_subjects_checked"] is True
    assert report["n_spike_runs_scored"] == 8  # 4 connections_on + 4 connections_off
    assert len(report["per_run_diffs"]) == 12  # 4 sub01_repro + 4 on + 4 off
    assert all(row["passed"] for row in report["per_run_diffs"])
    assert all(row["passed"] for row in report["summary_diffs"])
    assert output_path.is_file()
    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved["passed"] is True
    assert saved["max_abs_diff"] <= 1e-5
    assert commits[-1]["stage"] == "final"

    # GATE1.md, round1_subjects.json, and sub01_reproduction.json MUST NOT be touched.
    assert fx["gate1_path"].read_bytes() == gate1_before
    assert fx["round1_subjects_path"].read_bytes() == round1_before
    assert fx["repro_path"].read_bytes() == repro_before


def test_phase0_parity_raises_loudly_on_mismatch_and_persists_report_without_touching_gate1(tmp_path):
    fx = _build_synthetic_round1_parity_fixture(tmp_path)

    # Perturb one reference score beyond 1e-5.
    repro_data = json.loads(fx["repro_path"].read_text(encoding="utf-8"))
    repro_data["dish_rows"][0]["eeg_r"] += 5e-4
    fx["repro_path"].write_text(json.dumps(repro_data, indent=2) + "\n", encoding="utf-8")

    gate1_before = fx["gate1_path"].read_bytes()
    round1_before = fx["round1_subjects_path"].read_bytes()
    repro_before = fx["repro_path"].read_bytes()

    commits: list[dict] = []
    output_path = fx["round1_dir"] / "phase0_parity.json"
    with pytest.raises(RuntimeError, match="Phase 0 parity check failed"):
        modal_app.verify_phase0_parity(
            spike_dir=fx["spike_dir"],
            target=fx["target"],
            fit_idx=fx["fit_idx"],
            val_idx=fx["val_idx"],
            alpha_grid=fx["alpha_grid"],
            default_alpha=100.0,
            sub01_reproduction_path=fx["repro_path"],
            round1_subjects_path=fx["round1_subjects_path"],
            output_path=output_path,
            pulses=fx["pulses"],
            tolerance=1e-5,
            device="cpu",
            on_checkpoint=commits.append,
        )

    # Diagnostic report must still be written & committed before raising.
    assert output_path.is_file()
    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved["passed"] is False
    assert saved["max_abs_diff"] > 1e-5
    assert commits[-1]["stage"] == "final"
    assert commits[-1]["passed"] is False

    # Existing Round 1 artifacts remain untouched.
    assert fx["gate1_path"].read_bytes() == gate1_before
    assert fx["round1_subjects_path"].read_bytes() == round1_before
    assert fx["repro_path"].read_bytes() == repro_before
