"""Unit tests for the dish recurrence study."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.modal_app as modal_app
import scripts.run_modal as run_modal
from src.config import load_config
from src.data.things_eeg2 import ImageRecord
from src.network import build_network
from src.recurrence_study import (
    CONDITION_OFF,
    planned_strengths,
    run_recurrence_study_experiment,
    score_category_readout,
    select_category_panels,
    stratified_photo_split,
)
from src.round3a import PADS_K64, build_finalist_pulses


def _fast_config() -> dict:
    cfg = load_config(ROOT / "configs" / "recurrence_study.yaml")
    cfg["dish"]["batch_size"] = 32
    cfg["dish"]["warmup_steps"] = 4
    cfg["dish"]["frame_steps"] = 4
    cfg["dish"]["response_steps"] = 8
    cfg["dish"]["n_bins"] = 2
    cfg["ridge"]["alpha_grid"] = [1.0, 10.0, 100.0]
    cfg["recurrence_study"]["wiring_seeds"] = [0]
    cfg["recurrence_study"]["noise_seeds"] = [11]
    cfg["recurrence_study"]["reuse_default_k64_spikes"] = False
    cfg["recurrence_study"]["category"] = {
        "n_panels": 2,
        "n_concepts_per_panel": 2,
        "photos_per_concept": 4,
        "n_train_photos_per_concept": 3,
        "n_test_photos_per_concept": 1,
        "panel_seed": 0,
        "split_seed": 0,
    }
    return cfg


def _records(n_concepts: int, photos_per_concept: int) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    index = 0
    for concept_id in range(n_concepts):
        concept = f"{concept_id:05d}_obj{concept_id}"
        for _ in range(photos_per_concept):
            records.append(
                ImageRecord(
                    image_id=f"train-{index:05d}",
                    concept=concept,
                    category=f"obj{concept_id}",
                    filename=f"{index}.jpg",
                    path=Path(f"/tmp/{index}.jpg"),
                    split="train",
                    index=index,
                )
            )
            index += 1
    return records


def _synthetic_maps_and_eeg(n_train: int, n_test: int, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    latent_dim = 12
    z_tr = rng.normal(size=(n_train, latent_dim)).astype(np.float32)
    z_te = rng.normal(size=(n_test, latent_dim)).astype(np.float32)
    proj = rng.normal(scale=0.5, size=(latent_dim, 2 * 4 * 16)).astype(np.float32)
    train_maps = (z_tr @ proj + rng.normal(scale=0.2, size=(n_train, 2 * 4 * 16))).reshape(
        n_train, 2, 4, 16
    ).astype(np.float32)
    test_maps = (z_te @ proj + rng.normal(scale=0.2, size=(n_test, 2 * 4 * 16))).reshape(
        n_test, 2, 4, 16
    ).astype(np.float32)
    n_channels, n_win = 4, 5
    train_windows = {}
    test_windows = {}
    ceilings = {}
    for idx, subject in enumerate(("sub-01", "sub-02")):
        w_eeg = rng.normal(scale=0.4, size=(latent_dim, n_channels * n_win)).astype(np.float32)
        train_windows[subject] = (
            z_tr @ w_eeg + rng.normal(scale=0.4, size=(n_train, n_channels * n_win))
        ).reshape(n_train, n_channels, n_win)
        test_windows[subject] = (
            z_te @ w_eeg + rng.normal(scale=0.4, size=(n_test, n_channels * n_win))
        ).reshape(n_test, n_channels, n_win)
        ceilings[subject] = {"ceiling": 0.7 + 0.02 * idx, "source": "synthetic"}
    return {
        "train_maps": train_maps,
        "test_maps": test_maps,
        "train_windows": train_windows,
        "test_windows": test_windows,
        "ceilings": ceilings,
        "fit_idx": np.arange(0, int(n_train * 0.8), dtype=np.int64),
        "val_idx": np.arange(int(n_train * 0.8), n_train, dtype=np.int64),
    }


def test_recurrent_scale_changes_weights_and_off_zeros_them():
    cfg = load_config(ROOT / "configs" / "recurrence_study.yaml")
    default = build_network(cfg)
    half_cfg = json.loads(json.dumps(cfg))
    half_cfg["dish"]["recurrent_scale"] = 0.5
    half = build_network(half_cfg)
    off_cfg = json.loads(json.dumps(cfg))
    off_cfg["dish"]["recurrent"] = False
    off_cfg["dish"]["recurrent_scale"] = 0.5
    off = build_network(off_cfg)

    np.testing.assert_allclose(half.W, default.W * 0.5, atol=1e-6)
    assert np.all(off.W == 0)
    assert float(np.max(np.abs(default.W))) > 0


def test_default_scale_matches_unspecified_scale():
    cfg = load_config(ROOT / "configs" / "milestone2.yaml")
    a = build_network(cfg)
    cfg_b = json.loads(json.dumps(cfg))
    cfg_b["dish"]["recurrent_scale"] = 1.0
    b = build_network(cfg_b)
    np.testing.assert_array_equal(a.W, b.W)


def test_config_holds_site_pulse_baseline_and_strength_sweep():
    cfg = load_config(ROOT / "configs" / "recurrence_study.yaml")
    modal_cfg = yaml.safe_load((ROOT / "configs" / "modal.yaml").read_text(encoding="utf-8"))
    study = cfg["recurrence_study"]
    assert cfg["dataset"]["name"] == "things-eeg2"
    assert study["encoder"] == "dinov3_vits16"
    assert study["pulse_mode"] == "site_pulse_transform"
    assert float(study["pulse_amplitude"]) == 36.0
    assert tuple(study["stim_pad_indices"]) == PADS_K64
    keys = [row["key"] for row in study["strengths"]]
    assert "scale_1.00" in keys
    assert "scale_0.50" in keys
    assert CONDITION_OFF in keys
    planned_strengths(study)
    assert int(modal_cfg["recurrence_study_timeout_s"]) == 7200
    for path in (
        ROOT / "src" / "recurrence_study.py",
        ROOT / "scripts" / "run_recurrence_study.py",
    ):
        lowered = path.read_text(encoding="utf-8").lower()
        assert "mnist" not in lowered
        assert "load_digits" not in lowered


def test_site_pulse_fit_is_train_only():
    cfg = _fast_config()
    ds = _synthetic_maps_and_eeg(40, 8)
    tr_a, te_a, meta = build_finalist_pulses(
        "dinov3_vits16",
        ds["train_maps"],
        ds["test_maps"],
        k=64,
        config=cfg,
        pulse_mode="site_pulse_transform",
        n_frames=8,
        n_sites=8,
    )
    tr_b, _, _ = build_finalist_pulses(
        "dinov3_vits16",
        ds["train_maps"],
        ds["test_maps"] * 9.0 + 3.0,
        k=64,
        config=cfg,
        pulse_mode="site_pulse_transform",
        n_frames=8,
        n_sites=8,
    )
    assert meta["fit_split"] == "train"
    assert meta["n_samples_fit"] == 40
    np.testing.assert_allclose(tr_a, tr_b)
    assert te_a.shape == (8, 8, 8)


def test_category_panels_and_train_only_readout():
    records = _records(8, 4)
    panels = select_category_panels(
        records,
        n_panels=2,
        n_concepts_per_panel=2,
        photos_per_concept=4,
        seed=0,
    )
    assert len(panels) == 2
    train_local, test_local = stratified_photo_split(
        panels[0]["labels"],
        n_train_per_class=3,
        n_test_per_class=1,
        seed=0,
    )
    assert len(train_local) == 6
    assert len(test_local) == 2
    rng = np.random.default_rng(0)
    train_x = rng.normal(size=(6, 5))
    test_x = rng.normal(size=(2, 5))
    train_y = panels[0]["labels"][train_local]
    test_y = panels[0]["labels"][test_local]
    scored = score_category_readout(
        train_x, train_y, test_x, test_y, [1.0, 10.0, 100.0], seed=0
    )
    leaked = score_category_readout(
        np.vstack([train_x, test_x]),
        np.concatenate([train_y, test_y]),
        test_x,
        test_y,
        [1.0, 10.0, 100.0],
        seed=0,
    )
    assert scored["fit_split"] == "train"
    assert scored["n_samples_fit"] == 6
    assert leaked["n_samples_fit"] == 8
    assert 0.0 <= scored["top1_accuracy"] <= 1.0


def test_end_to_end_recurrence_study_resumes_from_checkpoints(tmp_path):
    cfg = _fast_config()
    n_train, n_test = 16, 8
    ds = _synthetic_maps_and_eeg(n_train, n_test)
    records = _records(4, 4)
    results_dir = tmp_path / "recurrence"
    commits: list[str] = []

    def on_checkpoint(key: str, _path: Path) -> None:
        commits.append(key)

    summary1 = run_recurrence_study_experiment(
        config=cfg,
        train_maps=ds["train_maps"],
        test_maps=ds["test_maps"],
        train_images=records,
        loaded_subjects=["sub-01", "sub-02"],
        excluded_subjects=[],
        train_windows=ds["train_windows"],
        test_windows=ds["test_windows"],
        ceilings_resolved=ds["ceilings"],
        fit_idx=ds["fit_idx"],
        val_idx=ds["val_idx"],
        results_dir=results_dir,
        device="cpu",
        on_checkpoint=on_checkpoint,
    )
    assert summary1["status"] == "completed"
    assert summary1["pulse_transform"]["fit_split"] == "train"
    assert set(summary1["strengths"]) == {
        "scale_1.00",
        "scale_0.50",
        "scale_0.25",
        "connections_off",
    }
    assert (results_dir / "recurrence_study.json").is_file()
    assert (results_dir / "RECURRENCE.md").is_file()
    first_commits = list(commits)
    assert first_commits

    summary2 = run_recurrence_study_experiment(
        config=cfg,
        train_maps=ds["train_maps"],
        test_maps=ds["test_maps"],
        train_images=records,
        loaded_subjects=["sub-01", "sub-02"],
        excluded_subjects=[],
        train_windows=ds["train_windows"],
        test_windows=ds["test_windows"],
        ceilings_resolved=ds["ceilings"],
        fit_idx=ds["fit_idx"],
        val_idx=ds["val_idx"],
        results_dir=results_dir,
        device="cpu",
        on_checkpoint=on_checkpoint,
    )
    assert summary2["strengths"]["scale_1.00"]["mean_eeg_r"] == pytest.approx(
        summary1["strengths"]["scale_1.00"]["mean_eeg_r"]
    )
    saved = json.loads((results_dir / "recurrence_study.json").read_text(encoding="utf-8"))
    assert saved["fit_split"] == "train"
    report = (results_dir / "RECURRENCE.md").read_text(encoding="utf-8")
    assert "site_pulse_transform" in report
    assert "connections_off" in report


def test_modal_recurrence_study_wiring(monkeypatch, tmp_path, capsys):
    recorded_cmds: list[list[str]] = []

    def fake_run(command, check=True, cwd=None, env=None):
        recorded_cmds.append(list(command))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_modal, "_ensure_auth", lambda: None)
    monkeypatch.setattr(run_modal, "_modal_bin", lambda: "modal")
    monkeypatch.setattr(run_modal.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["run_modal.py", "recurrence_study"])
    run_modal.main()
    assert recorded_cmds
    assert recorded_cmds[0][recorded_cmds[0].index("--action") + 1] == "recurrence_study"
    assert "--detach" in recorded_cmds[0]

    spawned: list[str] = []

    def fake_spawn(fn, fn_name, notes=None):
        spawned.append(fn_name)
        print(
            json.dumps(
                {
                    "function": fn_name,
                    "call_id": "fc-run_recurrence_study-999",
                    "status": "spawned",
                }
            )
        )
        return {"function": fn_name}

    monkeypatch.setattr(modal_app, "_spawn_detached", fake_spawn)
    modal_app.main.info.raw_f(action="recurrence_study")
    out = capsys.readouterr().out
    payload = json.loads(out[out.index("{") : out.rindex("}") + 1])
    assert spawned == ["run_recurrence_study"]
    assert payload["function"] == "run_recurrence_study"

    vol = tmp_path / "vol"
    (vol / "data" / "extracted" / "training_images").mkdir(parents=True)
    (vol / "data" / "extracted" / "test_images").mkdir(parents=True)
    (vol / "data" / "raw").mkdir(parents=True)
    (vol / "data" / "raw" / "image_metadata.npy").write_bytes(b"ok")
    (vol / "data" / "weights").mkdir(parents=True)
    (vol / "data" / "weights" / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth").write_bytes(b"w")
    (vol / "data" / "extracted" / "sub-01").mkdir(parents=True)
    (vol / "data" / "extracted" / "sub-01" / "preprocessed_eeg_training.npy").write_bytes(b"tr")
    (vol / "data" / "extracted" / "sub-01" / "preprocessed_eeg_test.npy").write_bytes(b"te")
    for idx in range(1, 11):
        sdir = vol / "data" / "extracted" / f"sub-{idx:02d}"
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "preprocessed_eeg_training.npy").write_bytes(b"tr")
        (sdir / "preprocessed_eeg_test.npy").write_bytes(b"te")
    monkeypatch.setattr(modal_app, "VOLUME_MOUNT", str(vol))
    status = modal_app._require_recurrence_study_data()
    assert status["vits_maps_cached"] is False

    remote = tmp_path / "remote"
    (remote / "configs").mkdir(parents=True)
    (remote / "configs" / "recurrence_study.yaml").write_text(
        (ROOT / "configs" / "recurrence_study.yaml").read_text(encoding="utf-8"),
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

    import scripts.run_recurrence_study as rec_script

    def fake_run_recurrence_study(*, config_path, device="auto", on_checkpoint=None):
        loaded = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        assert loaded["encoder"]["device"] == "cuda"
        assert loaded["paths"]["project_root"] == str(remote)
        assert device == "cuda"
        assert on_checkpoint is not None
        on_checkpoint({"key": "no_dish_site_pulse", "completed": 1, "total": 2})
        out_dir = Path(remote) / "results" / "recurrence"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "RECURRENCE.md").write_text("# recurrence\n", encoding="utf-8")
        (out_dir / "recurrence_study.json").write_text("{}\n", encoding="utf-8")
        return {
            "status": "completed",
            "no_dish_mean_eeg_r": 0.46,
            "strengths": {
                "scale_1.00": {"mean_eeg_r": 0.29},
                "connections_off": {"mean_eeg_r": 0.39},
            },
            "completed_units": 2,
            "total_units": 2,
            "seconds": 12.0,
            "gpu_cost_usd": 0.003,
        }

    monkeypatch.setattr(rec_script, "run_recurrence_study", fake_run_recurrence_study)
    res = modal_app.run_recurrence_study.local()
    assert events[0] == "reload"
    assert "commit" in events
    assert res["status"] == "completed"
    assert res["report_written"] is True
    source = (ROOT / "scripts" / "modal_app.py").read_text(encoding="utf-8")
    assert 'on_checkpoint=_make_checkpoint_committer("recurrence_study")' in source
