"""Unit tests for the THINGS-EEG2 category-recognition dish benchmark."""

from __future__ import annotations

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
from src.category_benchmark import (
    CHANCE_TOP1,
    CONDITION_DINO_PCA,
    CONDITION_DINO_SITE,
    CONDITION_PIXEL_PCA,
    concept_display_name,
    fit_panel_pulses,
    render_category_benchmark_markdown,
    run_category_benchmark_experiment,
    score_readout,
    select_category_panels,
    stratified_photo_split,
)
from src.config import load_config
from src.data.things_eeg2 import ImageRecord
from src.round3a import PADS_K64, _wrap_on_checkpoint


def _toy_records(n_concepts: int = 20, photos_per_concept: int = 10) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    index = 0
    for concept_i in range(n_concepts):
        concept = f"{concept_i:05d}_object{concept_i}"
        for photo_i in range(photos_per_concept):
            records.append(
                ImageRecord(
                    image_id=f"train-{index:05d}",
                    concept=concept,
                    category=f"object{concept_i}",
                    filename=f"object{concept_i}_{photo_i:02d}.jpg",
                    path=Path(f"{concept}/{photo_i:02d}.jpg"),
                    split="train",
                    index=index,
                )
            )
            index += 1
    return records


def _fast_config() -> dict:
    cfg = load_config(ROOT / "configs" / "category_benchmark.yaml")
    cfg["dish"]["batch_size"] = 32
    cfg["dish"]["warmup_steps"] = 2
    cfg["dish"]["frame_steps"] = 2
    cfg["dish"]["response_steps"] = 4
    cfg["dish"]["n_bins"] = 2
    cfg["ridge"]["alpha_grid"] = [1.0, 10.0, 100.0]
    cfg["category_benchmark"]["n_panels"] = 1
    cfg["category_benchmark"]["wiring_seeds"] = [0]
    cfg["category_benchmark"]["noise_seeds"] = [11]
    cfg["dataset"]["n_train_images"] = 200
    cfg["dataset"]["n_train_concepts"] = 20
    return cfg


def _synthetic_features(records: list[ImageRecord], seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(records)
    labels = np.asarray([int(record.concept.split("_", 1)[0]) for record in records], dtype=np.int64)
    pixel = rng.normal(size=(n, 96)).astype(np.float32)
    maps = rng.normal(size=(n, 2, 4, 16)).astype(np.float32)
    for i, label in enumerate(labels):
        pixel[i, :8] += 1.8 * float(label)
        maps[i] += 0.9 * float(label)
    return {"pixel_pca": pixel, "dinov3_mid_patch_maps": maps}


def test_config_uses_things_eeg2_pads8_and_no_standins():
    cfg = load_config(ROOT / "configs" / "category_benchmark.yaml")
    bench = cfg["category_benchmark"]
    modal_cfg = yaml.safe_load((ROOT / "configs" / "modal.yaml").read_text(encoding="utf-8"))

    assert cfg["dataset"]["name"] == "things-eeg2"
    assert int(cfg["dataset"]["n_train_images"]) == 16540
    assert int(cfg["dataset"]["images_per_train_concept"]) == 10
    assert int(bench["n_panels"]) == 5
    assert int(bench["n_concepts_per_panel"]) == 10
    assert int(bench["n_train_photos_per_concept"]) == 7
    assert int(bench["n_test_photos_per_concept"]) == 3
    assert int(bench["k"]) == 64
    assert tuple(bench["stim_pad_indices"]) == PADS_K64
    assert float(bench["pulse_amplitude"]) == 36.0
    assert bench["wiring_seeds"] == [0, 1, 2]
    assert bench["noise_seeds"] == [11]
    assert bench["results_subdir"] == "category_benchmark"
    assert set(bench["conditions"]) == {
        CONDITION_PIXEL_PCA,
        CONDITION_DINO_PCA,
        CONDITION_DINO_SITE,
    }
    assert bench["conditions"][CONDITION_PIXEL_PCA]["pulse_mode"] == "pca_minmax"
    assert bench["conditions"][CONDITION_DINO_PCA]["pulse_mode"] == "pca_minmax"
    assert bench["conditions"][CONDITION_DINO_SITE]["pulse_mode"] == "site_pulse_transform"
    assert int(modal_cfg["category_benchmark_timeout_s"]) == 3600
    assert modal_cfg["gpu"] == "A10"

    for path in (
        ROOT / "src" / "category_benchmark.py",
        ROOT / "scripts" / "run_category_benchmark.py",
    ):
        lowered = path.read_text(encoding="utf-8").lower()
        assert "load_digits" not in lowered
        assert "sklearn.datasets" not in lowered
    yaml_text = (ROOT / "configs" / "category_benchmark.yaml").read_text(encoding="utf-8").lower()
    assert "load_digits" not in yaml_text
    assert "forbidden_standins" in yaml_text


def test_panel_selection_is_deterministic_and_uses_real_concept_names():
    records = _toy_records()
    panels_a = select_category_panels(records, n_panels=2, n_concepts_per_panel=10, seed=0)
    panels_b = select_category_panels(records, n_panels=2, n_concepts_per_panel=10, seed=0)
    panels_c = select_category_panels(records, n_panels=2, n_concepts_per_panel=10, seed=1)

    assert [p["concepts"] for p in panels_a] == [p["concepts"] for p in panels_b]
    assert [p["concepts"] for p in panels_a] != [p["concepts"] for p in panels_c]
    concepts_a = set(panels_a[0]["concepts"]) | set(panels_a[1]["concepts"])
    assert len(concepts_a) == 20
    assert panels_a[0]["photo_indices"].shape == (100,)
    assert concept_display_name("00012_dog") == "dog"
    assert all("_" not in name for name in panels_a[0]["categories"])

    train_idx, test_idx = stratified_photo_split(panels_a[0]["labels"], seed=0)
    train_idx_b, test_idx_b = stratified_photo_split(panels_a[0]["labels"], seed=0)
    np.testing.assert_array_equal(train_idx, train_idx_b)
    np.testing.assert_array_equal(test_idx, test_idx_b)
    assert train_idx.size == 70
    assert test_idx.size == 30
    assert set(train_idx.tolist()).isdisjoint(set(test_idx.tolist()))
    for class_id in range(10):
        assert int(np.sum(panels_a[0]["labels"][train_idx] == class_id)) == 7
        assert int(np.sum(panels_a[0]["labels"][test_idx] == class_id)) == 3


def test_pulse_transforms_and_ridge_are_fit_on_training_photos_only():
    cfg = load_config(ROOT / "configs" / "category_benchmark.yaml")
    rng = np.random.default_rng(11)
    train_maps = rng.normal(size=(70, 2, 4, 16)).astype(np.float32)
    test_maps = rng.normal(size=(30, 2, 4, 16)).astype(np.float32)
    corrupted = test_maps * 40.0 - 90.0
    spec = cfg["category_benchmark"]["conditions"][CONDITION_DINO_SITE]

    train_a, test_a, meta = fit_panel_pulses(
        CONDITION_DINO_SITE,
        spec,
        train_maps,
        test_maps,
        k=64,
        n_frames=8,
        n_sites=8,
        config=cfg,
    )
    train_b, _, _ = fit_panel_pulses(
        CONDITION_DINO_SITE,
        spec,
        train_maps,
        corrupted,
        k=64,
        n_frames=8,
        n_sites=8,
        config=cfg,
    )
    assert train_a.shape == (70, 8, 8)
    assert test_a.shape == (30, 8, 8)
    assert meta["fit_split"] == "train"
    assert meta["n_samples_fit"] == 70
    np.testing.assert_allclose(train_a, train_b, atol=0.0)

    pixel_spec = cfg["category_benchmark"]["conditions"][CONDITION_PIXEL_PCA]
    train_pix = rng.normal(size=(70, 48)).astype(np.float32)
    test_pix = rng.normal(size=(30, 48)).astype(np.float32)
    pix_train_a, _, pix_meta = fit_panel_pulses(
        CONDITION_PIXEL_PCA,
        pixel_spec,
        train_pix,
        test_pix,
        k=32,
        n_frames=8,
        n_sites=4,
        config=cfg,
    )
    pix_train_b, _, _ = fit_panel_pulses(
        CONDITION_PIXEL_PCA,
        pixel_spec,
        train_pix,
        test_pix * 25.0 + 11.0,
        k=32,
        n_frames=8,
        n_sites=4,
        config=cfg,
    )
    assert pix_meta["n_samples_fit"] == 70
    assert pix_meta["fit_split"] == "train"
    np.testing.assert_allclose(pix_train_a, pix_train_b, atol=0.0)

    train_x = rng.normal(size=(70, 12))
    test_x = rng.normal(size=(30, 12))
    train_y = np.repeat(np.arange(10), 7)
    test_y = np.repeat(np.arange(10), 3)
    scored = score_readout(
        train_x,
        train_y,
        test_x,
        test_y,
        [f"object{i}" for i in range(10)],
        [1.0, 10.0, 100.0],
        seed=0,
    )
    leaked = score_readout(
        np.vstack([train_x, test_x]),
        np.concatenate([train_y, test_y]),
        test_x,
        test_y,
        [f"object{i}" for i in range(10)],
        [1.0, 10.0, 100.0],
        seed=0,
    )
    assert scored["fit_split"] == "train"
    assert scored["n_samples_fit"] == 70
    assert leaked["n_samples_fit"] == 100
    assert scored["n_samples_fit"] != leaked["n_samples_fit"]


def test_metric_computation_and_report_rendering():
    rng = np.random.default_rng(3)
    n_classes = 10
    centers = rng.normal(size=(n_classes, 6))
    train_y = np.repeat(np.arange(n_classes), 7)
    test_y = np.repeat(np.arange(n_classes), 3)
    train_x = centers[train_y] + rng.normal(scale=0.05, size=(train_y.size, 6))
    test_x = centers[test_y] + rng.normal(scale=0.05, size=(test_y.size, 6))
    categories = [f"object{i}" for i in range(n_classes)]
    scored = score_readout(
        train_x,
        train_y,
        test_x,
        test_y,
        categories,
        [0.1, 1.0, 10.0],
        seed=0,
    )
    assert scored["top1_accuracy"] > 0.8
    assert scored["macro_f1"] > 0.8
    assert scored["nearest_centroid_accuracy"] > 0.8
    assert scored["silhouette"] is not None and scored["silhouette"] > 0.3
    assert scored["chance_top1"] == CHANCE_TOP1
    assert len(scored["per_category"]) == 10
    assert scored["per_category"][0]["category"] == "object0"

    summary = {
        "status": "completed",
        "dataset": "things-eeg2",
        "n_train_images": 16540,
        "n_train_concepts": 1654,
        "photos_per_concept": 10,
        "n_panels": 1,
        "n_concepts_per_panel": 10,
        "n_train_photos_per_concept": 7,
        "n_test_photos_per_concept": 3,
        "chance_top1": 0.10,
        "k": 64,
        "stim_pad_indices": list(PADS_K64),
        "pulse_amplitude": 36.0,
        "wiring_seeds": [0],
        "noise_seeds": [11],
        "condition_order": [CONDITION_PIXEL_PCA],
        "conditions": {
            CONDITION_PIXEL_PCA: {
                "encoder": "pixel_pca",
                "pulse_mode": "pca_minmax",
                "carry_through_retention_on": 0.8,
                "modes": {
                    mode: {
                        "top1_accuracy": {"mean": 0.4, "std": 0.02, "n": 1},
                        "macro_f1": {"mean": 0.38, "std": 0.01, "n": 1},
                        "nearest_centroid_accuracy": {"mean": 0.35, "std": 0.01, "n": 1},
                        "silhouette": {"mean": 0.12, "std": 0.01, "n": 1},
                        "delta_above_chance": {"mean": 0.3, "std": 0.02, "n": 1},
                    }
                    for mode in ("no_dish", "connections_on", "connections_off")
                },
            }
        },
        "primary_panel": {
            "panel_id": 0,
            "categories": ["dog", "car"],
            "per_category": {
                CONDITION_PIXEL_PCA: {
                    "no_dish": {
                        "dog": {"mean": 0.5, "std": 0.0, "n": 1},
                        "car": {"mean": 0.4, "std": 0.0, "n": 1},
                    },
                    "connections_on": {
                        "dog": {"mean": 0.3, "std": 0.0, "n": 1},
                        "car": {"mean": 0.2, "std": 0.0, "n": 1},
                    },
                }
            },
        },
        "panels": [{"panel_id": 0, "categories": ["dog", "car"]}],
        "seconds": 12.0,
        "gpu_cost_usd": 0.003,
    }
    markdown = render_category_benchmark_markdown(summary)
    assert "THINGS-EEG2 category-recognition benchmark" in markdown
    assert "Chance top-1" in markdown
    assert "`dog`" in markdown
    assert "`car`" in markdown
    assert CONDITION_PIXEL_PCA in markdown
    assert "training photos only" in markdown
    assert "MNIST" not in markdown
    assert "mnist" not in markdown.lower()


def test_synthetic_end_to_end_smoke_writes_report_and_resumes(tmp_path):
    cfg = _fast_config()
    records = _toy_records()
    features = _synthetic_features(records)
    results_dir = tmp_path / "category_benchmark"

    commits: list[str] = []
    summary = run_category_benchmark_experiment(
        config=cfg,
        records=records,
        feature_loader=lambda kind: features[kind],
        results_dir=results_dir,
        device="cpu",
        on_checkpoint=lambda key, _path: commits.append(key),
    )

    # 3 conditions x 1 panel x (1 no_dish + 2 modes x 1 wiring x 1 noise) = 9 units
    assert summary["status"] == "completed"
    assert summary["total_units"] == 9
    assert summary["completed_units"] == 9
    assert summary["fit_split"] == "panel_train_photos_only"
    assert (results_dir / "category_benchmark.json").is_file()
    assert (results_dir / "CATEGORY_BENCHMARK.md").is_file()
    saved = json.loads((results_dir / "category_benchmark.json").read_text(encoding="utf-8"))
    assert saved["dataset"] == "things-eeg2"
    assert set(saved["conditions"]) == {
        CONDITION_PIXEL_PCA,
        CONDITION_DINO_PCA,
        CONDITION_DINO_SITE,
    }
    report = (results_dir / "CATEGORY_BENCHMARK.md").read_text(encoding="utf-8")
    assert "primary panel" in report.lower() or "Primary panel" in report
    for cond in saved["conditions"].values():
        for mode in ("no_dish", "connections_on", "connections_off"):
            assert cond["modes"][mode]["top1_accuracy"]["n"] >= 1
            assert cond["modes"][mode]["macro_f1"]["mean"] is not None
        pulse_rows = [row for row in cond["rows"] if row["readout_mode"] == "no_dish"]
        assert pulse_rows
        assert pulse_rows[0]["pulse_transform"]["fit_split"] == "train"
        assert pulse_rows[0]["pulse_transform"]["n_samples_fit"] == 70
        assert pulse_rows[0]["n_samples_fit"] == 70

    commits_resume: list[str] = []
    summary2 = run_category_benchmark_experiment(
        config=cfg,
        records=records,
        feature_loader=lambda kind: features[kind],
        results_dir=results_dir,
        device="cpu",
        on_checkpoint=lambda key, _path: commits_resume.append(key),
    )
    assert commits_resume == ["__complete__"]
    assert summary2["completed_units"] == 9
    for key in summary["conditions"]:
        a = summary["conditions"][key]["modes"]["connections_on"]["top1_accuracy"]["mean"]
        b = summary2["conditions"][key]["modes"]["connections_on"]["top1_accuracy"]["mean"]
        assert a == pytest.approx(b, abs=1e-12)


def test_modal_category_benchmark_wiring_cli_detached_and_committer(
    tmp_path, monkeypatch, capsys
):
    import torch

    recorded_cmds: list[list[str]] = []
    monkeypatch.setattr(run_modal, "_ensure_auth", lambda: None)
    monkeypatch.setattr(run_modal, "_modal_bin", lambda: "/fake/modal")
    monkeypatch.setattr(
        run_modal.subprocess,
        "run",
        lambda cmd, check, cwd, env: recorded_cmds.append(list(cmd)),
    )
    monkeypatch.setattr(sys, "argv", ["run_modal.py", "category_benchmark"])
    run_modal.main()
    assert recorded_cmds[0][:3] == ["/fake/modal", "run", "--detach"]
    assert recorded_cmds[0][recorded_cmds[0].index("--action") + 1] == "category_benchmark"

    spawned: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(
            modal_app,
            "run_category_benchmark",
            SimpleNamespace(
                spawn=lambda: (
                    spawned.append("run_category_benchmark")
                    or SimpleNamespace(object_id="fc-category-benchmark-1")
                )
            ),
        )
        mp.setattr(modal_app, "app", SimpleNamespace(app_id="ap-category-test"))
        capsys.readouterr()
        modal_app.main.info.raw_f(action="category_benchmark")
        out = capsys.readouterr().out
        payload = json.loads(out[out.index("{") : out.rindex("}") + 1])
    assert spawned == ["run_category_benchmark"]
    assert payload["function"] == "run_category_benchmark"
    assert payload["status"] == "spawned"

    vol = tmp_path / "vol"
    (vol / "data" / "extracted" / "training_images").mkdir(parents=True)
    (vol / "data" / "raw").mkdir(parents=True)
    (vol / "data" / "raw" / "image_metadata.npy").write_bytes(b"ok")
    (vol / "data" / "weights").mkdir(parents=True)
    (vol / "data" / "weights" / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth").write_bytes(b"w")
    (vol / "data" / "cache").mkdir(parents=True)
    (vol / "results" / "vae_cache").mkdir(parents=True)
    monkeypatch.setattr(modal_app, "VOLUME_MOUNT", str(vol))
    status = modal_app._require_category_benchmark_data()
    assert status["vits_maps_cached"] is False
    (vol / "data" / "weights" / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth").unlink()
    with pytest.raises(FileNotFoundError, match="dinov3_vits16"):
        modal_app._require_category_benchmark_data()

    remote = tmp_path / "remote"
    (remote / "configs").mkdir(parents=True)
    (remote / "configs" / "category_benchmark.yaml").write_text(
        (ROOT / "configs" / "category_benchmark.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (vol / "data" / "weights" / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth").write_bytes(b"w")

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

    import scripts.run_category_benchmark as bench_script

    def fake_run(*, config_path, device="auto", on_checkpoint=None):
        loaded = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        assert loaded["encoder"]["device"] == "cuda"
        assert loaded["paths"]["project_root"] == str(remote)
        assert device == "cuda"
        wrapped = _wrap_on_checkpoint(on_checkpoint)
        wrapped("no_dish_pixel_pca_pca_k64_p0", Path("/tmp/no_dish.json"))
        out_dir = Path(remote) / "results" / "category_benchmark"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "CATEGORY_BENCHMARK.md").write_text("# Category benchmark\n", encoding="utf-8")
        (out_dir / "category_benchmark.json").write_text("{}\n", encoding="utf-8")
        return {"status": "completed", "completed_units": 9, "total_units": 9}

    monkeypatch.setattr(bench_script, "run_category_benchmark", fake_run)
    capsys.readouterr()
    res = modal_app.run_category_benchmark.local()
    out = capsys.readouterr().out
    assert events == ["reload", "commit", "commit"]
    assert "modal volume.commit() after category_benchmark (key=no_dish_pixel_pca_pca_k64_p0)" in out
    assert res["status"] == "completed"
    assert res["output_dir"] == "results/category_benchmark"
    assert res["report_written"] is True
    modal_source = (ROOT / "scripts" / "modal_app.py").read_text(encoding="utf-8")
    start = modal_source.index("def run_category_benchmark")
    end = modal_source.index("\ndef run_recurrence_study")
    cat_fn_source = modal_source[start:end]
    assert 'on_checkpoint=_make_checkpoint_committer("category_benchmark")' in cat_fn_source
    assert "results/round4/" not in cat_fn_source
