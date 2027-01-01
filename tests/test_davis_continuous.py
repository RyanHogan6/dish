"""DAVIS continuous-stream tests. Synthetic frames only; no dataset download."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.davis_continuous import (
    build_stream_index,
    fit_train_pulse_transform,
    labels_from_streams,
    run_davis_continuous_from_pulses,
)
from src.data.davis2017 import (
    direction_label,
    load_split,
    sample_frame_indices,
    sequence_labels,
)
from src.video_benchmark import simulate_continuous_clips, simulate_reset_clips


CONFIG = load_config(ROOT / "configs" / "davis_continuous.yaml")


def _write_sequence(root: Path, split: str, name: str, n_frames: int, dx: int, dy: int) -> None:
    frame_dir = root / "JPEGImages" / "480p" / name
    mask_dir = root / "Annotations" / "480p" / name
    frame_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    split_path = root / "ImageSets" / "2017" / f"{split}.txt"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    with split_path.open("a", encoding="utf-8") as handle:
        handle.write(name + "\n")
    for i in range(n_frames):
        rgb = Image.new("RGB", (64, 48), (30, 30, 30))
        mask = Image.new("L", (64, 48), 0)
        x = 24 + i * dx
        y = 16 + i * dy
        for yy in range(y, min(y + 8, 48)):
            for xx in range(x, min(x + 8, 64)):
                rgb.putpixel((xx, yy), (200, 40, 40))
                mask.putpixel((xx, yy), 1)
        rgb.save(frame_dir / f"{i:05d}.jpg")
        mask.save(mask_dir / f"{i:05d}.png")
        rgb.close()
        mask.close()


def _fake_davis(tmp_path: Path) -> dict:
    root = tmp_path / "davis" / "DAVIS"
    motions = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    for i in range(8):
        dx, dy = motions[i % 4]
        _write_sequence(root, "train", f"train_{i:02d}", 20, dx, dy)
    for i in range(4):
        dx, dy = motions[i % 4]
        _write_sequence(root, "val", f"val_{i:02d}", 20, dx, dy)
    cfg = dict(CONFIG)
    cfg["paths"] = dict(CONFIG["paths"])
    cfg["paths"]["davis_dir"] = str(tmp_path / "davis")
    cfg["_root"] = str(tmp_path)
    return cfg


def test_agents_exception_names_davis_only():
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "DAVIS 2017 may be used only for the continuous real-video dish experiment" in text
    assert "EEG claims stay on THINGS-EEG2" in text
    assert "GOT-10k" in text
    download = (ROOT / "scripts" / "download_davis.py").read_text(encoding="utf-8")
    assert "zip_url" in download
    assert CONFIG["dataset"]["zip_name"] == "DAVIS-2017-trainval-480p.zip"
    assert "data.vision.ee.ethz.ch" in CONFIG["dataset"]["zip_url"]
    assert CONFIG["dataset"]["name"] == "davis-2017"
    assert int(CONFIG["dataset"]["zip_bytes"]) == 832766765


def test_loader_reads_desktop_davis_folder(tmp_path):
    cfg = _fake_davis(tmp_path)
    train = load_split(cfg, "train")
    val = load_split(cfg, "val")
    assert len(train) == 8
    assert len(val) == 4
    assert train[0].frame_paths[0].is_file()
    indices = sample_frame_indices(20, 4)
    labels = sequence_labels(train[0], indices)
    assert labels is not None
    assert labels["direction"] == 1
    assert direction_label((0.0, 0.0), (3.0, 1.0)) == 1


def test_stream_labels_and_train_only_pulse_fit(tmp_path):
    cfg = _fake_davis(tmp_path)
    rows = build_stream_index(load_split(cfg, "train"), 4)
    labels = labels_from_streams(rows)
    assert set(labels["direction"].tolist()) == {0, 1, 2, 3}
    rng = np.random.default_rng(0)
    train_maps = rng.normal(size=(len(rows) * 4, 2, 4, 8)).astype(np.float32)
    test_maps = rng.normal(size=(8, 2, 4, 8)).astype(np.float32)
    transform = fit_train_pulse_transform(train_maps, cfg)
    assert transform.fit_split_ == "train"
    assert transform.n_samples_fit_ == train_maps.shape[0]
    leaked = fit_train_pulse_transform(np.concatenate([train_maps, test_maps], axis=0), cfg)
    assert leaked.n_samples_fit_ != transform.n_samples_fit_


def test_continuous_stream_smoke_and_reset(tmp_path):
    rng = np.random.default_rng(4)
    n_train, n_test, n_frames = 16, 8, 4
    train = rng.uniform(0.05, 0.95, size=(n_train, n_frames, 8, 8)).astype(np.float32)
    test = rng.uniform(0.05, 0.95, size=(n_test, n_frames, 8, 8)).astype(np.float32)
    train_labels = {
        "direction": np.tile(np.arange(4), n_train // 4),
        "quadrant": np.repeat(np.arange(4), n_train // 4),
    }
    test_labels = {
        "direction": np.tile(np.arange(4), n_test // 4),
        "quadrant": np.repeat(np.arange(4), n_test // 4),
    }
    cfg = dict(CONFIG)
    cfg["davis_continuous"] = dict(CONFIG["davis_continuous"])
    cfg["davis_continuous"]["wiring_seeds"] = [0]
    cfg["davis_continuous"]["cv_folds"] = 2
    cfg["davis_continuous"]["n_stream_frames"] = n_frames
    cfg["davis_continuous"]["conditions"] = [
        {"name": "connections_off", "recurrent": False, "recurrent_scale": 0.0}
    ]
    cfg["davis_continuous"]["reset_conditions"] = ["connections_off"]
    cfg["dish"] = dict(CONFIG["dish"])
    cfg["dish"]["batch_size"] = 8
    cfg["ridge"] = dict(CONFIG["ridge"])
    cfg["ridge"]["alpha_grid"] = [10.0, 100.0]
    cfg["_root"] = str(ROOT)

    report = run_davis_continuous_from_pulses(
        cfg,
        train_pulses=train,
        test_pulses=test,
        train_labels=train_labels,
        test_labels=test_labels,
        results_dir=tmp_path / "davis_continuous",
        device="cpu",
        git_commit="smoke",
    )
    assert report["status"] == "completed"
    assert report["continuous_state"] is True
    assert report["git_commit"] == "smoke"
    assert "no_dish" in report["conditions"]
    assert "connections_off" in report["conditions"]
    assert "reset_connections_off" in report["conditions"]
    md = (tmp_path / "davis_continuous" / "DAVIS_CONTINUOUS.md").read_text(encoding="utf-8")
    assert "never resets between frames" in md
    assert "THINGS-EEG2" in md

    cont, _ = simulate_continuous_clips(
        train[:4],
        cfg,
        {"name": "connections_off", "recurrent": False, "recurrent_scale": 0.0},
        0,
        11,
        0,
        device="cpu",
    )
    reset, _ = simulate_reset_clips(
        train[:4],
        cfg,
        {"name": "connections_off", "recurrent": False, "recurrent_scale": 0.0},
        0,
        11,
        0,
        device="cpu",
    )
    assert cont.shape == reset.shape
    source = (ROOT / "scripts" / "run_davis_continuous.py").read_text(encoding="utf-8").lower()
    assert "load_digits" not in source
    assert "davis-2017" in source
