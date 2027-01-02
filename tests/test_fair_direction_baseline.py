"""Fair direction baseline tests. Made-up pulses only; no stand-in image sets."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.fair_direction_baseline import (
    baseline_settings,
    planned_controls,
    render_fair_direction_markdown,
    run_fair_direction_baseline_from_pulses,
)
from src.video_benchmark import (
    no_dish_final_frame_features,
    no_dish_last_k_frame_features,
    no_dish_leaky_pad_features,
    no_dish_window_size,
)

CONFIG = load_config(ROOT / "configs" / "fair_direction_baseline.yaml")
SCALING = load_config(ROOT / "configs" / "video_scaling.yaml")


def _toy_pulses(n: int, n_video: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0.05, 0.95, size=(n, n_video, 8, 8)).astype(np.float32)


def _toy_labels(n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    direction = np.arange(n, dtype=np.int64) % 4
    quadrant = (np.arange(n, dtype=np.int64) // 4) % 4
    identity = np.arange(n, dtype=np.int64) % 10
    rng.shuffle(direction)
    rng.shuffle(quadrant)
    rng.shuffle(identity)
    return {
        "direction": direction,
        "quadrant": quadrant,
        "identity": identity,
    }


def test_published_no_dish_uses_only_the_current_video_frame():
    source = inspect.getsource(no_dish_final_frame_features)
    assert "arr[:, -1, :, :]" in source
    pulses = _toy_pulses(6, 4, seed=1)
    features = no_dish_final_frame_features(pulses)
    assert features.shape == (6, 8 * 8)
    np.testing.assert_array_equal(features, pulses[:, -1, :, :].reshape(6, -1))
    changed = pulses.copy()
    changed[:, :-1, :, :] = 0.0
    np.testing.assert_array_equal(
        no_dish_final_frame_features(changed),
        features,
    )


def test_last_k_windows_see_the_requested_video_frames():
    pulses = _toy_pulses(5, 8, seed=2)
    last1 = no_dish_last_k_frame_features(pulses, 1)
    last2 = no_dish_last_k_frame_features(pulses, 2)
    last4 = no_dish_last_k_frame_features(pulses, 4)
    last8 = no_dish_last_k_frame_features(pulses, 8)
    np.testing.assert_array_equal(last1, no_dish_final_frame_features(pulses))
    assert last2.shape == (5, 2 * 8 * 8)
    assert last4.shape == (5, 4 * 8 * 8)
    assert last8.shape == (5, 8 * 8 * 8)
    np.testing.assert_array_equal(last2, pulses[:, -2:, :, :].reshape(5, -1))
    np.testing.assert_array_equal(last8, pulses.reshape(5, -1))
    changed = pulses.copy()
    changed[:, 0, :, :] = 0.0
    np.testing.assert_array_equal(no_dish_last_k_frame_features(changed, 2), last2)
    assert not np.array_equal(no_dish_last_k_frame_features(changed, 8), last8)


def test_last_k_on_four_frame_clips_clips_the_eight_frame_window():
    pulses = _toy_pulses(4, 4, seed=3)
    last4 = no_dish_last_k_frame_features(pulses, 4)
    last8 = no_dish_last_k_frame_features(pulses, 8)
    np.testing.assert_array_equal(last4, last8)
    assert no_dish_window_size(4, 8) == 4
    assert no_dish_window_size(4, 2) == 2


def test_leaky_average_is_per_pad_and_uses_earlier_frames():
    pulses = np.zeros((1, 3, 2, 2), dtype=np.float32)
    pulses[0, 0, :, 0] = 1.0
    pulses[0, 1, :, 0] = 0.0
    pulses[0, 2, :, 0] = 0.0
    pulses[0, :, :, 1] = 0.25
    leaky = no_dish_leaky_pad_features(pulses, leak_keep=0.5).reshape(1, 3, 2)
    np.testing.assert_allclose(leaky[0, 0], [1.0, 0.25])
    np.testing.assert_allclose(leaky[0, 1], [0.5, 0.25])
    np.testing.assert_allclose(leaky[0, 2], [0.25, 0.25])
    changed = pulses.copy()
    changed[0, 0, :, 0] = 0.0
    other = no_dish_leaky_pad_features(changed, leak_keep=0.5).reshape(1, 3, 2)
    assert other[0, 2, 0] != leaky[0, 2, 0]
    np.testing.assert_array_equal(other[0, :, 1], leaky[0, :, 1])


def test_same_splits_and_readout_tuning_as_the_dish():
    vb = CONFIG["video_benchmark"]
    scaling_vb = SCALING["video_benchmark"]
    for key in (
        "n_concepts",
        "n_train_photos_per_concept",
        "n_test_photos_per_concept",
        "n_video_frames",
        "n_train_clips",
        "n_test_clips",
        "cv_folds",
    ):
        assert vb[key] == scaling_vb[key]
    assert CONFIG["ridge"]["alpha_grid"] == SCALING["ridge"]["alpha_grid"]
    assert CONFIG["seed"] == SCALING["seed"]
    settings = baseline_settings(CONFIG)
    assert settings["last_frame_windows"] == [1, 2, 4, 8]
    assert settings["leak_keep"] == 0.5
    assert planned_controls(settings) == [
        "no_dish",
        "no_dish_last2",
        "no_dish_last4",
        "no_dish_last8",
        "no_dish_leaky",
    ]


def test_runner_scores_controls_and_writes_report(tmp_path):
    cfg = dict(CONFIG)
    cfg["video_benchmark"] = dict(CONFIG["video_benchmark"])
    cfg["video_benchmark"]["n_train_clips"] = 32
    cfg["video_benchmark"]["n_test_clips"] = 16
    cfg["ridge"] = dict(CONFIG["ridge"])
    cfg["ridge"]["alpha_grid"] = [10.0, 100.0]
    cfg["_root"] = str(ROOT)
    train = _toy_pulses(32, 4, seed=4)
    test = _toy_pulses(16, 4, seed=5)
    report = run_fair_direction_baseline_from_pulses(
        cfg,
        task_b_train=train,
        task_b_test=test,
        task_b_train_labels=_toy_labels(32, seed=6),
        task_b_test_labels=_toy_labels(16, seed=7),
        results_dir=tmp_path / "fair_direction_baseline",
        git_commit="smoke",
        protocol_extra={"task_b_balance": {"balanced": True, "chance_from_final_frame": 0.25}},
    )
    assert report["status"] == "completed"
    assert report["git_commit"] == "smoke"
    assert report["protocol"]["dish_simulated"] is False
    assert set(report["task_b"]) == {
        "no_dish",
        "no_dish_last2",
        "no_dish_last4",
        "no_dish_last8",
        "no_dish_leaky",
    }
    assert report["task_b"]["no_dish"]["n_features"] == 64
    assert report["task_b"]["no_dish_last2"]["n_features"] == 128
    assert report["task_b"]["no_dish_last4"]["n_features"] == 256
    assert report["task_b"]["no_dish_last8"]["frames_used"] == 4
    assert report["task_b"]["no_dish_last8"]["window_clipped"] is True
    assert report["task_b"]["no_dish_leaky"]["n_features"] == 32
    for row in report["task_b"].values():
        assert row["fit_split"] == "train"
        assert row["n_train"] == 32
        assert row["n_test"] == 16
    md_path = tmp_path / "fair_direction_baseline" / "FAIR_DIRECTION_BASELINE.md"
    json_path = tmp_path / "fair_direction_baseline" / "fair_direction_baseline.json"
    assert md_path.is_file()
    assert json_path.is_file()
    text = md_path.read_text(encoding="utf-8")
    assert "arr[:, -1, :, :]" in text
    assert "no_dish_last8" in text
    assert "same 4 frames as `no_dish_last4`" in text
    assert "does not simulate the dish" in text


def test_script_avoids_standins_download_and_modal():
    source = (ROOT / "scripts" / "run_fair_direction_baseline.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered
    assert "download_data" not in lowered
    assert "run_modal" not in lowered
    assert "modal run" not in lowered
    assert CONFIG["dataset"]["name"] == "things-eeg2"
    markdown = render_fair_direction_markdown(
        {
            "status": "completed",
            "git_commit": "abc",
            "seconds": 1.0,
            "protocol": {
                "n_video_frames": 4,
                "n_train_clips": 8,
                "n_test_clips": 4,
                "cv_folds": 5,
                "alpha_grid": [1.0],
                "leak_keep": 0.5,
            },
            "task_b": {
                "no_dish": {
                    "requested_frames": 1,
                    "frames_used": 1,
                    "acc_direction": 0.25,
                    "acc_quadrant": 1.0,
                    "acc_identity": 0.5,
                    "n_features": 64,
                    "window_clipped": False,
                }
            },
            "task_b_balance": {"balanced": True, "chance_from_final_frame": 0.25},
        }
    )
    assert "current video frame" in markdown
