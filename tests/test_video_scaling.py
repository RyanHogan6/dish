"""Video scaling tests. Made-up pulses only; no stand-in image sets."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.network import build_network
from src.video_benchmark import simulate_continuous_clips
from src.video_scaling import (
    apply_sheet,
    choose_inhibition,
    measure_wiring,
    missing_required_calibrations,
    render_scaling_markdown,
    run_video_scaling_from_pulses,
    scaling_settings,
    sizes_required_to_pass,
    sizes_requiring_calibration,
    sizes_to_score,
)

CONFIG = load_config(ROOT / "configs" / "video_scaling.yaml")
BASELINE = load_config(ROOT / "configs" / "video_benchmark.yaml")


def test_default_256_wiring_matches_video_benchmark():
    assert int(BASELINE["dish"]["grid_rows"]) == 16
    assert int(BASELINE["dish"]["grid_cols"]) == 16
    assert int(CONFIG["dish"]["grid_rows"]) == 16
    assert int(CONFIG["dish"]["grid_cols"]) == 16
    left = build_network(BASELINE)
    right = build_network(CONFIG)
    np.testing.assert_array_equal(left.W, right.W)
    assert left.config.n_neurons == 256
    assert left.n_exc == 205


def test_larger_sheets_keep_pads_and_in_degree():
    settings = scaling_settings(CONFIG)
    reference = measure_wiring(CONFIG)
    assert reference["n_neurons"] == 256
    assert reference["n_pads"] == 64
    expected = {
        512: (16, 32, 410),
        1024: (32, 32, 819),
        2048: (32, 64, 1638),
        4096: (64, 64, 3277),
        8192: (64, 128, 6554),
        16384: (128, 128, 13107),
    }
    for size in settings["sizes"]:
        n = int(size["n_neurons"])
        if n == 256:
            continue
        rows, cols, n_exc = expected[n]
        assert int(size["grid_rows"]) == rows
        assert int(size["grid_cols"]) == cols
        assert rows * cols == n
        if n > 8192:
            # The 16384 build peaked near 16 GiB and is checked outside unit tests.
            continue
        sheet = apply_sheet(
            CONFIG,
            size,
            w_inh=float(CONFIG["dish"]["w_inh"]),
            frac_exc=0.8,
            pulse_amplitude=36.0,
            reference_abs_row_sum=float(reference["mean_abs_row_sum"]),
        )
        wiring = measure_wiring(sheet)
        dish = build_network(sheet)
        assert wiring["n_neurons"] == n
        assert dish.n_exc == n_exc
        assert wiring["n_pads"] == 64
        assert wiring["finite_weights"] is True
        assert 16.0 <= wiring["realized_mean_in_degree"] <= 32.0
        if wiring["row_sum_scale"] != 1.0:
            rel = abs(wiring["mean_abs_row_sum"] - reference["mean_abs_row_sum"]) / reference[
                "mean_abs_row_sum"
            ]
            assert rel <= 0.10 + 1e-6


def test_readout_width_scales_with_neuron_count():
    rng = np.random.default_rng(0)
    pulses = rng.uniform(0.05, 0.95, size=(2, 4, 8, 8)).astype(np.float32)
    settings = scaling_settings(CONFIG)
    for n, width in ((256, 13 * 256), (512, 13 * 512)):
        size = next(row for row in settings["sizes"] if int(row["n_neurons"]) == n)
        sheet = apply_sheet(
            CONFIG,
            size,
            w_inh=4.0,
            frac_exc=0.8,
            pulse_amplitude=36.0,
            reference_abs_row_sum=None,
        )
        sheet["dish"]["batch_size"] = 2
        features, fire = simulate_continuous_clips(
            pulses,
            sheet,
            {"name": "connections_off", "recurrent": False, "recurrent_scale": 0.0},
            wiring_seed=0,
            noise_seed=11,
            gap_ms=0,
            device="cpu",
        )
        assert features.shape == (2, width)
        assert fire >= 0.0


def test_inhibition_grid_extends_above_twelve():
    settings = scaling_settings(CONFIG)
    grid = settings["w_inh_grid"]
    assert 12.0 in grid
    assert max(grid) > 12.0
    assert grid == sorted(grid)
    assert float(CONFIG["dish"]["pulse_amplitude"]) == 36.0
    assert settings["fire_min"] == 0.15
    assert settings["fire_max"] == 0.40


def test_every_scored_size_must_calibrate_before_scoring():
    settings = scaling_settings(CONFIG)
    configured = [int(size["n_neurons"]) for size in settings["sizes"]]
    assert configured == [256, 512, 1024, 2048, 4096, 8192, 16384]
    assert sizes_requiring_calibration(settings) == configured
    assert settings["calibration_sizes"] == configured
    assert sizes_to_score(settings) == [512, 1024, 2048, 4096, 8192, 16384]
    assert sizes_required_to_pass(settings) == []
    assert settings["allow_failed_sizes"] == configured
    assert 256 not in sizes_to_score(settings)
    assert 32768 not in configured
    assert 65536 not in configured


def test_shared_inhibition_choice_uses_smallest_passing_gain():
    settings = scaling_settings(CONFIG)
    settings["sizes"] = [
        {"name": "n256", "n_neurons": 256, "grid_rows": 16, "grid_cols": 16},
        {"name": "n512", "n_neurons": 512, "grid_rows": 16, "grid_cols": 32},
    ]
    settings["calibration_sizes"] = [256, 512]
    settings["score_sizes"] = [256, 512]
    settings["allow_failed_sizes"] = []
    per_size = {
        256: {
            "trials": [
                {"w_inh": 4.0, "passed": False},
                {"w_inh": 6.0, "passed": True},
                {"w_inh": 8.0, "passed": True},
            ],
            "w_inh": 6.0,
        },
        512: {
            "trials": [
                {"w_inh": 4.0, "passed": False},
                {"w_inh": 6.0, "passed": False},
                {"w_inh": 8.0, "passed": True},
            ],
            "w_inh": 8.0,
        },
    }
    choice = choose_inhibition(per_size, settings)
    assert choice["mode"] == "shared"
    assert choice["shared_w_inh"] == 8.0


def test_shared_choice_requires_every_scored_size():
    settings = scaling_settings(CONFIG)
    per_size = {
        256: {"trials": [{"w_inh": 16.0, "passed": True}], "w_inh": 16.0},
        512: {"trials": [{"w_inh": 16.0, "passed": True}], "w_inh": 16.0},
    }
    choice = choose_inhibition(per_size, settings)
    assert choice["mode"] == "per_size"
    assert choice["shared_w_inh"] is None
    assert choice["w_inh_by_n"]["1024"] is None
    assert choice["w_inh_by_n"]["2048"] is None
    assert choice["w_inh_by_n"]["16384"] is None


def test_failed_256_does_not_block_larger_sheet_scoring():
    settings = scaling_settings(CONFIG)
    per_size = {
        256: {"trials": [{"w_inh": 32.0, "passed": False}], "w_inh": None, "passed": False},
        512: {"trials": [{"w_inh": 12.0, "passed": True}], "w_inh": 12.0, "passed": True},
        1024: {"trials": [{"w_inh": 10.0, "passed": True}, {"w_inh": 12.0, "passed": True}], "w_inh": 10.0, "passed": True},
        2048: {"trials": [{"w_inh": 10.0, "passed": True}, {"w_inh": 12.0, "passed": True}], "w_inh": 10.0, "passed": True},
    }
    choice = choose_inhibition(per_size, settings)
    assert choice["w_inh_by_n"]["256"] is None
    assert choice["w_inh_by_n"]["512"] == 12.0
    assert missing_required_calibrations(choice, per_size, settings) == []
    blocked = dict(per_size)
    blocked[1024] = {"trials": [{"w_inh": 10.0, "passed": False}], "w_inh": None, "passed": False}
    blocked[4096] = {"trials": [{"w_inh": 16.0, "passed": True}], "w_inh": 16.0, "passed": True}
    blocked_choice = choose_inhibition(blocked, settings)
    assert missing_required_calibrations(blocked_choice, blocked, settings) == []
    assert blocked_choice["w_inh_by_n"]["1024"] is None
    assert blocked_choice["w_inh_by_n"]["4096"] == 16.0
    assert 16384 in sizes_to_score(settings)


def test_calibration_markdown_includes_trial_fires():
    report = {
        "status": "stopped_calibration",
        "git_commit": "abc",
        "seconds": 1.0,
        "gpu_cost_usd": 0.0,
        "frac_exc": 0.75,
        "frac_fallback_used": True,
        "inhibition": {"mode": "per_size"},
        "calibration": {
            "256": {
                "passed": False,
                "w_inh": None,
                "amplitude": {"pulse_amplitude": 36.0},
                "trials": [
                    {
                        "w_inh": 16.0,
                        "passed": False,
                        "fires": {
                            "connections_off": 0.21,
                            "scale_1.00": 1.07,
                            "timing_scale_0.50": 9.38,
                        },
                    }
                ],
            }
        },
        "sizes": {},
        "checks": {"checks": []},
    }
    text = render_scaling_markdown(report)
    assert "## Calibration" in text
    assert "1.0700" in text
    assert "9.3800" in text
    assert "36.0" in text
    skipped = dict(report)
    skipped["skipped_sizes"] = {"256": {"reason": "calibration_failed"}}
    skipped_text = render_scaling_markdown(skipped)
    assert "## Skipped sizes" in skipped_text
    assert "Task A/B were not scored" in skipped_text


def test_scaling_smoke_writes_separate_report(tmp_path):
    rng = np.random.default_rng(4)
    n_train, n_test = 20, 8

    def _pulses(n: int) -> np.ndarray:
        return rng.uniform(0.05, 0.95, size=(n, 4, 8, 8)).astype(np.float32)

    cfg = dict(CONFIG)
    cfg["video_benchmark"] = dict(CONFIG["video_benchmark"])
    cfg["video_scaling"] = dict(CONFIG["video_scaling"])
    cfg["video_scaling"]["sizes"] = [
        {"name": "n256", "n_neurons": 256, "grid_rows": 16, "grid_cols": 16}
    ]
    cfg["video_scaling"]["calibration_sizes"] = [256]
    cfg["video_scaling"]["score_sizes"] = [256]
    cfg["video_scaling"]["allow_failed_sizes"] = []
    cfg["video_scaling"]["w_inh_grid"] = [4.0]
    cfg["video_scaling"]["calibration_clips"] = 8
    cfg["video_scaling"]["wiring_seeds"] = [0]
    cfg["video_scaling"]["small_n"] = [256]
    cfg["video_scaling"]["smoke_clips"] = 4
    cfg["dish"] = dict(CONFIG["dish"])
    cfg["dish"]["batch_size"] = 10
    cfg["ridge"] = dict(CONFIG["ridge"])
    cfg["ridge"]["alpha_grid"] = [10.0, 100.0]
    cfg["_root"] = str(ROOT)

    y_a = {
        "t": np.arange(n_train) % 10,
        "t1": np.arange(n_train) % 10,
        "t2": np.arange(n_train) % 10,
    }
    y_a_te = {key: np.arange(n_test) % 10 for key in y_a}
    y_b = {
        "direction": np.arange(n_train) % 4,
        "quadrant": np.arange(n_train) % 4,
        "identity": np.arange(n_train) % 10,
    }
    y_b_te = {
        "direction": np.arange(n_test) % 4,
        "quadrant": np.arange(n_test) % 4,
        "identity": np.arange(n_test) % 10,
    }
    report = run_video_scaling_from_pulses(
        cfg,
        task_a_train=_pulses(n_train),
        task_a_test=_pulses(n_test),
        task_a_train_labels=y_a,
        task_a_test_labels=y_a_te,
        task_b_train=_pulses(n_train),
        task_b_test=_pulses(n_test),
        task_b_train_labels=y_b,
        task_b_test_labels=y_b_te,
        results_dir=tmp_path / "video_scaling",
        device="cpu",
        git_commit="scale-smoke",
        protocol_extra={"task_b_balance": {"balanced": True}},
    )
    assert report["git_commit"] == "scale-smoke"
    assert report["status"] in {"completed", "stopped_calibration"}
    assert (tmp_path / "video_scaling" / "VIDEO_SCALING.md").is_file()
    assert (tmp_path / "video_scaling" / "video_scaling.json").is_file()
    assert not (tmp_path / "video_benchmark").exists()
    for row in report["calibration"].values():
        assert row["fit_split"] == "train"
    source = (ROOT / "scripts" / "run_video_scaling.py").read_text(encoding="utf-8").lower()
    assert "mnist" not in source
    assert "load_digits" not in source


def test_modal_wrapper_exposes_video_scaling_action():
    source = (ROOT / "scripts" / "modal_app.py").read_text(encoding="utf-8")
    wrapper = (ROOT / "scripts" / "run_modal.py").read_text(encoding="utf-8")
    assert "def run_video_scaling(git_commit: str = \"\")" in source
    assert '_make_checkpoint_committer("video_scaling")' in source
    assert 'action == "video_scaling"' in source
    assert "video_scaling" in wrapper
    assert "results/video_scaling/VIDEO_SCALING.md" in source
    assert "results/video_benchmark/VIDEO_BENCHMARK.md" in source
