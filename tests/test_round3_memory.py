"""Gate 3b memory-curve tests using fast synthetic pulses (no dataset downloads)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data.things_eeg2 import ImageRecord
from src.dish_cuda import _run_spatiotemporal_torch
from src.network import build_network
from src.round3_memory import (
    REAL_CELL_NOTE,
    _fit_svd_cache,
    _one_hot,
    _predict_from_svd,
    build_dish_config,
    build_matched_random_pulses,
    checkpoint_path_for_block,
    evaluate_gate3b_verdict,
    fit_and_score_ridge_classifier,
    render_gate3b_markdown,
    run_memory_experiment,
    select_memory_photos,
    simulate_memory_trials,
    summarize_memory_blocks,
)

CONFIG = load_config(ROOT / "configs" / "round3_memory.yaml")


def _synthetic_image_records(n: int = 200) -> list[ImageRecord]:
    return [
        ImageRecord(
            image_id=f"test-{i:05d}",
            concept=f"{i:05d}_concept_{i}",
            category=f"cat_{i}",
            filename=f"img_{i:05d}.jpg",
            path=Path(f"data/extracted/test_images/{i:05d}_concept_{i}/img_{i:05d}.jpg"),
            split="test",
            index=i,
        )
        for i in range(n)
    ]


def _make_synthetic_block(
    *,
    stimulus_type: str,
    condition: str,
    delay_ms: int,
    wiring_seed: int,
    accuracy: float,
    shuffled_accuracy: float = 0.125,
    perm_null_center: float = 0.125,
    perm_null_scale: float = 0.015,
    n_perm: int = 200,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed + wiring_seed * 17 + delay_ms)
    perms = np.clip(rng.normal(perm_null_center, perm_null_scale, size=n_perm), 0.0, 1.0)
    return {
        "stimulus_type": stimulus_type,
        "condition": condition,
        "recurrent": condition == "connections_on",
        "delay_ms": int(delay_ms),
        "delay_steps": int(delay_ms),
        "wiring_seed": int(wiring_seed),
        "accuracy": float(accuracy),
        "shuffled_accuracy": float(shuffled_accuracy),
        "mean_response_firing_rate": 0.05 if condition == "connections_on" else 0.01,
        "perm_accuracies": [float(v) for v in perms],
        "wiring_p_value": float((1 + np.sum(perms >= accuracy - 1e-12)) / (1 + n_perm)),
        "perm_null_mean": float(np.mean(perms)),
        "perm_null_std": float(np.std(perms, ddof=1)),
        "perm_null_p95": float(np.quantile(perms, 0.95)),
    }


def test_round3_memory_config_uses_things_eeg2_and_response_only():
    assert CONFIG["dataset"]["name"] == "things-eeg2"
    mem = CONFIG["round3_memory"]
    assert mem["record_mode"] == "response"
    assert mem["delays_ms"] == [0, 50, 100, 300, 1000]
    assert mem["n_photos"] == 8
    assert len(mem["photo_indices"]) == 8
    assert len(set(mem["photo_indices"])) == 8
    assert mem["wiring_seeds"] == [0, 1, 2, 3, 4]
    assert mem["stimulus_types"] == ["photo", "matched_random"]
    assert mem["conditions"] == ["connections_on", "connections_off"]
    source = (ROOT / "scripts" / "run_round3_memory.py").read_text(encoding="utf-8").lower()
    assert "mnist" not in source
    assert "load_digits" not in source
    assert "sklearn.datasets" not in source


def test_response_mode_and_delay_exclude_stimulus_bins_and_shift_window():
    rng = np.random.default_rng(7)
    rates = rng.uniform(0.1, 0.9, size=(3, 8, 8)).astype(np.float32)
    pads = np.asarray(CONFIG["stimulus"]["stim_pad_indices"], dtype=np.int64)

    # 1. record_mode="response" at delay=0 must match ONLY the post-stim bins of record_mode="both".
    cfg0 = build_dish_config(CONFIG, wiring_seed=0, noise_seed=55, recurrent=True, delay_steps=0)
    both = build_network(cfg0).run_spatiotemporal(
        rates,
        pads,
        warmup_steps=40,
        frame_steps=20,
        response_steps=100,
        n_bins=5,
        record_mode="both",
        device="cpu",
    )
    resp = build_network(cfg0).run_spatiotemporal(
        rates,
        pads,
        warmup_steps=40,
        frame_steps=20,
        response_steps=100,
        n_bins=5,
        record_mode="response",
        device="cpu",
    )
    assert both.shape == (3, 8 + 5, 256)
    assert resp.shape == (3, 5, 256)
    np.testing.assert_array_equal(resp, both[:, 8:, :])

    # 2. delay=40 ms with 60 ms window (3 bins of 20 ms) must equal bins [2:5] of delay=0 with 100 ms (5 bins).
    cfg_delayed = build_dish_config(
        CONFIG, wiring_seed=0, noise_seed=55, recurrent=True, delay_steps=40
    )
    delayed = build_network(cfg_delayed).run_spatiotemporal(
        rates,
        pads,
        warmup_steps=40,
        frame_steps=20,
        response_steps=60,
        n_bins=3,
        record_mode="response",
        device="cpu",
    )
    assert delayed.shape == (3, 3, 256)
    np.testing.assert_array_equal(delayed, resp[:, 2:5, :])

    # 3. Negative response_delay_steps is rejected on both CPU and PyTorch paths.
    bad_cfg = copy.deepcopy(cfg0)
    bad_cfg["dish"]["response_delay_steps"] = -10
    with pytest.raises(ValueError, match="non-negative"):
        build_network(bad_cfg).run_spatiotemporal(
            rates, pads, 40, 20, 100, 5, record_mode="response", device="cpu"
        )
    with pytest.raises(ValueError, match="non-negative"):
        _run_spatiotemporal_torch(
            build_network(bad_cfg),
            rates,
            pads,
            40,
            20,
            100,
            5,
            record_mode="response",
            torch_device="cpu",
        )


@pytest.mark.parametrize("recurrent", [True, False])
def test_torch_cuda_implementation_matches_cpu_with_response_delay(recurrent: bool):
    rng = np.random.default_rng(123)
    rates = rng.uniform(0.05, 0.95, size=(4, 8, 8)).astype(np.float32)
    pads = np.asarray(CONFIG["stimulus"]["stim_pad_indices"], dtype=np.int64)
    cfg = build_dish_config(
        CONFIG, wiring_seed=2, noise_seed=99, recurrent=recurrent, delay_steps=50
    )
    kwargs = dict(
        stim_pad_indices=pads,
        warmup_steps=40,
        frame_steps=20,
        response_steps=100,
        n_bins=5,
        record_mode="response",
        return_pulses=True,
    )
    cpu_out, cpu_pulses = build_network(cfg).run_spatiotemporal(
        rates, device="cpu", **kwargs
    )
    torch_out, torch_pulses = _run_spatiotemporal_torch(
        build_network(cfg), rates, torch_device="cpu", **kwargs
    )
    np.testing.assert_allclose(cpu_out, torch_out, rtol=0.0, atol=0.0)
    np.testing.assert_array_equal(cpu_pulses, torch_pulses)

    if torch.cuda.is_available():
        gpu_out, gpu_pulses = build_network(cfg).run_spatiotemporal(
            rates, device="cuda", **kwargs
        )
        np.testing.assert_allclose(cpu_out, gpu_out, rtol=0.0, atol=0.0)
        np.testing.assert_array_equal(cpu_pulses, gpu_pulses)


def test_connections_off_zeroes_recurrent_weights_only():
    cfg_on = build_dish_config(CONFIG, wiring_seed=3, noise_seed=11, recurrent=True, delay_steps=100)
    cfg_off = build_dish_config(CONFIG, wiring_seed=3, noise_seed=11, recurrent=False, delay_steps=100)
    dish_on = build_network(cfg_on)
    dish_off = build_network(cfg_off)
    assert np.any(dish_on.W != 0.0)
    assert np.all(dish_off.W == 0.0)
    np.testing.assert_array_equal(dish_on.a, dish_off.a)
    np.testing.assert_array_equal(dish_on.b, dish_off.b)
    np.testing.assert_array_equal(dish_on.c, dish_off.c)
    np.testing.assert_array_equal(dish_on.d, dish_off.d)
    np.testing.assert_array_equal(dish_on.coupling, dish_off.coupling)


def test_photo_selection_and_matched_random_patterns():
    records = _synthetic_image_records(200)
    indices, selected = select_memory_photos(
        records, photo_indices=CONFIG["round3_memory"]["photo_indices"], n_photos=8
    )
    assert indices == [0, 25, 50, 75, 100, 125, 150, 175]
    assert len(selected) == 8
    assert selected[0]["test_index"] == 0
    assert selected[1]["path"].endswith("img_00025.jpg")

    with pytest.raises(ValueError, match="unique"):
        select_memory_photos(records, photo_indices=[0, 0, 2, 3, 4, 5, 6, 7], n_photos=8)

    rng = np.random.default_rng(19)
    photo_pulses = rng.uniform(0.0, 1.0, size=(8, 8, 8)).astype(np.float32)
    rand_a = build_matched_random_pulses(photo_pulses, seed=42)
    rand_b = build_matched_random_pulses(photo_pulses, seed=42)
    np.testing.assert_array_equal(rand_a, rand_b)
    assert not np.allclose(photo_pulses, rand_a)
    # Exact per-pattern and global marginal pulse distribution match.
    for i in range(8):
        np.testing.assert_array_equal(np.sort(photo_pulses[i].ravel()), np.sort(rand_a[i].ravel()))
    np.testing.assert_allclose(photo_pulses.mean(), rand_a.mean(), atol=1e-6)
    np.testing.assert_allclose(photo_pulses.std(), rand_a.std(), atol=1e-6)


def test_ridge_classifier_matches_sklearn_and_shuffled_control_is_at_chance():
    rng = np.random.default_rng(2026)
    n_classes = 8
    n_train_per = 30
    n_test_per = 15
    n_features = 64

    centroids = rng.normal(scale=1.5, size=(n_classes, n_features))
    y_train = np.repeat(np.arange(n_classes), n_train_per)
    y_test = np.repeat(np.arange(n_classes), n_test_per)
    X_train = centroids[y_train] + rng.normal(scale=0.6, size=(y_train.size, n_features))
    X_test = centroids[y_test] + rng.normal(scale=0.6, size=(y_test.size, n_features))

    # SVD ridge matches sklearn Ridge to numerical precision.
    Y_oh = _one_hot(y_train, n_classes)
    u, s, _, z_te = _fit_svd_cache(X_train, X_test)
    svd_pred = _predict_from_svd(u, s, z_te, Y_oh, alpha=10.0)
    sk_pred = Ridge(alpha=10.0, fit_intercept=True).fit(X_train, Y_oh).predict(X_test)
    np.testing.assert_allclose(svd_pred, sk_pred, rtol=1e-5, atol=1e-6)

    result = fit_and_score_ridge_classifier(
        X_train,
        y_train,
        X_test,
        y_test,
        alpha_grid=[0.1, 1.0, 10.0, 100.0],
        n_classes=n_classes,
        cv_folds=5,
        seed=0,
        n_shuffle_repeats=10,
        n_permutations=200,
        permutation_seed=123,
    )
    assert result["fit_split"] == "train"
    assert result["accuracy"] > 0.90
    assert result["wiring_p_value"] < 0.01
    assert abs(result["shuffled_accuracy"] - 0.125) <= 0.03

    # Silent / zero-spike response yields exact chance accuracy and non-significant p-value.
    zeros_tr = np.zeros_like(X_train)
    zeros_te = np.zeros_like(X_test)
    silent = fit_and_score_ridge_classifier(
        zeros_tr,
        y_train,
        zeros_te,
        y_test,
        alpha_grid=[1.0, 10.0, 100.0],
        n_classes=n_classes,
        cv_folds=5,
        seed=0,
        n_shuffle_repeats=5,
        n_permutations=100,
        permutation_seed=123,
    )
    assert silent["accuracy"] == pytest.approx(0.125)
    assert silent["shuffled_accuracy"] == pytest.approx(0.125)
    assert silent["wiring_p_value"] == pytest.approx(1.0)


def test_checkpoint_save_resume_is_idempotent_and_invokes_callback(tmp_path: Path, monkeypatch):
    cfg = copy.deepcopy(CONFIG)
    cfg["round3_memory"]["delays_ms"] = [0, 100]
    cfg["round3_memory"]["wiring_seeds"] = [0, 1]
    cfg["round3_memory"]["n_train_repeats"] = 4
    cfg["round3_memory"]["n_test_repeats"] = 2
    cfg["round3_memory"]["cv_folds"] = 2
    cfg["round3_memory"]["n_shuffle_repeats"] = 2
    cfg["round3_memory"]["n_permutations"] = 25
    cfg["round3_memory"]["response_steps"] = 40
    cfg["round3_memory"]["n_bins"] = 2
    cfg["dish"]["response_steps"] = 40
    cfg["dish"]["n_bins"] = 2
    cfg["dish"]["warmup_steps"] = 10
    cfg["dish"]["frame_steps"] = 5

    rng = np.random.default_rng(5)
    photo_pulses = rng.uniform(0.1, 0.9, size=(8, 8, 8)).astype(np.float32)
    _, selected = select_memory_photos(
        _synthetic_image_records(200),
        photo_indices=cfg["round3_memory"]["photo_indices"],
        n_photos=8,
    )

    out_dir = tmp_path / "round3"
    commits_zero_arg = 0

    def fake_volume_commit() -> None:
        nonlocal commits_zero_arg
        commits_zero_arg += 1

    report1 = run_memory_experiment(
        cfg,
        photo_pulses,
        selected,
        out_dir,
        device="cpu",
        on_checkpoint=fake_volume_commit,
        git_commit="deadbeef1234",
    )

    expected_blocks = 2 * 2 * 2 * 2  # 2 stim x 2 delays x 2 conditions x 2 wirings = 16
    assert report1["status"] == "completed"
    assert report1["completed_blocks"] == expected_blocks
    assert report1["resumed_blocks"] == 0
    assert report1["git_commit"] == "deadbeef1234"
    assert commits_zero_arg == expected_blocks + 1  # 16 block commits + 1 final commit
    assert (out_dir / "round3_memory.json").is_file()
    assert (out_dir / "memory_progress.md").is_file()
    assert (out_dir / "GATE3B.md").is_file()
    ckpts = list((out_dir / "memory_checkpoints").glob("*.json"))
    assert len(ckpts) == expected_blocks

    # Full resume: must NOT re-evaluate any block and must match summary & verdict identically.
    def _fail_if_called(*_args, **_kwargs):
        raise AssertionError("evaluate_memory_block should not be called on full resume")

    monkeypatch.setattr("src.round3_memory.evaluate_memory_block", _fail_if_called)
    events_one_arg: list[dict] = []
    report2 = run_memory_experiment(
        cfg,
        photo_pulses,
        selected,
        out_dir,
        device="cpu",
        on_checkpoint=lambda info: events_one_arg.append(info),
        git_commit="deadbeef1234",
    )
    assert report2["resumed_blocks"] == expected_blocks
    assert report2["summary"] == report1["summary"]
    assert report2["verdict"] == report1["verdict"]
    assert len(events_one_arg) == 1 and events_one_arg[0]["final"] is True

    # Partial resume: delete one checkpoint, restore evaluator, verify exact idempotence.
    monkeypatch.undo()
    dropped = checkpoint_path_for_block(
        out_dir / "memory_checkpoints", "photo", "connections_on", 100, 1
    )
    dropped.unlink()
    recomputed_events: list[dict] = []
    report3 = run_memory_experiment(
        cfg,
        photo_pulses,
        selected,
        out_dir,
        device="cpu",
        on_checkpoint=lambda info: recomputed_events.append(info),
        git_commit="deadbeef1234",
    )
    assert report3["resumed_blocks"] == expected_blocks - 1
    assert len(recomputed_events) == 2  # 1 recomputed block + 1 final commit
    assert report3["summary"] == report1["summary"]
    assert report3["verdict"] == report1["verdict"]


def test_gate3b_verdict_pass_network_vs_single_cell_and_fail_cases():
    delays = [0, 50, 100, 300, 1000]
    wirings = [0, 1, 2, 3, 4]

    def _build_curve(on_by_delay: dict[int, list[float]], off_by_delay: dict[int, list[float]], shuf_val: float = 0.125):
        blocks = []
        for stim in ("photo", "matched_random"):
            for d in delays:
                for w in wirings:
                    on_acc = on_by_delay[d][w]
                    off_acc = off_by_delay[d][w]
                    blocks.append(
                        _make_synthetic_block(
                            stimulus_type=stim,
                            condition="connections_on",
                            delay_ms=d,
                            wiring_seed=w,
                            accuracy=on_acc,
                            shuffled_accuracy=shuf_val,
                            seed=10,
                        )
                    )
                    blocks.append(
                        _make_synthetic_block(
                            stimulus_type=stim,
                            condition="connections_off",
                            delay_ms=d,
                            wiring_seed=w,
                            accuracy=off_acc,
                            shuffled_accuracy=shuf_val,
                            seed=20,
                        )
                    )
        return blocks

    # Case 1: PASS with network-level memory (delta_rec >= 0.05 on 4/5 wirings at 100 ms).
    on_pass_net = {
        0: [0.80, 0.82, 0.79, 0.81, 0.80],
        50: [0.60, 0.62, 0.59, 0.61, 0.60],
        100: [0.42, 0.44, 0.41, 0.43, 0.40],
        300: [0.14, 0.12, 0.13, 0.11, 0.13],
        1000: [0.12, 0.13, 0.12, 0.13, 0.12],
    }
    off_low_4of5 = {
        0: [0.20, 0.21, 0.19, 0.20, 0.20],
        50: [0.15, 0.14, 0.13, 0.15, 0.14],
        # 4 wirings have delta_rec >= 0.05; wiring 4 has delta_rec = 0.02.
        100: [0.14, 0.15, 0.13, 0.14, 0.38],
        300: [0.13, 0.12, 0.12, 0.13, 0.12],
        1000: [0.12, 0.13, 0.12, 0.12, 0.13],
    }
    summary1 = summarize_memory_blocks(_build_curve(on_pass_net, off_low_4of5), CONFIG)
    v1 = evaluate_gate3b_verdict(summary1, CONFIG)
    assert v1["decision"] == "pass"
    assert v1["passed"] is True
    assert v1["round3c_allowed"] is True
    assert v1["round3c_started"] is False
    assert v1["passing_delays_ms"] == [100]
    assert v1["network_level_memory"] is True
    assert v1["memory_attribution"] == "network_level_memory"
    assert v1["shuffled_control_ok"] is True

    # Case 2: PASS but only 3/5 wirings clear delta_rec >= 0.05 -> single-cell slow dynamics.
    off_only_3of5 = copy.deepcopy(off_low_4of5)
    off_only_3of5[100] = [0.14, 0.15, 0.13, 0.40, 0.38]  # deltas: 0.28, 0.29, 0.28, 0.03, 0.02
    summary2 = summarize_memory_blocks(_build_curve(on_pass_net, off_only_3of5), CONFIG)
    v2 = evaluate_gate3b_verdict(summary2, CONFIG)
    assert v2["decision"] == "pass"
    assert v2["round3c_allowed"] is True
    assert v2["network_level_memory"] is False
    assert v2["memory_attribution"] == "single_cell_slow_dynamics"

    # Case 3: FAIL — decays to chance by 100 ms (even though 0 ms and 50 ms are above chance).
    on_fail = copy.deepcopy(on_pass_net)
    on_fail[100] = [0.13, 0.12, 0.14, 0.12, 0.13]
    summary3 = summarize_memory_blocks(_build_curve(on_fail, off_low_4of5), CONFIG)
    v3 = evaluate_gate3b_verdict(summary3, CONFIG)
    assert v3["decision"] == "fail"
    assert v3["passed"] is False
    assert v3["round3c_allowed"] is False
    assert v3["network_level_memory"] is False
    assert v3["memory_attribution"] == "none"
    assert REAL_CELL_NOTE in v3["real_cell_note"]

    # Case 4: FAIL when shuffled-label control drifts outside 0.125 +/- 0.03.
    summary4 = summarize_memory_blocks(
        _build_curve(on_pass_net, off_low_4of5, shuf_val=0.20), CONFIG
    )
    v4 = evaluate_gate3b_verdict(summary4, CONFIG)
    assert v4["decision"] == "fail"
    assert v4["shuffled_control_ok"] is False
    assert v4["round3c_allowed"] is False

    # Verify GATE3B.md renders clearly with equal-prominence matched_random and real-cell note.
    fake_report = {
        "git_commit": "abc123",
        "protocol": {
            "n_photos": 8,
            "delays_ms": delays,
            "response_steps": 100,
            "n_bins": 5,
            "record_mode": "response",
            "wiring_seeds": wirings,
            "n_train_repeats": 40,
            "n_test_repeats": 20,
            "alpha_grid": [0.1, 1.0, 10.0],
            "n_permutations": 200,
        },
        "selected_photos": select_memory_photos(
            _synthetic_image_records(200),
            photo_indices=CONFIG["round3_memory"]["photo_indices"],
            n_photos=8,
        )[1],
        "stimulus_drive": {
            "photo": {"pulse_mean": 0.5, "pulse_std": 0.2, "pulse_min": 0.0, "pulse_max": 1.0, "baseline_both_firing_rate": 2.01},
            "matched_random": {"pulse_mean": 0.5, "pulse_std": 0.2, "pulse_min": 0.0, "pulse_max": 1.0, "baseline_both_firing_rate": 2.00},
        },
        "summary": summary3,
        "verdict": v3,
    }
    md = render_gate3b_markdown(fake_report)
    assert "FAIL" in md
    assert "round3c_allowed" in md
    assert "Matched-Strength Random Patterns" in md
    assert "does not cancel future real-cell experiments" in md


def test_simulate_memory_trials_rejects_non_response_record_mode():
    cfg = copy.deepcopy(CONFIG)
    cfg["dish"]["record_mode"] = "both"
    pulses = np.full((8, 8, 8), 0.5, dtype=np.float32)
    pads = np.asarray(cfg["stimulus"]["stim_pad_indices"], dtype=np.int64)
    with pytest.raises(ValueError, match="record_mode='response'"):
        simulate_memory_trials(pulses, cfg, pads, n_repeats=2, device="cpu")
