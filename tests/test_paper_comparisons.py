"""Paper comparison metrics. Synthetic arrays only; no stand-in datasets."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.kagan_pong import (
    PongGame,
    paddle_step,
    play_session,
    run_kagan_comparison,
    sensory_rates,
)
from src.network import build_network
from src.paper_comparisons import (
    copy_first_mask_baseline,
    fit_mask_readout,
    fit_pixel_reconstructor,
    guard_no_standins,
    local_data_status,
    maps_as_4d,
    predict_masks,
    reconstruct_images,
    score_davis_readout_sequence,
    score_davis_sequence,
    score_gifford,
    score_li,
    score_song,
    simulate_condition_spikes,
)
from src.paper_metrics import (
    boundary_f_measure,
    encoding_correlation_over_time,
    jaccard_index,
    nway_topk_accuracy,
    pairwise_decoding_accuracy,
    pixcorr,
    ssim_image,
    zero_shot_identification,
)


CONFIG = load_config(ROOT / "configs" / "paper_comparisons.yaml")


def test_config_stays_local_and_on_things_eeg2():
    guard_no_standins(CONFIG)
    assert CONFIG["dataset"]["name"] == "things-eeg2"
    assert CONFIG["paper_comparisons"]["download"] is False
    assert CONFIG["paper_comparisons"]["launch_modal"] is False
    assert CONFIG["paper_comparisons"]["run_dish"] is True
    assert CONFIG["dish"]["n_pads"] == 64
    source = (ROOT / "scripts" / "run_paper_comparisons.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered
    assert "download_data" not in lowered
    assert "run_modal" not in lowered
    assert "simulate_condition_spikes" in source
    assert "connections_off" in source
    assert "scale_1.00" in source
    assert "fit_mask_readout" in source
    assert "copy_first_mask" in source


def test_local_status_does_not_download():
    status = local_data_status(CONFIG)
    assert status["download"] is False
    assert status["launch_modal"] is False
    assert "things_eeg2_ready" in status
    assert "davis_ready" in status


def test_gifford_encoding_is_perfect_when_prediction_matches():
    rng = np.random.default_rng(0)
    actual = rng.normal(size=(12, 3, 5))
    scores = encoding_correlation_over_time(actual, actual)
    assert scores.shape == (5,)
    assert np.allclose(scores, 1.0)


def test_pairwise_and_zero_shot_recover_identity():
    rng = np.random.default_rng(1)
    recorded = rng.normal(size=(6, 8))
    predicted = recorded + 0.01 * rng.normal(size=recorded.shape)
    pairwise = pairwise_decoding_accuracy(recorded, predicted, max_pairs=0, seed=0)
    identified = zero_shot_identification(recorded, predicted)
    assert pairwise > 0.8
    assert identified == 1.0


def test_song_topk_and_chance():
    gallery = np.eye(5, dtype=np.float64)
    scores = nway_topk_accuracy(gallery, gallery, ks=(1, 5))
    assert scores["top1"] == 1.0
    assert scores["top5"] == 1.0
    assert scores["chance_top1"] == pytest.approx(0.2)


def test_pixcorr_and_ssim_are_one_for_identical_images():
    image = np.linspace(0.0, 1.0, 64, dtype=np.float64).reshape(8, 8)
    assert pixcorr(image, image) == pytest.approx(1.0)
    assert ssim_image(image, image) == pytest.approx(1.0, abs=1e-6)


def test_davis_j_and_f_are_one_for_identical_masks():
    mask = np.zeros((16, 16), dtype=bool)
    mask[4:12, 4:12] = True
    assert jaccard_index(mask, mask) == 1.0
    assert boundary_f_measure(mask, mask) == 1.0
    shifted = np.zeros_like(mask)
    shifted[5:13, 5:13] = True
    assert jaccard_index(mask, shifted) < 1.0


def test_copy_first_mask_uses_given_first_frame():
    masks = []
    for offset in range(3):
        mask = np.zeros((12, 12), dtype=bool)
        mask[2 + offset : 6 + offset, 2:6] = True
        masks.append(mask)
    pred = copy_first_mask_baseline(masks)
    scores = score_davis_sequence(masks, pred)
    assert scores["n_frames"] == 2
    assert 0.0 <= scores["J_and_F"] <= 1.0


def test_train_only_readouts_fit_training_rows():
    rng = np.random.default_rng(2)
    train_x = rng.normal(size=(20, 6))
    test_x = rng.normal(size=(5, 6))
    times = np.linspace(0.0, 0.99, 10)
    train_eeg = rng.normal(size=(20, 2, 3, 10))
    test_eeg = rng.normal(size=(5, 2, 3, 10))
    gifford = score_gifford(train_x, train_eeg, test_x, test_eeg, times, CONFIG)
    assert gifford["fit_split"] == "train"
    gallery_train = rng.normal(size=(20, 4))
    gallery_test = rng.normal(size=(5, 4))
    song = score_song(train_x, gallery_train, test_x, gallery_test, CONFIG)
    assert song["fit_split"] == "train"
    assert song["n_way"] == 5
    train_images = rng.random(size=(20, 8, 8))
    test_images = rng.random(size=(5, 8, 8))
    li = score_li(train_x, train_images, test_x, test_images, CONFIG)
    assert li["fit_split"] == "train"
    bundle = fit_pixel_reconstructor(train_x, train_images, CONFIG)
    reconstructed = reconstruct_images(bundle, test_x)
    assert reconstructed.shape == test_images.shape
    masks = (rng.random(size=(20, 4, 4)) > 0.5).astype(np.float64)
    readout = fit_mask_readout(train_x, masks, CONFIG)
    predicted = predict_masks(readout, test_x)
    assert predicted.shape == (5, 4, 4)
    assert readout["fit_split"] == "train"


def test_gifford_and_song_and_li_and_davis_entry_points_exist():
    from src import paper_comparisons

    assert hasattr(paper_comparisons, "score_gifford")
    assert hasattr(paper_comparisons, "score_song")
    assert hasattr(paper_comparisons, "score_li")
    assert hasattr(paper_comparisons, "score_davis_copy_baseline")


def _short_pong_config():
    config = load_config(ROOT / "configs" / "paper_comparisons.yaml")
    config["kagan_pong"] = dict(config["kagan_pong"])
    config["kagan_pong"]["session_steps"] = 24
    config["kagan_pong"]["t1_steps"] = 8
    config["kagan_pong"]["dish_steps_per_tick"] = 2
    config["kagan_pong"]["feedback_steps"] = 1
    config["dish"] = dict(config["dish"])
    config["dish"]["membrane_noise"] = False
    return config


def test_kagan_config_is_simulated_only():
    assert CONFIG["kagan_pong"]["living_cells"] is False
    assert CONFIG["kagan_pong"]["sensory_pads"] == [0, 1, 2, 3, 4, 5, 6, 7]
    source = (ROOT / "scripts" / "run_paper_comparisons.py").read_text(encoding="utf-8")
    assert "run_kagan_comparison" in source
    assert "needs_new_protocol" not in source


def test_sensory_rates_use_eight_pads():
    rates = sensory_rates(0.5, 0.0, 64, [0, 1, 2, 3, 4, 5, 6, 7])
    assert rates.shape == (64,)
    assert rates[0] > rates[7]
    assert np.all(rates[8:] == 0)


def test_paddle_follows_motor_majority():
    assert paddle_step(0.5, 4, 1, 0.1) > 0.5
    assert paddle_step(0.5, 1, 4, 0.1) < 0.5


def test_closed_loop_stepper_returns_spikes():
    dish = build_network(CONFIG)
    dish.begin_session(1)
    spikes = dish.step_pads(np.zeros((1, 64), dtype=np.float32))
    assert spikes.shape == (1, CONFIG["dish"]["grid_rows"] * CONFIG["dish"]["grid_cols"])


def test_pong_hit_and_miss_change_rally_state():
    game = PongGame(CONFIG, seed=0)
    game.ball_x = 0.09
    game.ball_y = 0.5
    game.paddle_y = 0.5
    game.vel_x = -0.05
    assert game.advance_ball() == "hit"
    game.ball_x = 0.09
    game.ball_y = 0.0
    game.paddle_y = 0.9
    game.vel_x = -0.05
    game.hits = 0
    assert game.advance_ball() == "miss"


def test_kagan_comparison_scores_rally_length_against_random():
    config = _short_pong_config()
    result = run_kagan_comparison(config)
    assert result["status"] == "scored_simulated_pong"
    assert result["living_cells"] is False
    assert result["dataset"] is None
    for key in ("scale_1.00", "connections_off", "random_paddle"):
        assert "mean_rally_length" in result[key]
        assert result[key]["session_steps"] == 24
    random_session = play_session(
        config, controller="random", recurrent=False, seed=0
    )
    assert random_session["controller"] == "random"
    assert random_session["living_cells"] is False


def test_maps_as_4d_accepts_cached_site_maps():
    maps = np.zeros((3, 8, 384), dtype=np.float32)
    shaped = maps_as_4d(maps, CONFIG)
    assert shaped.shape == (3, 2, 4, 384)


def test_simulate_condition_spikes_returns_flat_features():
    rng = np.random.default_rng(0)
    pulses = rng.uniform(0.0, 1.0, size=(4, 8, 8)).astype(np.float32)
    off, off_fire = simulate_condition_spikes(CONFIG, pulses, "connections_off")
    on, on_fire = simulate_condition_spikes(CONFIG, pulses, "scale_1.00")
    n_neurons = CONFIG["dish"]["grid_rows"] * CONFIG["dish"]["grid_cols"]
    assert off.shape[0] == 4
    assert on.shape[0] == 4
    assert off.shape[1] % n_neurons == 0
    assert off_fire >= 0.0
    assert on_fire >= 0.0
    gifford_x = off
    assert gifford_x.ndim == 2


def test_davis_readout_keeps_given_first_frame():
    masks = []
    for offset in range(3):
        mask = np.zeros((8, 8), dtype=bool)
        mask[1 + offset : 4 + offset, 1:4] = True
        masks.append(mask)
    pred_small = np.zeros((3, 4, 4), dtype=bool)
    scores = score_davis_readout_sequence(masks, pred_small)
    assert scores["n_frames"] == 2
    first = score_davis_sequence(masks, [masks[0], masks[0], masks[0]])
    assert first["n_frames"] == 2
