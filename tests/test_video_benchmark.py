"""Video memory benchmark tests. Made-up pulses and photos only; no stand-in datasets."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data.things_eeg2 import ImageRecord
from src.network import build_network
from src.spatiotemporal import fit_site_pulse_transform
from src.video_benchmark import (
    DIRECTIONS,
    FINAL_CENTERS,
    assert_no_photo_leakage,
    build_memory_sequences,
    build_motion_clips,
    condition_specs,
    dish_config_for_condition,
    final_frame_direction_balance,
    maps_to_video_pulses,
    render_motion_clip_frames,
    run_video_benchmark_from_pulses,
    select_panel_concepts,
    simulate_continuous_clips,
    split_panel_photos,
)


CONFIG = load_config(ROOT / "configs" / "video_benchmark.yaml")


def _toy_records(n_concepts: int = 10, photos_per: int = 10) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    index = 0
    for concept_i in range(n_concepts):
        concept = f"{concept_i:05d}_object{concept_i}"
        for photo_i in range(photos_per):
            records.append(
                ImageRecord(
                    image_id=f"train-{index:05d}",
                    concept=concept,
                    category=concept,
                    filename=f"{photo_i:02d}.jpg",
                    path=Path(f"/tmp/{concept}/{photo_i:02d}.jpg"),
                    split="train",
                    index=index,
                )
            )
            index += 1
    return records


def test_config_uses_things_eeg2_and_continuous_pulses():
    assert CONFIG["dataset"]["name"] == "things-eeg2"
    assert CONFIG["encoder"]["hub_name"] == "dinov3_vits16"
    assert CONFIG["encoder"]["feature"] == "mid_patch_tokens"
    assert list(CONFIG["stimulus"]["stim_pad_indices"]) == [9, 12, 14, 17, 41, 44, 46, 49]
    assert float(CONFIG["dish"]["pulse_amplitude"]) == 36.0
    names = [row["name"] for row in condition_specs(CONFIG)]
    assert names == ["connections_off", "scale_0.25", "scale_0.50", "scale_1.00"]
    n_train_clips = int(CONFIG["video_benchmark"]["n_train_clips"])
    n_test_clips = int(CONFIG["video_benchmark"]["n_test_clips"])
    assert n_train_clips == 288
    assert n_test_clips == 128
    assert n_train_clips % 16 == 0
    assert n_test_clips % 16 == 0
    source = (ROOT / "scripts" / "run_video_benchmark.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered
    bench = (ROOT / "src" / "video_benchmark.py").read_text(encoding="utf-8")
    assert "reset_between_frames" in bench
    assert "continuous_state" in bench


def test_panel_split_has_zero_train_test_photo_overlap():
    records = _toy_records()
    concepts = select_panel_concepts(records, n_concepts=10, photos_per_concept=10)
    split = split_panel_photos(records, concepts, n_train=7, n_test=3)
    assert len(split["train_photos"]) == 70
    assert len(split["test_photos"]) == 30
    assert_no_photo_leakage(split["train_ids"], split["test_ids"])
    train_seqs = build_memory_sequences(split["train_photos"], concepts, 32, 4, seed=1)
    test_seqs = build_memory_sequences(split["test_photos"], concepts, 16, 4, seed=2)
    train_clips = build_motion_clips(split["train_photos"], concepts, 32, seed=3)
    test_clips = build_motion_clips(split["test_photos"], concepts, 16, seed=4)
    assert_no_photo_leakage(
        split["train_ids"],
        split["test_ids"],
        train_clip_ids=[seq["image_ids"] for seq in train_seqs]
        + [[clip["image_id"]] for clip in train_clips],
        test_clip_ids=[seq["image_ids"] for seq in test_seqs]
        + [[clip["image_id"]] for clip in test_clips],
    )
    with pytest.raises(AssertionError, match="Training clips used test photos"):
        assert_no_photo_leakage(
            split["train_ids"],
            split["test_ids"],
            train_clip_ids=[[split["test_ids"][0]]],
        )


def test_pulse_transform_fit_count_matches_training_frames_only():
    rng = np.random.default_rng(0)
    train_maps = rng.normal(size=(20, 2, 4, 8)).astype(np.float32)
    test_maps = rng.normal(size=(8, 2, 4, 8)).astype(np.float32)
    transform = fit_site_pulse_transform(train_maps, CONFIG)
    assert transform.fit_split_ == "train"
    assert transform.n_samples_fit_ == 20
    leaked = fit_site_pulse_transform(np.concatenate([train_maps, test_maps], axis=0), CONFIG)
    assert leaked.n_samples_fit_ == 28
    train_pulses = transform.transform(train_maps)
    leaked_pulses = leaked.transform(train_maps)
    assert train_pulses.shape == (20, 8, 8)
    assert not np.allclose(train_pulses, leaked_pulses)


def test_motion_final_frames_are_balanced_across_directions():
    records = _toy_records()
    concepts = select_panel_concepts(records)
    split = split_panel_photos(records, concepts)
    clips = build_motion_clips(split["train_photos"], concepts, n_clips=64, seed=7)
    balance = final_frame_direction_balance(clips)
    assert balance["balanced"] is True
    assert balance["chance_from_final_frame"] == 0.25
    for quad_counts in balance["per_quadrant"].values():
        assert set(quad_counts.values()) == {4}

    train_clips = build_motion_clips(
        split["train_photos"],
        concepts,
        n_clips=int(CONFIG["video_benchmark"]["n_train_clips"]),
        seed=8,
    )
    test_clips = build_motion_clips(
        split["test_photos"],
        concepts,
        n_clips=int(CONFIG["video_benchmark"]["n_test_clips"]),
        seed=9,
    )
    train_balance = final_frame_direction_balance(train_clips)
    test_balance = final_frame_direction_balance(test_clips)
    assert train_balance["balanced"] is True
    assert test_balance["balanced"] is True
    assert set(train_balance["direction_totals"].values()) == {72}
    assert set(test_balance["direction_totals"].values()) == {32}
    with pytest.raises(ValueError, match="divisible by 16"):
        build_motion_clips(split["train_photos"], concepts, n_clips=280, seed=10)
    with pytest.raises(ValueError, match="divisible by 16"):
        build_motion_clips(split["test_photos"], concepts, n_clips=120, seed=11)

    photo = Image.new("RGB", (96, 96), (200, 40, 40))
    finals = []
    for direction in DIRECTIONS:
        frames = render_motion_clip_frames(
            photo,
            direction,
            FINAL_CENTERS[0],
            n_frames=4,
            canvas_size=224,
            object_size=72,
            step_px=18,
            canvas_rgb=(128, 128, 128),
        )
        finals.append(np.asarray(frames[-1]))
        assert not np.array_equal(np.asarray(frames[0]), np.asarray(frames[-1]))
    for other in finals[1:]:
        np.testing.assert_array_equal(finals[0], other)


def test_continuous_sequence_carries_state_across_frames():
    rng = np.random.default_rng(3)
    frame_a = rng.uniform(0.2, 0.9, size=(4, 8, 8)).astype(np.float32)
    frame_b = rng.uniform(0.2, 0.9, size=(4, 8, 8)).astype(np.float32)
    two_frame = np.stack([frame_a, frame_b], axis=1)
    last_only = frame_b[:, None, :, :]
    pads = np.asarray(CONFIG["stimulus"]["stim_pad_indices"], dtype=np.int64)

    dish_cont = build_network(CONFIG)
    dish_reset = build_network(CONFIG)
    continuous = dish_cont.run_spatiotemporal_sequence(
        two_frame,
        pads,
        warmup_steps=int(CONFIG["dish"]["warmup_steps"]),
        frame_steps=int(CONFIG["dish"]["frame_steps"]),
        gap_steps=0,
        response_steps=int(CONFIG["dish"]["response_steps"]),
        n_bins=int(CONFIG["dish"]["n_bins"]),
        record_final_only=True,
        device="cpu",
    )
    reset = dish_reset.run_spatiotemporal_sequence(
        last_only,
        pads,
        warmup_steps=int(CONFIG["dish"]["warmup_steps"]),
        frame_steps=int(CONFIG["dish"]["frame_steps"]),
        gap_steps=0,
        response_steps=int(CONFIG["dish"]["response_steps"]),
        n_bins=int(CONFIG["dish"]["n_bins"]),
        record_final_only=True,
        device="cpu",
    )
    assert continuous.shape == reset.shape
    assert continuous.shape[1] == 8 + 5
    assert not np.allclose(continuous, reset)

    all_bins = dish_cont.run_spatiotemporal_sequence(
        two_frame,
        pads,
        warmup_steps=int(CONFIG["dish"]["warmup_steps"]),
        frame_steps=int(CONFIG["dish"]["frame_steps"]),
        gap_steps=20,
        response_steps=int(CONFIG["dish"]["response_steps"]),
        n_bins=int(CONFIG["dish"]["n_bins"]),
        record_final_only=False,
        device="cpu",
    )
    assert all_bins.shape[1] == 16 + 5


def test_recurrent_scale_changes_weights_without_zeroing_them():
    off = dish_config_for_condition(
        CONFIG, {"name": "connections_off", "recurrent": False, "recurrent_scale": 0.0}, 0, 11
    )
    quarter = dish_config_for_condition(
        CONFIG, {"name": "scale_0.25", "recurrent": True, "recurrent_scale": 0.25}, 0, 11
    )
    full = dish_config_for_condition(
        CONFIG, {"name": "scale_1.00", "recurrent": True, "recurrent_scale": 1.0}, 0, 11
    )
    w_off = build_network(off).W
    w_quarter = build_network(quarter).W
    w_full = build_network(full).W
    assert np.all(w_off == 0)
    np.testing.assert_allclose(w_quarter, w_full * 0.25, rtol=1e-5, atol=1e-6)
    assert np.any(w_full != 0)


def test_end_to_end_synthetic_smoke(tmp_path):
    rng = np.random.default_rng(11)
    n_train, n_test = 40, 20
    n_video, n_pulse, n_sites = 4, 8, 8

    def _pulses(n: int) -> np.ndarray:
        return rng.uniform(0.05, 0.95, size=(n, n_video, n_pulse, n_sites)).astype(np.float32)

    task_a_train = _pulses(n_train)
    task_a_test = _pulses(n_test)
    task_b_train = _pulses(n_train)
    task_b_test = _pulses(n_test)

    def _labels_a(n: int) -> dict[str, np.ndarray]:
        y = np.stack([np.arange(n) % 10 for _ in range(4)], axis=1)
        rng.shuffle(y)
        return {"t": y[:, 3], "t1": y[:, 2], "t2": y[:, 1]}

    def _labels_b(n: int) -> dict[str, np.ndarray]:
        return {
            "direction": np.tile(np.arange(4), n // 4),
            "quadrant": np.repeat(np.arange(4), n // 4),
            "identity": np.arange(n) % 10,
        }

    cfg = dict(CONFIG)
    cfg["video_benchmark"] = dict(CONFIG["video_benchmark"])
    cfg["video_benchmark"]["wiring_seeds"] = [0]
    cfg["video_benchmark"]["gaps_ms"] = [0]
    cfg["video_benchmark"]["include_pixel_pca"] = False
    cfg["video_benchmark"]["n_train_sequences"] = n_train
    cfg["video_benchmark"]["n_test_sequences"] = n_test
    cfg["video_benchmark"]["n_train_clips"] = n_train
    cfg["video_benchmark"]["n_test_clips"] = n_test
    cfg["dish"] = dict(CONFIG["dish"])
    cfg["dish"]["batch_size"] = 20
    cfg["ridge"] = dict(CONFIG["ridge"])
    cfg["ridge"]["alpha_grid"] = [10.0, 100.0, 1000.0]
    cfg["_root"] = str(ROOT)

    commits: list[dict] = []
    report = run_video_benchmark_from_pulses(
        cfg,
        task_a_train={0: task_a_train},
        task_a_test={0: task_a_test},
        task_a_train_labels=_labels_a(n_train),
        task_a_test_labels=_labels_a(n_test),
        task_b_train=task_b_train,
        task_b_test=task_b_test,
        task_b_train_labels=_labels_b(n_train),
        task_b_test_labels=_labels_b(n_test),
        results_dir=tmp_path / "video_benchmark",
        extra_no_dish=None,
        device="cpu",
        on_checkpoint=commits.append,
        git_commit="smoke",
        protocol_extra={"concepts": [f"c{i}" for i in range(10)]},
    )
    assert report["status"] == "completed"
    assert report["protocol"]["continuous_state"] is True
    assert report["protocol"]["reset_between_frames"] is False
    assert (tmp_path / "video_benchmark" / "video_benchmark.json").is_file()
    assert (tmp_path / "video_benchmark" / "VIDEO_BENCHMARK.md").is_file()
    md = (tmp_path / "video_benchmark" / "VIDEO_BENCHMARK.md").read_text(encoding="utf-8")
    assert "never reset between video frames" in md
    assert "no_dish" in report["task_a"]["0"]
    assert "scale_0.25" in report["task_a"]["0"]
    assert "connections_off" in report["task_b"]
    assert commits[-1]["final"] is True

    spikes, firing = simulate_continuous_clips(
        task_a_train[:8],
        cfg,
        {"name": "scale_0.25", "recurrent": True, "recurrent_scale": 0.25},
        wiring_seed=0,
        noise_seed=11,
        gap_ms=0,
        device="cpu",
    )
    assert spikes.shape[0] == 8
    assert firing >= 0.0
    pulses = maps_to_video_pulses(
        rng.normal(size=(8, 2, 4, 384)).astype(np.float32),
        fit_site_pulse_transform(rng.normal(size=(12, 2, 4, 384)).astype(np.float32), CONFIG),
        n_clips=2,
        n_video_frames=4,
    )
    assert pulses.shape == (2, 4, 8, 8)


def test_modal_wrapper_exposes_video_benchmark_action():
    source = (ROOT / "scripts" / "modal_app.py").read_text(encoding="utf-8")
    wrapper = (ROOT / "scripts" / "run_modal.py").read_text(encoding="utf-8")
    assert "def run_video_benchmark()" in source
    assert '_make_checkpoint_committer("video_benchmark")' in source
    assert 'action == "video_benchmark"' in source
    assert "video_benchmark" in wrapper
    assert "results/video_benchmark/VIDEO_BENCHMARK.md" in source
