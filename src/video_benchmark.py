"""Multi-frame video memory and motion tracking on real THINGS-EEG2 photos.

The continuous main comparison streams each clip with membrane voltage,
recovery, and synaptic current carried across video frames. A state-reset
control reinitializes that state at later frame boundaries. Readouts use only
the final video frame's spike window (plus the short post-clip response bins).
PCA, pulse transforms, scalers, and ridge classifiers are fit on training
clips or training photographs only.
"""

from __future__ import annotations

import copy
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from src.checkpoint import CheckpointStore, atomic_write_json, atomic_write_text
from src.data.things_eeg2 import ImageRecord
from src.network import build_network
from src.round3_memory import fit_and_score_ridge_classifier, get_git_commit_hash
from src.spatiotemporal import SitePulseTransform, fit_site_pulse_transform
from src.stimulus import fit_image_transform

DIRECTIONS = ("left", "right", "up", "down")
DIRECTION_DELTAS = {
    "left": (-1, 0),
    "right": (1, 0),
    "up": (0, -1),
    "down": (0, 1),
}
# Four overlapping final centers on a 224 canvas. Each direction ends on every
# quadrant equally often, so a static final frame cannot identify direction.
FINAL_CENTERS = ((88, 88), (136, 88), (88, 136), (136, 136))
QUADRANT_NAMES = ("nw", "ne", "sw", "se")

PADS_8 = (9, 12, 14, 17, 41, 44, 46, 49)


def _vb(config: dict[str, Any]) -> dict[str, Any]:
    return config["video_benchmark"]


def condition_specs(config: dict[str, Any]) -> list[dict[str, Any]]:
    specs = []
    for row in _vb(config)["conditions"]:
        specs.append(
            {
                "name": str(row["name"]),
                "recurrent": bool(row["recurrent"]),
                "recurrent_scale": float(row["recurrent_scale"]),
            }
        )
    return specs


def resolve_git_commit(
    explicit: str | None = None,
    root: Path | str | None = None,
) -> str:
    """Prefer an explicit SHA, then DISH_GIT_COMMIT, then git rev-parse."""
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip()
    env = os.environ.get("DISH_GIT_COMMIT", "").strip()
    if env:
        return env
    return get_git_commit_hash(Path(root) if root is not None else None)


def rerun_settings(config: dict[str, Any]) -> dict[str, Any]:
    vb = _vb(config)
    timing = dict(vb.get("timing_arm") or {})
    fire = dict(vb.get("firing_match") or {})
    return {
        "bridge_conditions": [
            str(name)
            for name in vb.get(
                "bridge_conditions",
                ["connections_off", "scale_0.50", "scale_1.00"],
            )
        ],
        "bridge_gaps_ms": [int(g) for g in vb.get("bridge_gaps_ms", vb["gaps_ms"])],
        "mid_scale_gaps_ms": [int(g) for g in vb.get("mid_scale_gaps_ms", [0])],
        "reset_conditions": [
            str(name) for name in vb.get("reset_conditions", ["connections_off", "scale_0.50"])
        ],
        "reset_task_a_gaps_ms": [int(g) for g in vb.get("reset_task_a_gaps_ms", [0])],
        "timing_arm": {
            "enabled": bool(timing.get("enabled", True)),
            "frame_steps": int(timing.get("frame_steps", 10)),
            "tau_syn": float(timing.get("tau_syn", 20.0)),
            "gaps_ms": [int(g) for g in timing.get("gaps_ms", [0])],
        },
        "firing_match": {
            "enabled": bool(fire.get("enabled", True)),
            "source_condition": str(fire.get("source_condition", "scale_1.00")),
            "name": str(fire.get("name", "scale_1.00_firematch")),
            "tolerance": float(fire.get("tolerance", 0.15)),
            "calibration_clips": int(fire.get("calibration_clips", 32)),
            "max_iters": int(fire.get("max_iters", 8)),
            "amp_min": float(fire.get("amp_min", 4.0)),
        },
    }


def reset_condition_name(base_name: str) -> str:
    return f"reset_{base_name}"


def group_photos_by_concept(
    train_images: list[ImageRecord],
) -> dict[str, list[ImageRecord]]:
    grouped: dict[str, list[ImageRecord]] = {}
    for rec in train_images:
        grouped.setdefault(str(rec.concept), []).append(rec)
    for concept, rows in grouped.items():
        grouped[concept] = sorted(rows, key=lambda r: (r.filename, r.index))
    return grouped


def select_panel_concepts(
    train_images: list[ImageRecord],
    n_concepts: int = 10,
    photos_per_concept: int = 10,
) -> list[str]:
    grouped = group_photos_by_concept(train_images)
    eligible = sorted(
        concept
        for concept, rows in grouped.items()
        if len(rows) >= int(photos_per_concept)
    )
    if len(eligible) < int(n_concepts):
        raise ValueError(
            f"Need {n_concepts} concepts with >= {photos_per_concept} photos, "
            f"got {len(eligible)}"
        )
    n_total = len(eligible)
    indices = [int(i * n_total // n_concepts) for i in range(int(n_concepts))]
    selected = [eligible[i] for i in indices]
    if len(set(selected)) != len(selected):
        raise RuntimeError(f"Panel concept selection collided: {selected}")
    return selected


def split_panel_photos(
    train_images: list[ImageRecord],
    concepts: list[str],
    n_train: int = 7,
    n_test: int = 3,
) -> dict[str, Any]:
    grouped = group_photos_by_concept(train_images)
    train_photos: list[ImageRecord] = []
    test_photos: list[ImageRecord] = []
    per_concept: dict[str, dict[str, list[str]]] = {}
    for concept in concepts:
        rows = grouped.get(concept)
        if rows is None or len(rows) < n_train + n_test:
            raise ValueError(
                f"Concept {concept!r} needs {n_train + n_test} photos, "
                f"got {0 if rows is None else len(rows)}"
            )
        chosen = rows[: n_train + n_test]
        train_rows = chosen[:n_train]
        test_rows = chosen[n_train : n_train + n_test]
        train_photos.extend(train_rows)
        test_photos.extend(test_rows)
        per_concept[concept] = {
            "train": [r.image_id for r in train_rows],
            "test": [r.image_id for r in test_rows],
        }
    train_ids = {r.image_id for r in train_photos}
    test_ids = {r.image_id for r in test_photos}
    overlap = train_ids & test_ids
    if overlap:
        raise RuntimeError(f"Train/test photo overlap: {sorted(overlap)}")
    return {
        "concepts": list(concepts),
        "train_photos": train_photos,
        "test_photos": test_photos,
        "per_concept": per_concept,
        "train_ids": sorted(train_ids),
        "test_ids": sorted(test_ids),
    }


def assert_no_photo_leakage(
    train_ids: list[str] | set[str],
    test_ids: list[str] | set[str],
    train_clip_ids: list[list[str]] | None = None,
    test_clip_ids: list[list[str]] | None = None,
) -> None:
    train_set = set(train_ids)
    test_set = set(test_ids)
    overlap = train_set & test_set
    if overlap:
        raise AssertionError(f"Train/test photo overlap: {sorted(overlap)}")
    if train_clip_ids is not None:
        leaked = sorted({pid for clip in train_clip_ids for pid in clip if pid in test_set})
        if leaked:
            raise AssertionError(f"Training clips used test photos: {leaked}")
        unknown = sorted({pid for clip in train_clip_ids for pid in clip if pid not in train_set})
        if unknown:
            raise AssertionError(f"Training clips used photos outside the train split: {unknown}")
    if test_clip_ids is not None:
        leaked = sorted({pid for clip in test_clip_ids for pid in clip if pid in train_set})
        if leaked:
            raise AssertionError(f"Test clips used train photos: {leaked}")
        unknown = sorted({pid for clip in test_clip_ids for pid in clip if pid not in test_set})
        if unknown:
            raise AssertionError(f"Test clips used photos outside the test split: {unknown}")


def _photos_by_concept(photos: list[ImageRecord]) -> dict[str, list[ImageRecord]]:
    grouped: dict[str, list[ImageRecord]] = {}
    for rec in photos:
        grouped.setdefault(str(rec.concept), []).append(rec)
    return grouped


def build_memory_sequences(
    photos: list[ImageRecord],
    concepts: list[str],
    n_sequences: int,
    n_frames: int,
    seed: int,
) -> list[dict[str, Any]]:
    grouped = _photos_by_concept(photos)
    for concept in concepts:
        if concept not in grouped or not grouped[concept]:
            raise ValueError(f"No photos for concept {concept!r}")
    rng = np.random.default_rng(int(seed))
    concept_index = {name: i for i, name in enumerate(concepts)}
    sequences: list[dict[str, Any]] = []
    for seq_i in range(int(n_sequences)):
        frames: list[ImageRecord] = []
        used: set[str] = set()
        labels: list[int] = []
        for _frame in range(int(n_frames)):
            concept = concepts[int(rng.integers(0, len(concepts)))]
            choices = [rec for rec in grouped[concept] if rec.image_id not in used]
            if not choices:
                choices = list(grouped[concept])
            rec = choices[int(rng.integers(0, len(choices)))]
            frames.append(rec)
            used.add(rec.image_id)
            labels.append(int(concept_index[concept]))
        sequences.append(
            {
                "seq_index": seq_i,
                "image_ids": [rec.image_id for rec in frames],
                "concepts": [rec.concept for rec in frames],
                "paths": [str(rec.path) for rec in frames],
                "labels": labels,
                "label_t": labels[-1],
                "label_t1": labels[-2] if n_frames >= 2 else labels[-1],
                "label_t2": labels[-3] if n_frames >= 3 else labels[0],
            }
        )
    return sequences


def motion_start_center(
    final_center: tuple[int, int],
    direction: str,
    n_frames: int,
    step_px: int,
) -> tuple[int, int]:
    dx, dy = DIRECTION_DELTAS[direction]
    travel = int(step_px) * (int(n_frames) - 1)
    return (int(final_center[0] - dx * travel), int(final_center[1] - dy * travel))


def motion_frame_center(
    final_center: tuple[int, int],
    direction: str,
    frame_index: int,
    n_frames: int,
    step_px: int,
) -> tuple[int, int]:
    dx, dy = DIRECTION_DELTAS[direction]
    remaining = int(n_frames) - 1 - int(frame_index)
    return (
        int(final_center[0] - dx * int(step_px) * remaining),
        int(final_center[1] - dy * int(step_px) * remaining),
    )


def paste_object_on_canvas(
    photo: Image.Image,
    center: tuple[int, int],
    canvas_size: int,
    object_size: int,
    canvas_rgb: tuple[int, int, int],
) -> Image.Image:
    canvas = Image.new("RGB", (int(canvas_size), int(canvas_size)), tuple(canvas_rgb))
    obj = photo.convert("RGB").resize((int(object_size), int(object_size)), Image.Resampling.BICUBIC)
    left = int(center[0] - object_size // 2)
    top = int(center[1] - object_size // 2)
    canvas.paste(obj, (left, top))
    return canvas


def render_motion_clip_frames(
    photo: Image.Image,
    direction: str,
    final_center: tuple[int, int],
    *,
    n_frames: int,
    canvas_size: int,
    object_size: int,
    step_px: int,
    canvas_rgb: tuple[int, int, int],
) -> list[Image.Image]:
    frames = []
    for frame_i in range(int(n_frames)):
        center = motion_frame_center(final_center, direction, frame_i, n_frames, step_px)
        frames.append(
            paste_object_on_canvas(photo, center, canvas_size, object_size, canvas_rgb)
        )
    return frames


def build_motion_clips(
    photos: list[ImageRecord],
    concepts: list[str],
    n_clips: int,
    seed: int,
) -> list[dict[str, Any]]:
    combo_count = len(DIRECTIONS) * len(FINAL_CENTERS)
    if int(n_clips) % combo_count != 0:
        raise ValueError(
            f"n_clips must be divisible by {combo_count} so direction and final "
            f"quadrant stay balanced, got {n_clips}"
        )
    grouped = _photos_by_concept(photos)
    rng = np.random.default_rng(int(seed))
    concept_index = {name: i for i, name in enumerate(concepts)}
    combos = [
        (direction, quad)
        for direction in DIRECTIONS
        for quad in range(len(FINAL_CENTERS))
    ]
    n_repeats = int(n_clips) // len(combos)
    clips: list[dict[str, Any]] = []
    photo_cycle = list(photos)
    rng.shuffle(photo_cycle)
    cursor = 0
    for _rep in range(n_repeats):
        for direction, quad in combos:
            rec = photo_cycle[cursor % len(photo_cycle)]
            cursor += 1
            clips.append(
                {
                    "clip_index": len(clips),
                    "image_id": rec.image_id,
                    "concept": rec.concept,
                    "path": str(rec.path),
                    "direction": direction,
                    "direction_index": int(DIRECTIONS.index(direction)),
                    "quadrant": int(quad),
                    "quadrant_name": QUADRANT_NAMES[quad],
                    "final_center": list(FINAL_CENTERS[quad]),
                    "identity": int(concept_index[rec.concept]),
                }
            )
    return clips


def final_frame_direction_balance(clips: list[dict[str, Any]]) -> dict[str, Any]:
    """Count directions inside each final quadrant. Static frames see only quadrant."""
    counts = {
        QUADRANT_NAMES[q]: {direction: 0 for direction in DIRECTIONS}
        for q in range(len(FINAL_CENTERS))
    }
    for clip in clips:
        counts[str(clip["quadrant_name"])][str(clip["direction"])] += 1
    balanced = True
    for quad_counts in counts.values():
        values = list(quad_counts.values())
        if len(set(values)) != 1 or values[0] == 0:
            balanced = False
    direction_totals = {direction: 0 for direction in DIRECTIONS}
    for clip in clips:
        direction_totals[str(clip["direction"])] += 1
    return {
        "per_quadrant": counts,
        "direction_totals": direction_totals,
        "balanced": bool(balanced and len(set(direction_totals.values())) == 1),
        "chance_from_final_frame": 0.25,
    }


def maps_to_video_pulses(
    frame_maps: np.ndarray,
    pulse_transform: SitePulseTransform,
    n_clips: int,
    n_video_frames: int,
) -> np.ndarray:
    pulses = pulse_transform.transform(frame_maps)
    n_pulse_frames = int(pulses.shape[1])
    n_sites = int(pulses.shape[2])
    return pulses.reshape(n_clips, n_video_frames, n_pulse_frames, n_sites).astype(np.float32)


def features_to_video_pulses(
    frame_features: np.ndarray,
    transform,
    n_clips: int,
    n_video_frames: int,
    n_pulse_frames: int,
    n_sites: int,
) -> np.ndarray:
    flat = transform.transform(frame_features)
    expected = n_pulse_frames * n_sites
    if flat.shape[1] != expected:
        raise ValueError(f"pixel_pca pulse width {flat.shape[1]} != {expected}")
    pulses = flat.reshape(-1, n_pulse_frames, n_sites)
    return pulses.reshape(n_clips, n_video_frames, n_pulse_frames, n_sites).astype(np.float32)


def dish_config_for_condition(
    config: dict[str, Any],
    condition: dict[str, Any],
    wiring_seed: int,
    noise_seed: int,
    *,
    tau_syn: float | None = None,
    frame_steps: int | None = None,
    pulse_amplitude: float | None = None,
) -> dict[str, Any]:
    cfg = copy.deepcopy(config)
    cfg["seed"] = int(wiring_seed)
    cfg["noise_seed"] = int(noise_seed)
    cfg["dish"]["recurrent"] = bool(condition["recurrent"])
    cfg["dish"]["recurrent_scale"] = float(condition["recurrent_scale"])
    if tau_syn is not None:
        cfg["dish"]["tau_syn"] = float(tau_syn)
    if frame_steps is not None:
        cfg["dish"]["frame_steps"] = int(frame_steps)
    if pulse_amplitude is not None:
        cfg["dish"]["pulse_amplitude"] = float(pulse_amplitude)
    return cfg


def simulate_continuous_clips(
    video_pulses: np.ndarray,
    config: dict[str, Any],
    condition: dict[str, Any],
    wiring_seed: int,
    noise_seed: int,
    gap_ms: int,
    device: str = "auto",
    *,
    reset_between_frames: bool = False,
    frame_steps: int | None = None,
    tau_syn: float | None = None,
    pulse_amplitude: float | None = None,
) -> tuple[np.ndarray, float]:
    """Simulate clips and return final-frame spikes.

    The default path keeps dish state continuous across video frames.
    reset_between_frames reinitializes v, u, i_syn, and spikes at each
    later video-frame boundary.
    """
    arr = np.asarray(video_pulses, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"Expected (n, video_frames, pulse_frames, sites), got {arr.shape}")
    cfg = dish_config_for_condition(
        config,
        condition,
        wiring_seed,
        noise_seed,
        tau_syn=tau_syn,
        frame_steps=frame_steps,
        pulse_amplitude=pulse_amplitude,
    )
    dish = build_network(cfg)
    dt = float(cfg["dish"]["dt"])
    gap_steps = int(round(float(gap_ms) / dt))
    stim_pad_indices = np.asarray(cfg["stimulus"]["stim_pad_indices"], dtype=np.int64)
    used_frame_steps = int(cfg["dish"]["frame_steps"])
    binned = dish.transform_spatiotemporal_sequence(
        arr,
        batch_size=int(cfg["dish"]["batch_size"]),
        stim_pad_indices=stim_pad_indices,
        warmup_steps=int(cfg["dish"]["warmup_steps"]),
        frame_steps=used_frame_steps,
        gap_steps=gap_steps,
        response_steps=int(cfg["dish"]["response_steps"]),
        n_bins=int(cfg["dish"]["n_bins"]),
        record_final_only=True,
        device=device,
        reset_between_frames=bool(reset_between_frames),
    )
    n_pulse = int(arr.shape[2])
    n_bins = int(cfg["dish"]["n_bins"])
    expected = (arr.shape[0], n_pulse + n_bins, dish.config.n_neurons)
    if binned.shape != expected:
        raise RuntimeError(f"Final-frame spike shape {binned.shape} != {expected}")
    firing = float(binned.mean())
    flat = binned.reshape(binned.shape[0], -1).astype(np.float32)
    return flat, firing


def simulate_reset_clips(
    video_pulses: np.ndarray,
    config: dict[str, Any],
    condition: dict[str, Any],
    wiring_seed: int,
    noise_seed: int,
    gap_ms: int,
    device: str = "auto",
    *,
    frame_steps: int | None = None,
    tau_syn: float | None = None,
    pulse_amplitude: float | None = None,
) -> tuple[np.ndarray, float]:
    """Disjointed-frame control: reset dish state at every video-frame start."""
    return simulate_continuous_clips(
        video_pulses,
        config,
        condition,
        wiring_seed,
        noise_seed,
        gap_ms,
        device=device,
        reset_between_frames=True,
        frame_steps=frame_steps,
        tau_syn=tau_syn,
        pulse_amplitude=pulse_amplitude,
    )


def _pulses_for_gap(task_pulses: dict[int, np.ndarray], gap: int) -> np.ndarray:
    if gap in task_pulses:
        return task_pulses[gap]
    if not task_pulses:
        raise KeyError("Task A pulses are empty")
    return next(iter(task_pulses.values()))


def calibrate_firing_matched_amplitude(
    task_b_train: np.ndarray,
    config: dict[str, Any],
    *,
    device: str = "auto",
) -> dict[str, Any]:
    """Lower scale_1.00 pulse amplitude until Task B fire matches connections_off."""
    settings = rerun_settings(config)["firing_match"]
    conds = {row["name"]: row for row in condition_specs(config)}
    off = conds["connections_off"]
    source = conds[settings["source_condition"]]
    n_cal = min(int(settings["calibration_clips"]), int(task_b_train.shape[0]))
    if n_cal < 1:
        raise ValueError("Firing-match calibration needs at least one training clip")
    clips = np.asarray(task_b_train[:n_cal], dtype=np.float32)
    noise_seed = int(_vb(config)["noise_seed"])
    _, target = simulate_continuous_clips(
        clips, config, off, 0, noise_seed, 0, device=device
    )
    base_amp = float(config["dish"]["pulse_amplitude"])
    lo = float(settings["amp_min"])
    hi = base_amp
    chosen = base_amp
    matched_fire = None
    tolerance = float(settings["tolerance"])
    for _ in range(int(settings["max_iters"])):
        mid = 0.5 * (lo + hi)
        _, fire = simulate_continuous_clips(
            clips,
            config,
            source,
            0,
            noise_seed,
            0,
            device=device,
            pulse_amplitude=mid,
        )
        chosen = float(mid)
        matched_fire = float(fire)
        rel = abs(fire - target) / max(float(target), 1e-6)
        if rel <= tolerance:
            break
        if fire > target:
            hi = mid
        else:
            lo = mid
    rel = (
        abs(float(matched_fire) - float(target)) / max(float(target), 1e-6)
        if matched_fire is not None
        else None
    )
    return {
        "name": settings["name"],
        "source_condition": settings["source_condition"],
        "pulse_amplitude": float(chosen),
        "base_pulse_amplitude": base_amp,
        "target_fire": float(target),
        "calibration_fire": None if matched_fire is None else float(matched_fire),
        "relative_error": None if rel is None else float(rel),
        "tolerance": tolerance,
        "within_tolerance": bool(rel is not None and rel <= tolerance),
        "n_calibration_clips": int(n_cal),
        "fit_split": "train",
    }


def score_readout(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
    alpha_grid: list[float],
    cv_folds: int,
    seed: int,
) -> dict[str, Any]:
    scores = fit_and_score_ridge_classifier(
        X_train,
        y_train,
        X_test,
        y_test,
        alpha_grid=alpha_grid,
        n_classes=n_classes,
        cv_folds=cv_folds,
        seed=seed,
        n_shuffle_repeats=1,
        n_permutations=20,
        permutation_seed=int(seed) + 17,
    )
    return {
        "accuracy": float(scores["accuracy"]),
        "alpha": float(scores["alpha"]),
        "shuffled_accuracy": float(scores["shuffled_accuracy"]),
        "fit_split": "train",
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "n_features": int(X_train.shape[1]),
        "n_classes": int(n_classes),
        "chance": float(1.0 / n_classes),
    }


def no_dish_final_frame_features(video_pulses: np.ndarray) -> np.ndarray:
    """Current-frame no-dish features: last video frame only.

    `video_pulses` is `(n_clips, n_video_frames, n_pulse_frames, n_sites)`.
    Earlier video frames are dropped. This is the published no-dish control.
    """
    arr = np.asarray(video_pulses, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"Expected (n, video_frames, pulse_frames, sites), got {arr.shape}")
    return arr[:, -1, :, :].reshape(arr.shape[0], -1)


def no_dish_last_k_frame_features(video_pulses: np.ndarray, k: int) -> np.ndarray:
    """No-dish features from the last `k` video frames, concatenated.

    If the clip has fewer than `k` video frames, every available frame is used.
    `k=1` matches `no_dish_final_frame_features`.
    """
    arr = np.asarray(video_pulses, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"Expected (n, video_frames, pulse_frames, sites), got {arr.shape}")
    window = int(k)
    if window < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    used = min(window, int(arr.shape[1]))
    return arr[:, -used:, :, :].reshape(arr.shape[0], -1)


def no_dish_leaky_pad_features(
    video_pulses: np.ndarray,
    leak_keep: float = 0.5,
) -> np.ndarray:
    """Simple leaky running average per pad across the clip.

    Pulse frames inside each video frame are averaged per pad. The leak then
    runs across video frames:

        s[0] = x[0]
        s[t] = leak_keep * s[t-1] + (1 - leak_keep) * x[t]

    Features are the leaky state after every video frame, flattened.
    `leak_keep` is the weight kept from the previous video frame.
    """
    arr = np.asarray(video_pulses, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"Expected (n, video_frames, pulse_frames, sites), got {arr.shape}")
    keep = float(leak_keep)
    if not 0.0 <= keep < 1.0:
        raise ValueError(f"leak_keep must be in [0, 1), got {leak_keep}")
    frame_means = arr.mean(axis=2)
    leaky = np.empty_like(frame_means)
    leaky[:, 0, :] = frame_means[:, 0, :]
    for t in range(1, frame_means.shape[1]):
        leaky[:, t, :] = keep * leaky[:, t - 1, :] + (1.0 - keep) * frame_means[:, t, :]
    return leaky.reshape(arr.shape[0], -1)


def no_dish_window_size(n_video_frames: int, k: int) -> int:
    """How many video frames a last-k control actually sees."""
    return min(int(k), int(n_video_frames))


def _mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return mean, std


def summarize_rows(rows: list[dict[str, Any]], metric_keys: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(rows)}
    for key in metric_keys:
        vals = [float(row[key]) for row in rows if key in row]
        mean, std = _mean_std(vals)
        out[key] = mean
        out[f"{key}_std"] = std
    return out


def _fire(row: dict[str, Any] | None) -> float | None:
    if not row:
        return None
    value = row.get("mean_firing")
    return None if value is None else float(value)


def _check(name: str, passed: bool | None, detail: str) -> dict[str, Any]:
    if passed is None:
        status = "incomplete"
    else:
        status = "pass" if passed else "fail"
    return {"name": name, "status": status, "pass": passed, "detail": detail}


def evaluate_rerun_checks(report: dict[str, Any]) -> dict[str, Any]:
    """Apply the approved re-run pass/fail criteria to a completed report."""
    proto = report.get("protocol") or {}
    task_a = report.get("task_a") or {}
    task_a_timing = report.get("task_a_timing") or {}
    task_b = report.get("task_b") or {}
    firematch = report.get("firing_match") or {}
    checks: list[dict[str, Any]] = []

    commit = str(report.get("git_commit") or "")
    checks.append(
        _check(
            "provenance",
            bool(commit) and commit != "unknown",
            f"git commit `{commit or 'missing'}`",
        )
    )

    balance = report.get("task_b_balance") or {}
    no_dish_dir = None
    if "no_dish" in task_b:
        no_dish_dir = float(task_b["no_dish"]["acc_direction"])
    balance_ok = bool(balance.get("balanced")) and (
        no_dish_dir is not None and abs(no_dish_dir - 0.25) <= 0.04
    )
    checks.append(
        _check(
            "task_b_balance",
            None if no_dish_dir is None else balance_ok,
            (
                f"balanced={balance.get('balanced')}, "
                f"no_dish direction={no_dish_dir}"
            ),
        )
    )

    reset_b = task_b.get("reset_connections_off")
    reset_a = (task_a.get("0") or {}).get("reset_connections_off")
    if reset_b is None or reset_a is None:
        checks.append(
            _check(
                "state_reset",
                None,
                "reset_connections_off scores are missing",
            )
        )
        reset_supports_persistence = None
    else:
        reset_dir = float(reset_b["acc_direction"])
        reset_t1 = float(reset_a["acc_t1"])
        reset_supports_persistence = reset_dir <= 0.30 and reset_t1 <= 0.14
        checks.append(
            _check(
                "state_reset",
                reset_supports_persistence,
                (
                    f"reset connections_off Task B direction {reset_dir:.3f} "
                    f"(need ≤ 0.30); Task A gap-0 t-1 {reset_t1:.3f} (need ≤ 0.14)"
                ),
            )
        )

    runaway = []
    for name, row in task_b.items():
        fire = _fire(row)
        if fire is not None and fire > 0.60:
            runaway.append(f"{name} fire {fire:.4f}")
    checks.append(
        _check(
            "runaway",
            len(runaway) == 0,
            "no Task B fire > 0.60" if not runaway else "; ".join(runaway),
        )
    )

    off_b = task_b.get("connections_off")
    full_b = task_b.get("scale_1.00")
    matched_b = task_b.get(str(firematch.get("name", "scale_1.00_firematch")))
    if off_b is None or full_b is None:
        checks.append(_check("scale_1_runaway", None, "scale_1.00 or connections_off missing"))
        scale_1_cleared = None
    else:
        full_fire = _fire(full_b)
        matched_fire = _fire(matched_b)
        matched_id = None if matched_b is None else float(matched_b["acc_identity"])
        off_id = float(off_b["acc_identity"])
        scale_1_cleared = (
            matched_b is not None
            and matched_fire is not None
            and matched_fire <= 0.35
            and matched_id is not None
            and matched_id >= off_id - 0.05
        )
        still_runaway = (full_fire is not None and full_fire > 0.60) and not scale_1_cleared
        checks.append(
            _check(
                "scale_1_runaway",
                not still_runaway,
                (
                    f"scale_1.00 fire {full_fire}; firematch fire {matched_fire}; "
                    f"firematch identity {matched_id}; connections_off identity {off_id:.3f}"
                ),
            )
        )

    direction_winners: list[str] = []
    if off_b is None or reset_b is None:
        checks.append(
            _check("task_b_recurrence", None, "connections_off or reset_connections_off missing")
        )
        recurrence_earned = None
    else:
        off_dir = float(off_b["acc_direction"])
        off_id = float(off_b["acc_identity"])
        reset_dir = float(reset_b["acc_direction"])
        candidate_names = [
            str(cond["name"]) for cond in proto.get("conditions", []) if str(cond["name"]) != "connections_off"
        ]
        match_name = str(firematch.get("name", "scale_1.00_firematch"))
        if match_name in task_b:
            candidate_names.append(match_name)
        for name in candidate_names:
            row = task_b.get(name)
            if row is None:
                continue
            fire = _fire(row)
            if fire is None or fire > 0.60:
                continue
            if float(row["acc_identity"]) < off_id - 0.05:
                continue
            if float(row["acc_direction"]) < off_dir + 0.05:
                continue
            if float(row["acc_direction"]) < reset_dir + 0.05:
                continue
            direction_winners.append(name)
        recurrence_earned = len(direction_winners) > 0
        checks.append(
            _check(
                "task_b_recurrence",
                recurrence_earned,
                (
                    "direction winners: " + ", ".join(direction_winners)
                    if direction_winners
                    else "recurrence did not earn Task B direction"
                ),
            )
        )

    timing_gap = None
    if task_a_timing:
        timing_gap = next(iter(task_a_timing))
    timing_block = task_a_timing.get(str(timing_gap), {}) if timing_gap is not None else {}
    off_timing = timing_block.get("connections_off")
    memory_winners: list[str] = []
    two_back_winners: list[str] = []
    best_t1 = None
    if off_timing is None:
        checks.append(_check("task_a_memory", None, "timing-arm connections_off missing"))
        memory_earned = None
        stop_for_sample_count = None
    else:
        off_t = float(off_timing["acc_t"])
        off_t1 = float(off_timing["acc_t1"])
        candidate_names = [
            str(cond["name"]) for cond in proto.get("conditions", []) if str(cond["name"]) != "connections_off"
        ]
        match_name = str(firematch.get("name", "scale_1.00_firematch"))
        if match_name in timing_block:
            candidate_names.append(match_name)
        t1_values = []
        for name in candidate_names:
            row = timing_block.get(name)
            if row is None:
                continue
            t1_values.append(float(row["acc_t1"]))
            fire = _fire(row)
            if fire is None or fire > 0.60:
                continue
            if abs(float(row["acc_t"]) - off_t) > 0.08:
                continue
            if float(row["acc_t1"]) >= 0.20 and float(row["acc_t1"]) >= off_t1 + 0.04:
                memory_winners.append(name)
            if float(row["acc_t2"]) >= 0.18:
                two_back_winners.append(name)
        best_t1 = max(t1_values) if t1_values else None
        memory_earned = len(memory_winners) > 0
        stop_for_sample_count = best_t1 is not None and best_t1 <= 0.15
        detail = (
            "1-back winners: " + ", ".join(memory_winners)
            if memory_winners
            else "no timing-arm scale earned a 1-back win"
        )
        if two_back_winners:
            detail += "; 2-back winners: " + ", ".join(two_back_winners)
        if stop_for_sample_count:
            detail += (
                f"; best recurrent t-1 {best_t1:.3f} ≤ 0.15, "
                "stop and raise sample count rather than widening the 1.00x sweep"
            )
        checks.append(_check("task_a_memory", memory_earned, detail))

    seconds = float(report.get("seconds") or 0.0)
    cost = float(report.get("gpu_cost_usd") or 0.0)
    checks.append(
        _check(
            "budget",
            seconds <= 1800.0 and cost <= 0.50,
            f"elapsed {seconds:.1f} s, estimated cost ${cost:.4f} (hard stop 30 min / $0.50)",
        )
    )

    return {
        "checks": checks,
        "direction_winners": direction_winners,
        "memory_winners": memory_winners,
        "two_back_winners": two_back_winners,
        "reset_supports_persistence": reset_supports_persistence,
        "recurrence_earned_task_b": recurrence_earned,
        "memory_earned_task_a": memory_earned,
        "stop_for_sample_count": stop_for_sample_count,
        "best_timing_t1": best_t1,
    }


def _append_task_a_table(
    lines: list[str],
    block_by_gap: dict[str, dict[str, Any]],
    gaps: list[int],
) -> None:
    lines.extend(
        [
            "| gap (ms) | condition | t acc | t-1 acc | t-2 acc | fire |",
            "| ---: | --- | --- | --- | --- | ---: |",
        ]
    )
    for gap in gaps:
        block = block_by_gap.get(str(gap), {})
        for name, row in block.items():
            fire = row.get("mean_firing")
            fire_s = f"{fire:.4f}" if fire is not None else "—"
            lines.append(
                f"| {gap} | `{name}` | {row['acc_t']:.3f} ± {row['acc_t_std']:.3f} | "
                f"{row['acc_t1']:.3f} ± {row['acc_t1_std']:.3f} | "
                f"{row['acc_t2']:.3f} ± {row['acc_t2_std']:.3f} | {fire_s} |"
            )


def render_video_benchmark_markdown(report: dict[str, Any]) -> str:
    proto = report["protocol"]
    timing = proto.get("timing_arm") or {}
    firematch = report.get("firing_match") or proto.get("firing_match") or {}
    lines = [
        "# THINGS-EEG2 multi-frame video memory & motion-tracking benchmark",
        "",
        "The continuous main comparison never resets between video frames.",
        "Membrane and synaptic state carry across the clip. A separate",
        "state-reset control reinitializes `v`, `u`, `i_syn`, and spikes at",
        "each later video-frame boundary. Readouts use the final frame's spike",
        "window only.",
        "",
        f"- Status: **{report['status']}**",
        f"- Dataset: `{proto['dataset']}` training photos (`{proto['n_panel_photos']}` panel photos)",
        f"- Panel concepts: `{', '.join(proto['concepts'])}`",
        f"- Photo split: `{proto['n_train_photos_per_concept']}` train / `{proto['n_test_photos_per_concept']}` test per concept (zero overlap)",
        f"- Encoder: `{proto['encoder']}` + `{proto['packaging']}` (`PADS_8`, `amp={proto['pulse_amplitude']}`)",
        f"- Seeds: wirings `{proto['wiring_seeds']}` × noise `{proto['noise_seed']}`",
        f"- Bridge gaps: `{proto.get('bridge_gaps_ms', proto['gaps_ms'])}` ms",
        f"- Git commit: `{report['git_commit']}`",
        f"- Elapsed: `{report['seconds']:.1f} s` | estimated A10 cost `${report['gpu_cost_usd']:.4f}`",
        "",
        "## Condition table",
        "",
        "| condition | recurrent | scale |",
        "| --- | --- | ---: |",
    ]
    for cond in proto["conditions"]:
        lines.append(
            f"| `{cond['name']}` | `{str(cond['recurrent']).lower()}` | {cond['recurrent_scale']:.2f} |"
        )
    lines.extend(
        [
            "| `no_dish` | n/a | n/a |",
            "",
            "## Task A bridge — 160 ms frames, tau_syn = 5 (final-frame readout)",
            "",
            "Chance top-1 is `10%`. `no_dish` sees only the final photo, so `t-1` and `t-2` should sit at chance.",
            "This block keeps the original timing for `connections_off`, `scale_0.50`, and `scale_1.00`.",
            "",
        ]
    )
    _append_task_a_table(
        lines,
        report.get("task_a") or {},
        [int(g) for g in proto.get("bridge_gaps_ms", proto["gaps_ms"])],
    )

    if report.get("task_a_timing"):
        frame_steps = int(timing.get("frame_steps", 10))
        tau_syn = float(timing.get("tau_syn", 20.0))
        video_ms = frame_steps * int(proto.get("n_pulse_frames", 8))
        lines.extend(
            [
                "",
                f"## Task A timing arm — {video_ms} ms frames, tau_syn = {tau_syn:g}",
                "",
                "Shorter video frames and a longer synaptic trace, still with a final-frame-only readout.",
                "",
            ]
        )
        _append_task_a_table(
            lines,
            report["task_a_timing"],
            [int(g) for g in timing.get("gaps_ms", [0])],
        )

    lines.extend(
        [
            "",
            "## Task B — moving-object direction (final-frame readout)",
            "",
            "Chance direction is `25%`. Final positions are balanced across directions, so a static final frame cannot recover motion.",
            "",
            "| condition | direction acc | quadrant acc | identity acc | fire |",
            "| --- | --- | --- | --- | ---: |",
        ]
    )
    for name, row in report["task_b"].items():
        fire = row.get("mean_firing")
        fire_s = f"{fire:.4f}" if fire is not None else "—"
        lines.append(
            f"| `{name}` | {row['acc_direction']:.3f} ± {row['acc_direction_std']:.3f} | "
            f"{row['acc_quadrant']:.3f} ± {row['acc_quadrant_std']:.3f} | "
            f"{row['acc_identity']:.3f} ± {row['acc_identity_std']:.3f} | {fire_s} |"
        )

    balance = report.get("task_b_balance", {})
    lines.extend(
        [
            "",
            "## Task B final-frame balance",
            "",
            f"- Balanced across directions: `{balance.get('balanced')}`",
            f"- Chance from the final frame alone: `{balance.get('chance_from_final_frame', 0.25)}`",
        ]
    )
    if firematch:
        lines.extend(
            [
                "",
                "## Firing-matched scale_1.00",
                "",
                f"- Chosen pulse amplitude: `{firematch.get('pulse_amplitude')}`",
                f"- Base pulse amplitude: `{firematch.get('base_pulse_amplitude', proto.get('pulse_amplitude'))}`",
                f"- Calibration target fire: `{firematch.get('target_fire')}`",
                f"- Calibration fire: `{firematch.get('calibration_fire')}`",
                f"- Within 15% of connections_off: `{firematch.get('within_tolerance')}`",
                f"- Fit split: `{firematch.get('fit_split', 'train')}`",
            ]
        )

    verdict = report.get("checks") or evaluate_rerun_checks(report)
    lines.extend(["", "## Pass/fail checks", ""])
    for row in verdict.get("checks", []):
        lines.append(f"- `{row['name']}`: **{row['status']}** — {row['detail']}")
    if verdict.get("recurrence_earned_task_b") is False:
        lines.append("- Decision: recurrence did not earn Task B direction on this dish.")
    elif verdict.get("direction_winners"):
        lines.append(
            "- Decision: Task B direction win for "
            + ", ".join(f"`{name}`" for name in verdict["direction_winners"])
            + "."
        )
    if verdict.get("memory_earned_task_a") is False:
        lines.append("- Decision: no timing-arm scale earned a Task A 1-back win.")
    elif verdict.get("memory_winners"):
        lines.append(
            "- Decision: Task A 1-back win for "
            + ", ".join(f"`{name}`" for name in verdict["memory_winners"])
            + "."
        )

    lines.extend(
        [
            "",
            "## Protocol notes",
            "",
            "- Photos are real THINGS-EEG2 training images. Digits and other stand-in image sets are not used.",
            "- Official THINGS-EEG2 test concepts have one photo each, so the 10-way panel uses the training split.",
            "- PCA, pulse transforms, scalers, ridge alpha, and classifiers are fit on training clips/photos only.",
            "- The continuous main comparison never resets between frames of a clip.",
            "- Reset controls reinitialize `v = -65`, `u = b * v`, `i_syn = 0`, and the spike buffer at each later video-frame start.",
            "- Firing-match calibration uses Task B training clips only and changes amplitude only for `scale_1.00_firematch`.",
        ]
    )
    return "\n".join(lines) + "\n"


def _checkpoint_adapter(
    store: CheckpointStore,
    on_checkpoint: Callable[..., Any] | None,
) -> Callable[[str, Path], None] | None:
    if on_checkpoint is None:
        return store.on_checkpoint

    def _hook(key: str, path: Path) -> None:
        on_checkpoint({"key": key, "checkpoint_path": str(path)})

    return _hook


def run_video_benchmark_from_pulses(
    config: dict[str, Any],
    *,
    task_a_train: dict[int, np.ndarray],
    task_a_test: dict[int, np.ndarray],
    task_a_train_labels: dict[str, np.ndarray],
    task_a_test_labels: dict[str, np.ndarray],
    task_b_train: np.ndarray,
    task_b_test: np.ndarray,
    task_b_train_labels: dict[str, np.ndarray],
    task_b_test_labels: dict[str, np.ndarray],
    results_dir: Path,
    extra_no_dish: dict[str, dict[str, np.ndarray]] | None = None,
    device: str = "auto",
    on_checkpoint: Callable[..., Any] | None = None,
    git_commit: str | None = None,
    protocol_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    vb = _vb(config)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = results_dir / "checkpoints"
    json_path = results_dir / "video_benchmark.json"
    md_path = results_dir / "VIDEO_BENCHMARK.md"
    commit = resolve_git_commit(git_commit, Path(config.get("_root", ".")))

    conditions = condition_specs(config)
    settings = rerun_settings(config)
    gaps = [int(g) for g in vb["gaps_ms"]]
    wirings = [int(w) for w in vb["wiring_seeds"]]
    noise_seed = int(vb["noise_seed"])
    alpha_grid = [float(a) for a in config["ridge"]["alpha_grid"]]
    cv_folds = int(vb["cv_folds"])
    n_concepts = int(vb["n_concepts"])
    bridge_conditions = [
        name for name in settings["bridge_conditions"] if name in {c["name"] for c in conditions}
    ]
    reset_bases = [
        name for name in settings["reset_conditions"] if name in {c["name"] for c in conditions}
    ]
    fire_settings = settings["firing_match"]
    firematch_name = str(fire_settings["name"])
    timing = settings["timing_arm"]

    firing_match: dict[str, Any] | None = None
    if fire_settings["enabled"] and fire_settings["source_condition"] in {
        c["name"] for c in conditions
    }:
        firing_match = calibrate_firing_matched_amplitude(
            task_b_train, config, device=device
        )

    plan: list[tuple[str, ...]] = []
    for gap in settings["bridge_gaps_ms"]:
        plan.append(("task_a", "bridge", "no_dish", str(gap), "none"))
        if extra_no_dish and "pixel_pca" in extra_no_dish:
            plan.append(("task_a", "bridge", "pixel_pca", str(gap), "none"))
        for name in bridge_conditions:
            for wiring in wirings:
                plan.append(("task_a", "bridge", name, str(gap), str(wiring)))
        if gap in settings["reset_task_a_gaps_ms"]:
            for base in reset_bases:
                for wiring in wirings:
                    plan.append(
                        ("task_a", "bridge", reset_condition_name(base), str(gap), str(wiring))
                    )
    if timing["enabled"]:
        for gap in timing["gaps_ms"]:
            plan.append(("task_a", "timing", "no_dish", str(gap), "none"))
            for cond in conditions:
                for wiring in wirings:
                    plan.append(("task_a", "timing", cond["name"], str(gap), str(wiring)))
            for base in reset_bases:
                for wiring in wirings:
                    plan.append(
                        ("task_a", "timing", reset_condition_name(base), str(gap), str(wiring))
                    )
            if firing_match is not None:
                for wiring in wirings:
                    plan.append(("task_a", "timing", firematch_name, str(gap), str(wiring)))
    plan.append(("task_b", "main", "no_dish", "0", "none"))
    if extra_no_dish and "pixel_pca" in extra_no_dish:
        plan.append(("task_b", "main", "pixel_pca", "0", "none"))
    for cond in conditions:
        for wiring in wirings:
            plan.append(("task_b", "main", cond["name"], "0", str(wiring)))
    for base in reset_bases:
        for wiring in wirings:
            plan.append(("task_b", "main", reset_condition_name(base), "0", str(wiring)))
    if firing_match is not None:
        for wiring in wirings:
            plan.append(("task_b", "main", firematch_name, "0", str(wiring)))

    store = CheckpointStore(
        ckpt_dir,
        progress_path=results_dir / "progress.md",
        title="Video benchmark progress",
        total_units=len(plan),
        on_checkpoint=None,
        metadata={"git_commit": commit},
    )
    hook = _checkpoint_adapter(store, on_checkpoint)
    store.on_checkpoint = hook

    started = time.time()
    task_a_rows: dict[str, dict[str, list[dict[str, Any]]]] = {
        str(gap): {} for gap in settings["bridge_gaps_ms"]
    }
    task_a_timing_rows: dict[str, dict[str, list[dict[str, Any]]]] = {
        str(gap): {} for gap in timing["gaps_ms"]
    }
    task_b_rows: dict[str, list[dict[str, Any]]] = {}

    def _save(key: str, payload: dict[str, Any], summary: str) -> None:
        store.save(key, payload, progress_summary=summary)

    cond_by_name = {c["name"]: c for c in conditions}
    if firing_match is not None:
        source = cond_by_name[fire_settings["source_condition"]]
        cond_by_name[firematch_name] = {
            "name": firematch_name,
            "recurrent": bool(source["recurrent"]),
            "recurrent_scale": float(source["recurrent_scale"]),
            "pulse_amplitude": float(firing_match["pulse_amplitude"]),
        }

    def _sim_kwargs(arm: str, name: str) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "reset_between_frames": name.startswith("reset_"),
        }
        if arm == "timing":
            kwargs["frame_steps"] = int(timing["frame_steps"])
            kwargs["tau_syn"] = float(timing["tau_syn"])
        base = name[len("reset_") :] if name.startswith("reset_") else name
        cond = cond_by_name[base] if name.startswith("reset_") else cond_by_name[name]
        if "pulse_amplitude" in cond:
            kwargs["pulse_amplitude"] = float(cond["pulse_amplitude"])
        return kwargs

    def _base_condition(name: str) -> dict[str, Any]:
        if name.startswith("reset_"):
            return cond_by_name[name[len("reset_") :]]
        return cond_by_name[name]

    for task, arm, name, gap_s, wiring_s in plan:
        key = f"{arm}_{task}_{name}_gap{gap_s}_w{wiring_s}"
        if store.has(key):
            payload = store.load(key)
            store.mark_resumed(key, progress_summary=str(payload.get("summary", "")))
        else:
            if task == "task_a":
                gap = int(gap_s)
                ytr = task_a_train_labels
                yte = task_a_test_labels
                if name in {"no_dish", "pixel_pca"}:
                    source_train = (
                        _pulses_for_gap(extra_no_dish["pixel_pca"]["task_a_train"], gap)
                        if name == "pixel_pca"
                        else _pulses_for_gap(task_a_train, gap)
                    )
                    source_test = (
                        _pulses_for_gap(extra_no_dish["pixel_pca"]["task_a_test"], gap)
                        if name == "pixel_pca"
                        else _pulses_for_gap(task_a_test, gap)
                    )
                    Xtr = no_dish_final_frame_features(source_train)
                    Xte = no_dish_final_frame_features(source_test)
                    firing = None
                else:
                    sim_kwargs = _sim_kwargs(arm, name)
                    Xtr, fire_tr = simulate_continuous_clips(
                        _pulses_for_gap(task_a_train, gap),
                        config,
                        _base_condition(name),
                        int(wiring_s),
                        noise_seed,
                        gap,
                        device=device,
                        **sim_kwargs,
                    )
                    Xte, fire_te = simulate_continuous_clips(
                        _pulses_for_gap(task_a_test, gap),
                        config,
                        _base_condition(name),
                        int(wiring_s),
                        noise_seed + 1_000_000,
                        gap,
                        device=device,
                        **sim_kwargs,
                    )
                    firing = 0.5 * (fire_tr + fire_te)
                seed = int(config["seed"]) + (0 if wiring_s == "none" else int(wiring_s) * 31) + gap
                scored = {
                    "acc_t": score_readout(Xtr, ytr["t"], Xte, yte["t"], n_concepts, alpha_grid, cv_folds, seed),
                    "acc_t1": score_readout(Xtr, ytr["t1"], Xte, yte["t1"], n_concepts, alpha_grid, cv_folds, seed + 1),
                    "acc_t2": score_readout(Xtr, ytr["t2"], Xte, yte["t2"], n_concepts, alpha_grid, cv_folds, seed + 2),
                }
                payload = {
                    "task": "task_a",
                    "arm": arm,
                    "condition": name,
                    "gap_ms": gap,
                    "wiring_seed": None if wiring_s == "none" else int(wiring_s),
                    "acc_t": scored["acc_t"]["accuracy"],
                    "acc_t1": scored["acc_t1"]["accuracy"],
                    "acc_t2": scored["acc_t2"]["accuracy"],
                    "mean_firing": firing,
                    "scores": scored,
                    "summary": (
                        f"t={scored['acc_t']['accuracy']:.3f} "
                        f"t-1={scored['acc_t1']['accuracy']:.3f} "
                        f"t-2={scored['acc_t2']['accuracy']:.3f}"
                    ),
                }
            else:
                ytr = task_b_train_labels
                yte = task_b_test_labels
                if name in {"no_dish", "pixel_pca"}:
                    source_train = (
                        extra_no_dish["pixel_pca"]["task_b_train"]
                        if name == "pixel_pca"
                        else task_b_train
                    )
                    source_test = (
                        extra_no_dish["pixel_pca"]["task_b_test"]
                        if name == "pixel_pca"
                        else task_b_test
                    )
                    Xtr = no_dish_final_frame_features(source_train)
                    Xte = no_dish_final_frame_features(source_test)
                    firing = None
                else:
                    sim_kwargs = _sim_kwargs(arm, name)
                    Xtr, fire_tr = simulate_continuous_clips(
                        task_b_train,
                        config,
                        _base_condition(name),
                        int(wiring_s),
                        noise_seed,
                        0,
                        device=device,
                        **sim_kwargs,
                    )
                    Xte, fire_te = simulate_continuous_clips(
                        task_b_test,
                        config,
                        _base_condition(name),
                        int(wiring_s),
                        noise_seed + 1_000_000,
                        0,
                        device=device,
                        **sim_kwargs,
                    )
                    firing = 0.5 * (fire_tr + fire_te)
                seed = int(config["seed"]) + (0 if wiring_s == "none" else int(wiring_s) * 31)
                scored = {
                    "acc_direction": score_readout(
                        Xtr, ytr["direction"], Xte, yte["direction"], 4, alpha_grid, cv_folds, seed
                    ),
                    "acc_quadrant": score_readout(
                        Xtr, ytr["quadrant"], Xte, yte["quadrant"], 4, alpha_grid, cv_folds, seed + 1
                    ),
                    "acc_identity": score_readout(
                        Xtr, ytr["identity"], Xte, yte["identity"], n_concepts, alpha_grid, cv_folds, seed + 2
                    ),
                }
                payload = {
                    "task": "task_b",
                    "arm": arm,
                    "condition": name,
                    "gap_ms": 0,
                    "wiring_seed": None if wiring_s == "none" else int(wiring_s),
                    "acc_direction": scored["acc_direction"]["accuracy"],
                    "acc_quadrant": scored["acc_quadrant"]["accuracy"],
                    "acc_identity": scored["acc_identity"]["accuracy"],
                    "mean_firing": firing,
                    "scores": scored,
                    "summary": (
                        f"dir={scored['acc_direction']['accuracy']:.3f} "
                        f"quad={scored['acc_quadrant']['accuracy']:.3f} "
                        f"id={scored['acc_identity']['accuracy']:.3f}"
                    ),
                }
            _save(key, payload, payload["summary"])

        if payload["task"] == "task_a" and payload.get("arm") == "timing":
            task_a_timing_rows[str(payload["gap_ms"])].setdefault(payload["condition"], []).append(
                payload
            )
        elif payload["task"] == "task_a":
            task_a_rows[str(payload["gap_ms"])].setdefault(payload["condition"], []).append(payload)
        else:
            task_b_rows.setdefault(payload["condition"], []).append(payload)

        live = {
            "experiment": "video_benchmark",
            "status": "in_progress",
            "completed": len(store._completed_keys),
            "total": len(plan),
            "git_commit": commit,
        }
        atomic_write_json(json_path, live)

    def _summarize_task_a(
        rows_by_gap: dict[str, dict[str, list[dict[str, Any]]]],
        gap_list: list[int],
    ) -> dict[str, dict[str, Any]]:
        summary_by_gap: dict[str, dict[str, Any]] = {}
        for gap in gap_list:
            summary_by_gap[str(gap)] = {}
            for name, rows in rows_by_gap.get(str(gap), {}).items():
                summary = summarize_rows(rows, ["acc_t", "acc_t1", "acc_t2"])
                fires = [float(r["mean_firing"]) for r in rows if r.get("mean_firing") is not None]
                summary["mean_firing"] = float(np.mean(fires)) if fires else None
                summary["n_wirings"] = len(rows)
                summary_by_gap[str(gap)][name] = summary
        return summary_by_gap

    task_a_summary = _summarize_task_a(task_a_rows, settings["bridge_gaps_ms"])
    task_a_timing_summary = (
        _summarize_task_a(task_a_timing_rows, timing["gaps_ms"]) if timing["enabled"] else {}
    )

    task_b_summary: dict[str, Any] = {}
    for name, rows in task_b_rows.items():
        summary = summarize_rows(rows, ["acc_direction", "acc_quadrant", "acc_identity"])
        fires = [float(r["mean_firing"]) for r in rows if r.get("mean_firing") is not None]
        summary["mean_firing"] = float(np.mean(fires)) if fires else None
        summary["n_wirings"] = len(rows)
        task_b_summary[name] = summary

    elapsed = time.time() - started
    protocol = {
        "dataset": str(config["dataset"]["name"]),
        "encoder": str(config["encoder"]["name"]),
        "packaging": "site_pulse_transform",
        "pulse_amplitude": float(config["dish"]["pulse_amplitude"]),
        "pads": list(config["stimulus"]["stim_pad_indices"]),
        "n_concepts": n_concepts,
        "n_train_photos_per_concept": int(vb["n_train_photos_per_concept"]),
        "n_test_photos_per_concept": int(vb["n_test_photos_per_concept"]),
        "n_video_frames": int(vb["n_video_frames"]),
        "n_train_sequences": int(vb["n_train_sequences"]),
        "n_test_sequences": int(vb["n_test_sequences"]),
        "n_train_clips": int(vb["n_train_clips"]),
        "n_test_clips": int(vb["n_test_clips"]),
        "gaps_ms": gaps,
        "bridge_gaps_ms": list(settings["bridge_gaps_ms"]),
        "bridge_conditions": list(bridge_conditions),
        "wiring_seeds": wirings,
        "noise_seed": noise_seed,
        "conditions": conditions,
        "continuous_state": True,
        "reset_between_frames": False,
        "reset_conditions": [reset_condition_name(name) for name in reset_bases],
        "timing_arm": timing,
        "n_pulse_frames": int(config["stimulus"]["n_frames"]),
        "frame_steps": int(config["dish"]["frame_steps"]),
        "tau_syn": float(config["dish"]["tau_syn"]),
        "n_panel_photos": int(vb["n_concepts"])
        * (int(vb["n_train_photos_per_concept"]) + int(vb["n_test_photos_per_concept"])),
        "concepts": list((protocol_extra or {}).get("concepts", [])),
        "firing_match": firing_match,
    }
    if protocol_extra:
        protocol.update(protocol_extra)

    report = {
        "experiment": "video_benchmark",
        "status": "completed",
        "git_commit": commit,
        "protocol": protocol,
        "task_a": task_a_summary,
        "task_a_timing": task_a_timing_summary,
        "task_b": task_b_summary,
        "task_b_balance": (protocol_extra or {}).get("task_b_balance", {}),
        "firing_match": firing_match or {},
        "seconds": float(elapsed),
        "gpu_cost_usd": float(elapsed * float(vb.get("a10_usd_per_sec", 0.000275))),
        "n_blocks": len(plan),
    }
    report["checks"] = evaluate_rerun_checks(report)
    atomic_write_json(json_path, report)
    atomic_write_text(md_path, render_video_benchmark_markdown(report))
    store.finish()
    if on_checkpoint is not None:
        on_checkpoint({"final": True, "json_path": str(json_path), "md_path": str(md_path)})
    return report


def fit_pixel_pca_transform(train_features: np.ndarray, config: dict[str, Any]):
    pca_dim = int(config["stimulus"]["n_sites"]) * int(config["stimulus"]["n_frames"])
    return fit_image_transform(
        train_features,
        pca_dim=pca_dim,
        scale_min=float(config["image_features"]["scale_min"]),
        scale_max=float(config["image_features"]["scale_max"]),
        seed=int(config["seed"]),
    )
