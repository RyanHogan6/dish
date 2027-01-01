"""Multi-frame video memory and motion tracking on real THINGS-EEG2 photos.

The dish streams each clip continuously. Membrane voltage, recovery, and
synaptic current are never reset between video frames. Readouts use only the
final video frame's spike window (plus the short post-clip response bins).
PCA, pulse transforms, scalers, and ridge classifiers are fit on training
clips or training photographs only.
"""

from __future__ import annotations

import copy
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
) -> dict[str, Any]:
    cfg = copy.deepcopy(config)
    cfg["seed"] = int(wiring_seed)
    cfg["noise_seed"] = int(noise_seed)
    cfg["dish"]["recurrent"] = bool(condition["recurrent"])
    cfg["dish"]["recurrent_scale"] = float(condition["recurrent_scale"])
    return cfg


def simulate_continuous_clips(
    video_pulses: np.ndarray,
    config: dict[str, Any],
    condition: dict[str, Any],
    wiring_seed: int,
    noise_seed: int,
    gap_ms: int,
    device: str = "auto",
) -> tuple[np.ndarray, float]:
    """Simulate clips with continuous dish state and return final-frame spikes."""
    arr = np.asarray(video_pulses, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"Expected (n, video_frames, pulse_frames, sites), got {arr.shape}")
    cfg = dish_config_for_condition(config, condition, wiring_seed, noise_seed)
    dish = build_network(cfg)
    dt = float(cfg["dish"]["dt"])
    gap_steps = int(round(float(gap_ms) / dt))
    stim_pad_indices = np.asarray(cfg["stimulus"]["stim_pad_indices"], dtype=np.int64)
    binned = dish.transform_spatiotemporal_sequence(
        arr,
        batch_size=int(cfg["dish"]["batch_size"]),
        stim_pad_indices=stim_pad_indices,
        warmup_steps=int(cfg["dish"]["warmup_steps"]),
        frame_steps=int(cfg["dish"]["frame_steps"]),
        gap_steps=gap_steps,
        response_steps=int(cfg["dish"]["response_steps"]),
        n_bins=int(cfg["dish"]["n_bins"]),
        record_final_only=True,
        device=device,
    )
    n_pulse = int(arr.shape[2])
    n_bins = int(cfg["dish"]["n_bins"])
    expected = (arr.shape[0], n_pulse + n_bins, dish.config.n_neurons)
    if binned.shape != expected:
        raise RuntimeError(f"Final-frame spike shape {binned.shape} != {expected}")
    firing = float(binned.mean())
    flat = binned.reshape(binned.shape[0], -1).astype(np.float32)
    return flat, firing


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
    arr = np.asarray(video_pulses, dtype=np.float32)
    return arr[:, -1, :, :].reshape(arr.shape[0], -1)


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


def render_video_benchmark_markdown(report: dict[str, Any]) -> str:
    proto = report["protocol"]
    lines = [
        "# THINGS-EEG2 multi-frame video memory & motion-tracking benchmark",
        "",
        "The dish streams every clip continuously. Membrane and synaptic state are",
        "never reset between video frames. Readouts use the final frame's spike",
        "window only.",
        "",
        f"- Status: **{report['status']}**",
        f"- Dataset: `{proto['dataset']}` training photos (`{proto['n_panel_photos']}` panel photos)",
        f"- Panel concepts: `{', '.join(proto['concepts'])}`",
        f"- Photo split: `{proto['n_train_photos_per_concept']}` train / `{proto['n_test_photos_per_concept']}` test per concept (zero overlap)",
        f"- Encoder: `{proto['encoder']}` + `{proto['packaging']}` (`PADS_8`, `amp={proto['pulse_amplitude']}`)",
        f"- Seeds: wirings `{proto['wiring_seeds']}` × noise `{proto['noise_seed']}`",
        f"- Gaps: `{proto['gaps_ms']}` ms",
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
            "## Task A — continuous sequence memory (final-frame readout)",
            "",
            "Chance top-1 is `10%`. `no_dish` sees only the final photo, so `t-1` and `t-2` should sit at chance.",
            "",
            "| gap (ms) | condition | t acc | t-1 acc | t-2 acc | fire |",
            "| ---: | --- | --- | --- | --- | ---: |",
        ]
    )
    for gap in proto["gaps_ms"]:
        block = report["task_a"].get(str(gap), {})
        for name, row in block.items():
            fire = row.get("mean_firing")
            fire_s = f"{fire:.4f}" if fire is not None else "—"
            lines.append(
                f"| {gap} | `{name}` | {row['acc_t']:.3f} ± {row['acc_t_std']:.3f} | "
                f"{row['acc_t1']:.3f} ± {row['acc_t1_std']:.3f} | "
                f"{row['acc_t2']:.3f} ± {row['acc_t2_std']:.3f} | {fire_s} |"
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
            "",
            "## Protocol notes",
            "",
            "- Photos are real THINGS-EEG2 training images. Digits and other stand-in image sets are not used.",
            "- Official THINGS-EEG2 test concepts have one photo each, so the 10-way panel uses the training split.",
            "- PCA, pulse transforms, scalers, ridge alpha, and classifiers are fit on training clips/photos only.",
            "- The dish is never reset between frames of a clip.",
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
    commit = git_commit if git_commit is not None else get_git_commit_hash(Path(config.get("_root", ".")))

    conditions = condition_specs(config)
    gaps = [int(g) for g in vb["gaps_ms"]]
    wirings = [int(w) for w in vb["wiring_seeds"]]
    noise_seed = int(vb["noise_seed"])
    alpha_grid = [float(a) for a in config["ridge"]["alpha_grid"]]
    cv_folds = int(vb["cv_folds"])
    n_concepts = int(vb["n_concepts"])

    plan: list[tuple[str, ...]] = []
    for gap in gaps:
        plan.append(("task_a", "no_dish", str(gap), "none"))
        if extra_no_dish and "pixel_pca" in extra_no_dish:
            plan.append(("task_a", "pixel_pca", str(gap), "none"))
        for cond in conditions:
            for wiring in wirings:
                plan.append(("task_a", cond["name"], str(gap), str(wiring)))
    plan.append(("task_b", "no_dish", "0", "none"))
    if extra_no_dish and "pixel_pca" in extra_no_dish:
        plan.append(("task_b", "pixel_pca", "0", "none"))
    for cond in conditions:
        for wiring in wirings:
            plan.append(("task_b", cond["name"], "0", str(wiring)))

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
        str(gap): {} for gap in gaps
    }
    task_b_rows: dict[str, list[dict[str, Any]]] = {}

    def _save(key: str, payload: dict[str, Any], summary: str) -> None:
        store.save(key, payload, progress_summary=summary)

    cond_by_name = {c["name"]: c for c in conditions}

    for task, name, gap_s, wiring_s in plan:
        key = f"{task}_{name}_gap{gap_s}_w{wiring_s}"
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
                        extra_no_dish["pixel_pca"]["task_a_train"][gap]
                        if name == "pixel_pca"
                        else task_a_train[gap]
                    )
                    source_test = (
                        extra_no_dish["pixel_pca"]["task_a_test"][gap]
                        if name == "pixel_pca"
                        else task_a_test[gap]
                    )
                    Xtr = no_dish_final_frame_features(source_train)
                    Xte = no_dish_final_frame_features(source_test)
                    firing = None
                else:
                    Xtr, fire_tr = simulate_continuous_clips(
                        task_a_train[gap],
                        config,
                        cond_by_name[name],
                        int(wiring_s),
                        noise_seed,
                        gap,
                        device=device,
                    )
                    Xte, fire_te = simulate_continuous_clips(
                        task_a_test[gap],
                        config,
                        cond_by_name[name],
                        int(wiring_s),
                        noise_seed + 1_000_000,
                        gap,
                        device=device,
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
                    Xtr, fire_tr = simulate_continuous_clips(
                        task_b_train,
                        config,
                        cond_by_name[name],
                        int(wiring_s),
                        noise_seed,
                        0,
                        device=device,
                    )
                    Xte, fire_te = simulate_continuous_clips(
                        task_b_test,
                        config,
                        cond_by_name[name],
                        int(wiring_s),
                        noise_seed + 1_000_000,
                        0,
                        device=device,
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

        if payload["task"] == "task_a":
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

    task_a_summary: dict[str, dict[str, Any]] = {}
    for gap in gaps:
        task_a_summary[str(gap)] = {}
        for name, rows in task_a_rows[str(gap)].items():
            summary = summarize_rows(rows, ["acc_t", "acc_t1", "acc_t2"])
            fires = [float(r["mean_firing"]) for r in rows if r.get("mean_firing") is not None]
            summary["mean_firing"] = float(np.mean(fires)) if fires else None
            summary["n_wirings"] = len(rows)
            task_a_summary[str(gap)][name] = summary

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
        "wiring_seeds": wirings,
        "noise_seed": noise_seed,
        "conditions": conditions,
        "continuous_state": True,
        "reset_between_frames": False,
        "n_panel_photos": int(vb["n_concepts"])
        * (int(vb["n_train_photos_per_concept"]) + int(vb["n_test_photos_per_concept"])),
        "concepts": list((protocol_extra or {}).get("concepts", [])),
    }
    if protocol_extra:
        protocol.update(protocol_extra)

    report = {
        "experiment": "video_benchmark",
        "status": "completed",
        "git_commit": commit,
        "protocol": protocol,
        "task_a": task_a_summary,
        "task_b": task_b_summary,
        "task_b_balance": (protocol_extra or {}).get("task_b_balance", {}),
        "seconds": float(elapsed),
        "gpu_cost_usd": float(elapsed * float(vb.get("a10_usd_per_sec", 0.000275))),
        "n_blocks": len(plan),
    }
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
