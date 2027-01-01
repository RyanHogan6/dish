"""Continuous DAVIS 2017 stream through the simulated dish.

Dish state carries across the sampled frames of each real clip. A reset
control reinitializes state at later frame boundaries. Readouts use only
the final frame's spike window. Pulse transforms and ridge readouts are
fit on DAVIS training sequences only.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.checkpoint import atomic_write_json, atomic_write_text
from src.config import resolve_path
from src.data.davis2017 import DIRECTIONS, sample_frame_indices, sequence_labels
from src.spatiotemporal import fit_site_pulse_transform
from src.video_benchmark import (
    condition_specs,
    maps_to_video_pulses,
    no_dish_final_frame_features,
    resolve_git_commit,
    score_readout,
    simulate_continuous_clips,
    summarize_rows,
)


FEATURE_PACK_FILES = ("train_maps.npy", "test_maps.npy", "manifest.json")
FRAME_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".zip", ".mp4", ".avi", ".webm", ".mov"}


def _dc(config: dict[str, Any]) -> dict[str, Any]:
    return config["davis_continuous"]


def default_feature_dir(config: dict[str, Any]) -> Path:
    return resolve_path(config, "cache_dir") / "davis_continuous"


def n_neurons(config: dict[str, Any]) -> int:
    dish = config["dish"]
    return int(dish["grid_rows"]) * int(dish["grid_cols"])


def assert_feature_pack_has_no_frames(feature_dir: Path) -> None:
    """Refuse a feature pack that contains raw DAVIS frames or other video files."""
    feature_dir = Path(feature_dir)
    if not feature_dir.is_dir():
        raise FileNotFoundError(
            f"DAVIS feature pack is missing at {feature_dir}. "
            "On the desktop, encode local frames with: python scripts/export_davis_features.py"
        )
    extras: list[str] = []
    for path in sorted(feature_dir.rglob("*")):
        if path.is_dir():
            extras.append(str(path))
            continue
        if path.suffix.lower() in FRAME_SUFFIXES or path.name not in FEATURE_PACK_FILES:
            extras.append(str(path))
    if extras:
        raise RuntimeError(
            "DAVIS feature pack must contain only precomputed maps and labels, "
            "not video frames or other files:\n" + "\n".join(extras)
        )
    missing = [name for name in FEATURE_PACK_FILES if not (feature_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "DAVIS feature pack is incomplete. Missing: " + ", ".join(missing)
        )


def write_feature_pack(
    feature_dir: Path,
    *,
    train_maps: np.ndarray,
    test_maps: np.ndarray,
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> Path:
    feature_dir = Path(feature_dir)
    feature_dir.mkdir(parents=True, exist_ok=True)
    n_stream = int(_dc(config)["n_stream_frames"])
    train_maps = np.asarray(train_maps, dtype=np.float32)
    test_maps = np.asarray(test_maps, dtype=np.float32)
    _validate_maps(train_maps, len(train_rows), n_stream, config, "train")
    _validate_maps(test_maps, len(test_rows), n_stream, config, "test")
    np.save(feature_dir / "train_maps.npy", train_maps)
    np.save(feature_dir / "test_maps.npy", test_maps)
    manifest = {
        "dataset": "davis-2017",
        "contains_frames": False,
        "n_stream_frames": n_stream,
        "feature": str(config["encoder"]["feature"]),
        "mid_layer_index": int(config["encoder"]["mid_layer_index"]),
        "pool_rows": int(config["stimulus"]["pool_rows"]),
        "pool_cols": int(config["stimulus"]["pool_cols"]),
        "feature_dim": int(config["encoder"]["feature_dim"]),
        "train_names": [str(row["name"]) for row in train_rows],
        "test_names": [str(row["name"]) for row in test_rows],
        "train_direction": [int(row["direction"]) for row in train_rows],
        "train_quadrant": [int(row["quadrant"]) for row in train_rows],
        "test_direction": [int(row["direction"]) for row in test_rows],
        "test_quadrant": [int(row["quadrant"]) for row in test_rows],
    }
    atomic_write_json(feature_dir / "manifest.json", manifest)
    assert_feature_pack_has_no_frames(feature_dir)
    return feature_dir


def load_feature_pack(feature_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    feature_dir = Path(feature_dir)
    assert_feature_pack_has_no_frames(feature_dir)
    manifest = json.loads((feature_dir / "manifest.json").read_text(encoding="utf-8"))
    if str(manifest.get("dataset")) != "davis-2017":
        raise RuntimeError("DAVIS feature pack must be labeled davis-2017")
    if manifest.get("contains_frames") is not False:
        raise RuntimeError("DAVIS feature pack must not contain frames")
    if "frame_paths" in manifest or "paths" in manifest:
        raise RuntimeError("DAVIS feature pack must not store frame paths")
    n_stream = int(_dc(config)["n_stream_frames"])
    if int(manifest["n_stream_frames"]) != n_stream:
        raise RuntimeError(
            f"Feature pack stream length {manifest['n_stream_frames']} != config {n_stream}"
        )
    train_maps = np.load(feature_dir / "train_maps.npy")
    test_maps = np.load(feature_dir / "test_maps.npy")
    train_names = [str(name) for name in manifest["train_names"]]
    test_names = [str(name) for name in manifest["test_names"]]
    _validate_maps(train_maps, len(train_names), n_stream, config, "train")
    _validate_maps(test_maps, len(test_names), n_stream, config, "test")
    return {
        "train_maps": np.asarray(train_maps, dtype=np.float32),
        "test_maps": np.asarray(test_maps, dtype=np.float32),
        "train_labels": {
            "direction": np.asarray(manifest["train_direction"], dtype=np.int64),
            "quadrant": np.asarray(manifest["train_quadrant"], dtype=np.int64),
        },
        "test_labels": {
            "direction": np.asarray(manifest["test_direction"], dtype=np.int64),
            "quadrant": np.asarray(manifest["test_quadrant"], dtype=np.int64),
        },
        "n_train": len(train_names),
        "n_test": len(test_names),
        "n_stream_frames": n_stream,
    }


def _validate_maps(
    maps: np.ndarray,
    n_clips: int,
    n_stream: int,
    config: dict[str, Any],
    split: str,
) -> None:
    expected = (
        int(n_clips) * int(n_stream),
        int(config["stimulus"]["pool_rows"]),
        int(config["stimulus"]["pool_cols"]),
        int(config["encoder"]["feature_dim"]),
    )
    if tuple(maps.shape) != expected:
        raise RuntimeError(f"{split} DAVIS maps shape {tuple(maps.shape)} != {expected}")


def build_stream_index(sequences, n_stream_frames: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sequence in sequences:
        if len(sequence.frame_paths) < int(n_stream_frames):
            continue
        indices = sample_frame_indices(len(sequence.frame_paths), n_stream_frames)
        labels = sequence_labels(sequence, indices)
        if labels is None:
            continue
        rows.append(
            {
                "name": sequence.name,
                "split": sequence.split,
                "frame_paths": [sequence.frame_paths[int(i)] for i in indices],
                "direction": int(labels["direction"]),
                "quadrant": int(labels["quadrant"]),
            }
        )
    if not rows:
        raise RuntimeError("No DAVIS sequences had a visible primary object on the sampled frames")
    return rows


def labels_from_streams(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    return {
        "direction": np.asarray([row["direction"] for row in rows], dtype=np.int64),
        "quadrant": np.asarray([row["quadrant"] for row in rows], dtype=np.int64),
    }


def run_davis_continuous_from_pulses(
    config: dict[str, Any],
    *,
    train_pulses: np.ndarray,
    test_pulses: np.ndarray,
    train_labels: dict[str, np.ndarray],
    test_labels: dict[str, np.ndarray],
    results_dir: Path,
    device: str = "auto",
    git_commit: str | None = None,
) -> dict[str, Any]:
    dc = _dc(config)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    commit = resolve_git_commit(git_commit, Path(config.get("_root", ".")))
    conditions = condition_specs({"video_benchmark": {"conditions": dc["conditions"]}})
    reset_bases = [str(name) for name in dc.get("reset_conditions", ["connections_off"])]
    wirings = [int(w) for w in dc["wiring_seeds"]]
    noise_seed = int(dc["noise_seed"])
    alpha_grid = [float(a) for a in config["ridge"]["alpha_grid"]]
    cv_folds = int(dc["cv_folds"])
    cond_by_name = {row["name"]: row for row in conditions}

    started = time.time()
    scored_rows: dict[str, list[dict[str, Any]]] = {}

    def _score(name: str, Xtr: np.ndarray, Xte: np.ndarray, firing: float | None, wiring: int | None):
        seed = int(config["seed"]) + (0 if wiring is None else wiring * 31)
        direction = score_readout(
            Xtr, train_labels["direction"], Xte, test_labels["direction"], 4, alpha_grid, cv_folds, seed
        )
        quadrant = score_readout(
            Xtr, train_labels["quadrant"], Xte, test_labels["quadrant"], 4, alpha_grid, cv_folds, seed + 1
        )
        scored_rows.setdefault(name, []).append(
            {
                "acc_direction": direction["accuracy"],
                "acc_quadrant": quadrant["accuracy"],
                "mean_firing": firing,
                "direction_fit_split": direction["fit_split"],
                "quadrant_fit_split": quadrant["fit_split"],
            }
        )

    Xtr = no_dish_final_frame_features(train_pulses)
    Xte = no_dish_final_frame_features(test_pulses)
    _score("no_dish", Xtr, Xte, None, None)

    jobs: list[tuple[str, dict[str, Any], bool]] = []
    for cond in conditions:
        jobs.append((cond["name"], cond, False))
    for base in reset_bases:
        if base in cond_by_name:
            jobs.append((f"reset_{base}", cond_by_name[base], True))

    for name, cond, reset in jobs:
        for wiring in wirings:
            Xtr, fire_tr = simulate_continuous_clips(
                train_pulses,
                config,
                cond,
                wiring,
                noise_seed,
                0,
                device=device,
                reset_between_frames=reset,
            )
            Xte, fire_te = simulate_continuous_clips(
                test_pulses,
                config,
                cond,
                wiring,
                noise_seed + 1_000_000,
                0,
                device=device,
                reset_between_frames=reset,
            )
            _score(name, Xtr, Xte, 0.5 * (fire_tr + fire_te), wiring)

    summary: dict[str, Any] = {}
    for name, rows in scored_rows.items():
        block = summarize_rows(rows, ["acc_direction", "acc_quadrant"])
        fires = [float(row["mean_firing"]) for row in rows if row.get("mean_firing") is not None]
        block["mean_firing"] = float(np.mean(fires)) if fires else None
        block["n_wirings"] = len(rows)
        summary[name] = block

    elapsed = time.time() - started
    report = {
        "experiment": "davis_continuous",
        "status": "completed",
        "git_commit": commit,
        "dataset": "davis-2017",
        "eeg_claims_dataset": "things-eeg2",
        "continuous_state": True,
        "reset_between_frames": False,
        "n_train": int(train_pulses.shape[0]),
        "n_test": int(test_pulses.shape[0]),
        "n_stream_frames": int(train_pulses.shape[1]),
        "n_neurons": n_neurons(config),
        "features_only": True,
        "conditions": summary,
        "seconds": float(elapsed),
        "gpu_cost_usd": float(elapsed * float(dc.get("a10_usd_per_sec", 0.000275))),
        "direction_chance": 0.25,
        "quadrant_chance": 0.25,
        "direction_names": list(DIRECTIONS),
    }
    atomic_write_json(results_dir / "davis_continuous.json", report)
    atomic_write_text(results_dir / "DAVIS_CONTINUOUS.md", render_markdown(report))
    return report


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# DAVIS 2017 continuous dish stream",
        "",
        "Dish state carries across the sampled frames of each DAVIS clip.",
        "The reset control reinitializes state at later frame boundaries.",
        "Readouts use the final frame's spike window only.",
        "EEG claims stay on THINGS-EEG2.",
        "",
        f"- Status: **{report['status']}**",
        f"- Dataset: `{report['dataset']}`",
        f"- Train / test clips: `{report['n_train']}` / `{report['n_test']}`",
        f"- Stream frames: `{report['n_stream_frames']}`",
        f"- Neurons: `{report['n_neurons']}`",
        "- Modal input: precomputed frame features only",
        f"- Git commit: `{report['git_commit']}`",
        f"- Elapsed: `{report['seconds']:.1f} s`",
        "",
        "| condition | direction acc | quadrant acc | fire |",
        "| --- | --- | --- | ---: |",
    ]
    for name, row in report["conditions"].items():
        fire = row.get("mean_firing")
        fire_s = f"{fire:.4f}" if fire is not None else "—"
        lines.append(
            f"| `{name}` | {row['acc_direction']:.3f} ± {row['acc_direction_std']:.3f} | "
            f"{row['acc_quadrant']:.3f} ± {row['acc_quadrant_std']:.3f} | {fire_s} |"
        )
    lines.extend(
        [
            "",
            "## Protocol notes",
            "",
            "- Frames are real DAVIS 2017 480p sequences.",
            "- Encoding happens on the desktop. Modal receives precomputed frame features only.",
            "- Pulse transforms and ridge readouts are fit on DAVIS training sequences only.",
            "- The continuous main comparison never resets between frames of a clip.",
            "- This experiment does not change the THINGS-EEG2 EEG claims.",
            "",
        ]
    )
    return "\n".join(lines)


def fit_train_pulse_transform(train_maps: np.ndarray, config: dict[str, Any]):
    transform = fit_site_pulse_transform(train_maps, config)
    if transform.fit_split_ != "train":
        raise RuntimeError("Pulse transform was not fit on the training split")
    return transform


def pulses_from_maps(frame_maps: np.ndarray, transform, n_clips: int, n_frames: int) -> np.ndarray:
    return maps_to_video_pulses(frame_maps, transform, n_clips, n_frames)
