"""Fair no-dish direction baseline for the THINGS-EEG2 Task B video task.

The published no-dish control sees only the current (final) video frame.
These controls give the same ridge readout the last 2, 4, and 8 video frames,
plus a leaky running average per pad. Splits, pulse features, alpha grid, and
CV folds match the dish Task B readout. PCA and pulse transforms stay train-only.
This module does not simulate the dish.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from src.checkpoint import atomic_write_json, atomic_write_text
from src.video_benchmark import (
    no_dish_final_frame_features,
    no_dish_last_k_frame_features,
    no_dish_leaky_pad_features,
    no_dish_window_size,
    resolve_git_commit,
    score_readout,
)

CONTROL_LAST1 = "no_dish"
CONTROL_LEAKY = "no_dish_leaky"


def baseline_settings(config: dict[str, Any]) -> dict[str, Any]:
    raw = dict(config.get("fair_direction_baseline") or {})
    windows = [int(k) for k in raw.get("last_frame_windows", [1, 2, 4, 8])]
    if 1 not in windows:
        windows = [1, *windows]
    leak_keep = float(raw.get("leak_keep", 0.5))
    if not 0.0 <= leak_keep < 1.0:
        raise ValueError(f"leak_keep must be in [0, 1), got {leak_keep}")
    return {
        "last_frame_windows": windows,
        "leak_keep": leak_keep,
        "results_dirname": str(raw.get("results_dirname", "fair_direction_baseline")),
    }


def control_name_for_window(k: int) -> str:
    if int(k) == 1:
        return CONTROL_LAST1
    return f"no_dish_last{int(k)}"


def features_for_control(
    video_pulses: np.ndarray,
    name: str,
    *,
    leak_keep: float,
) -> np.ndarray:
    if name == CONTROL_LAST1:
        return no_dish_final_frame_features(video_pulses)
    if name == CONTROL_LEAKY:
        return no_dish_leaky_pad_features(video_pulses, leak_keep=leak_keep)
    if name.startswith("no_dish_last"):
        k = int(name[len("no_dish_last") :])
        return no_dish_last_k_frame_features(video_pulses, k)
    raise ValueError(f"Unknown no-dish control: {name}")


def planned_controls(settings: dict[str, Any]) -> list[str]:
    names = [control_name_for_window(k) for k in settings["last_frame_windows"]]
    names.append(CONTROL_LEAKY)
    return names


def score_task_b_control(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: dict[str, np.ndarray],
    y_test: dict[str, np.ndarray],
    *,
    n_concepts: int,
    alpha_grid: list[float],
    cv_folds: int,
    seed: int,
) -> dict[str, Any]:
    scored = {
        "acc_direction": score_readout(
            X_train, y_train["direction"], X_test, y_test["direction"], 4, alpha_grid, cv_folds, seed
        ),
        "acc_quadrant": score_readout(
            X_train, y_train["quadrant"], X_test, y_test["quadrant"], 4, alpha_grid, cv_folds, seed + 1
        ),
        "acc_identity": score_readout(
            X_train,
            y_train["identity"],
            X_test,
            y_test["identity"],
            n_concepts,
            alpha_grid,
            cv_folds,
            seed + 2,
        ),
    }
    return {
        "acc_direction": scored["acc_direction"]["accuracy"],
        "acc_quadrant": scored["acc_quadrant"]["accuracy"],
        "acc_identity": scored["acc_identity"]["accuracy"],
        "alpha_direction": scored["acc_direction"]["alpha"],
        "alpha_quadrant": scored["acc_quadrant"]["alpha"],
        "alpha_identity": scored["acc_identity"]["alpha"],
        "fit_split": "train",
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "n_features": int(X_train.shape[1]),
        "scores": scored,
    }


def run_fair_direction_baseline_from_pulses(
    config: dict[str, Any],
    *,
    task_b_train: np.ndarray,
    task_b_test: np.ndarray,
    task_b_train_labels: dict[str, np.ndarray],
    task_b_test_labels: dict[str, np.ndarray],
    results_dir: Path,
    git_commit: str | None = None,
    protocol_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    vb = config["video_benchmark"]
    settings = baseline_settings(config)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    commit = resolve_git_commit(git_commit, Path(config.get("_root", ".")))
    n_concepts = int(vb["n_concepts"])
    alpha_grid = [float(a) for a in config["ridge"]["alpha_grid"]]
    cv_folds = int(vb["cv_folds"])
    seed = int(config["seed"])
    n_video = int(task_b_train.shape[1])
    started = time.time()

    controls: dict[str, Any] = {}
    for name in planned_controls(settings):
        Xtr = features_for_control(task_b_train, name, leak_keep=settings["leak_keep"])
        Xte = features_for_control(task_b_test, name, leak_keep=settings["leak_keep"])
        row = score_task_b_control(
            Xtr,
            Xte,
            task_b_train_labels,
            task_b_test_labels,
            n_concepts=n_concepts,
            alpha_grid=alpha_grid,
            cv_folds=cv_folds,
            seed=seed,
        )
        if name == CONTROL_LAST1:
            requested = 1
            used = 1
        elif name == CONTROL_LEAKY:
            requested = n_video
            used = n_video
        else:
            requested = int(name[len("no_dish_last") :])
            used = no_dish_window_size(n_video, requested)
        row["requested_frames"] = requested
        row["frames_used"] = used
        row["window_clipped"] = bool(used < requested)
        controls[name] = row

    elapsed = time.time() - started
    protocol = {
        "dataset": str(config["dataset"]["name"]),
        "encoder": str(config["encoder"]["name"]),
        "packaging": "site_pulse_transform",
        "n_concepts": n_concepts,
        "n_train_photos_per_concept": int(vb["n_train_photos_per_concept"]),
        "n_test_photos_per_concept": int(vb["n_test_photos_per_concept"]),
        "n_video_frames": n_video,
        "n_train_clips": int(task_b_train.shape[0]),
        "n_test_clips": int(task_b_test.shape[0]),
        "n_pulse_frames": int(task_b_train.shape[2]),
        "n_sites": int(task_b_train.shape[3]),
        "cv_folds": cv_folds,
        "alpha_grid": alpha_grid,
        "last_frame_windows": list(settings["last_frame_windows"]),
        "leak_keep": settings["leak_keep"],
        "dish_simulated": False,
        "published_no_dish": "no_dish_final_frame_features uses arr[:, -1, :, :] only",
    }
    if protocol_extra:
        protocol.update(protocol_extra)

    report = {
        "experiment": "fair_direction_baseline",
        "status": "completed",
        "git_commit": commit,
        "protocol": protocol,
        "task_b": controls,
        "seconds": float(elapsed),
        "task_b_balance": (protocol_extra or {}).get("task_b_balance", {}),
    }
    atomic_write_json(results_dir / "fair_direction_baseline.json", report)
    atomic_write_text(
        results_dir / "FAIR_DIRECTION_BASELINE.md",
        render_fair_direction_markdown(report),
    )
    return report


def render_fair_direction_markdown(report: dict[str, Any]) -> str:
    proto = report.get("protocol") or {}
    n_video = int(proto.get("n_video_frames") or 0)
    lines = [
        "# THINGS-EEG2 fair direction baseline",
        "",
        "No-dish Task B controls on the same photo splits and ridge tuning as the dish.",
        "The dish is not simulated. Scores below are from this run only.",
        "",
        f"- Status: **{report['status']}**",
        f"- Git commit: `{report['git_commit']}`",
        f"- Elapsed: `{report['seconds']:.1f} s`",
        f"- Video frames per Task B clip: `{n_video}`",
        f"- Train / test clips: `{proto.get('n_train_clips')}` / `{proto.get('n_test_clips')}`",
        f"- Ridge CV folds: `{proto.get('cv_folds')}`",
        f"- Alpha grid: `{proto.get('alpha_grid')}`",
        f"- Leak keep: `{proto.get('leak_keep')}`",
        "",
        "## Published no-dish path",
        "",
        "The published no-dish control saw only the current video frame:",
        "",
        "```python",
        "def no_dish_final_frame_features(video_pulses: np.ndarray) -> np.ndarray:",
        "    arr = np.asarray(video_pulses, dtype=np.float32)",
        "    return arr[:, -1, :, :].reshape(arr.shape[0], -1)",
        "```",
        "",
        "Task B scoring then called that function on the clip pulses.",
        "",
        "## Task B direction",
        "",
        "Chance direction is `25%`. Final positions stay balanced, so a static last frame cannot recover motion.",
        "",
        "| condition | frames requested | frames used | direction | quadrant | identity | n_features |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in (report.get("task_b") or {}).items():
        lines.append(
            "| `{name}` | {req} | {used} | {direction:.3f} | {quad:.3f} | {ident:.3f} | {nfeat} |".format(
                name=name,
                req=row.get("requested_frames"),
                used=row.get("frames_used"),
                direction=float(row["acc_direction"]),
                quad=float(row["acc_quadrant"]),
                ident=float(row["acc_identity"]),
                nfeat=row.get("n_features"),
            )
        )
    clipped = [
        name
        for name, row in (report.get("task_b") or {}).items()
        if row.get("window_clipped")
    ]
    lines.extend(["", "## Window notes", ""])
    if clipped:
        lines.append(
            "These windows asked for more video frames than the clip contains, "
            "so they used every available frame: "
            + ", ".join(f"`{name}`" for name in clipped)
            + "."
        )
        if n_video == 4:
            lines.append(
                "Task B clips have 4 video frames, so `no_dish_last8` sees the same "
                "4 frames as `no_dish_last4`."
            )
    else:
        lines.append("Every requested window fit inside the clip.")
    balance = report.get("task_b_balance") or {}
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
            "- The published current-frame `no_dish` control is scored again as a check.",
            "- Last-k controls concatenate the last k video frames of pad pulses.",
            "- The leaky control averages pulse frames inside each video frame, then runs a leaky average per pad.",
            "- This run does not simulate the dish and does not overwrite video scaling results.",
        ]
    )
    return "\n".join(lines) + "\n"
