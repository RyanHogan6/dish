#!/usr/bin/env python3
"""Milestone 1: cache encoder features, pair photos with EEG, run Experiment 0."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import shuffled_training_targets
from src.config import load_config, resolve_path
from src.data.pairing import averaged_eeg, pair_images_with_eeg
from src.data.splits import official_split
from src.data.things_eeg2 import load_things_eeg2
from src.encoders.factory import build_encoder
from src.metrics import accuracy_over_time, window_mean
from src.readout import fit_ridge
from src.stimulus import build_image_inputs, cache_encoder_features
from src.targets import (
    fit_eeg_transform,
    flatten_window,
    times_to_ms,
    transform_eeg_split,
    window_mask_from_times,
)
from src.targets import fit_standardizer_on_training


def _guard_no_standins(config: dict) -> None:
    blob = json.dumps(config).lower()
    for banned in config["dataset"]["forbidden_standins"]:
        if banned in blob and banned not in {"digits"}:
            # "digits" may appear in unrelated words; check dataset name instead.
            pass
    if config["dataset"]["name"] != "things-eeg2":
        raise RuntimeError("Milestone 1 must use THINGS-EEG2, not a stand-in dataset")


def predict_timecourse(
    train_x: np.ndarray,
    test_x: np.ndarray,
    train_avg: np.ndarray,
    config: dict,
) -> tuple[np.ndarray, object]:
    """Ridge from 64 image numbers to EEG at every channel and time.

    Standardization uses training statistics only. This keeps a time axis for
    the Experiment 0 plots. The compact 64-d EEG table is built separately.
    """
    n_images, n_channels, n_times = train_avg.shape
    flat = train_avg.reshape(n_images, n_channels * n_times)
    standardizer = fit_standardizer_on_training(flat)
    train_y = standardizer.transform(flat)
    model = fit_ridge(train_x, train_y, config)
    pred_std = model.predict(test_x)
    pred = pred_std * standardizer.scale_ + standardizer.mean_
    pred = pred.reshape(test_x.shape[0], n_channels, n_times)
    return pred, model


def plot_photos_and_eeg(
    images,
    averaged: np.ndarray,
    times_ms: np.ndarray,
    indices: list[int],
    out_path: Path,
    dpi: int,
) -> None:
    n = len(indices)
    fig, axes = plt.subplots(n, 2, figsize=(10, 2.6 * n), gridspec_kw={"width_ratios": [1, 2.2]})
    if n == 1:
        axes = np.array([axes])
    for row, index in enumerate(indices):
        record = images[index]
        photo = plt.imread(record.path)
        axes[row, 0].imshow(photo)
        axes[row, 0].set_title(f"{record.concept}\n{record.filename}", fontsize=9)
        axes[row, 0].axis("off")
        traces = averaged[index]
        for channel in range(traces.shape[0]):
            axes[row, 1].plot(times_ms, traces[channel], linewidth=0.8, alpha=0.85)
        axes[row, 1].axvline(0.0, color="black", linewidth=0.6, linestyle="--")
        axes[row, 1].set_xlabel("Time from image onset (ms)")
        axes[row, 1].set_ylabel("EEG (a.u.)")
        axes[row, 1].set_title("Averaged EEG, 17 channels")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_accuracy(
    times_ms: np.ndarray,
    scores: np.ndarray,
    window_mask: np.ndarray,
    title: str,
    out_path: Path,
    dpi: int,
    color: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(times_ms, scores, color=color, linewidth=2)
    ax.axhline(0.0, color="gray", linewidth=0.8, linestyle="--", label="chance")
    if np.any(window_mask):
        ax.axvspan(
            times_ms[window_mask][0],
            times_ms[window_mask][-1],
            color="gold",
            alpha=0.2,
            label="early window",
        )
    ax.set_xlabel("Time from image onset (ms)")
    ax.set_ylabel("Held-out Pearson r (mean over channels)")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "milestone1.yaml"))
    parser.add_argument(
        "--figures-dir",
        default=None,
        help="Optional extra directory for the three PNG figures",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional debug limit on training photos. Held-out test stays complete.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    _guard_no_standins(config)

    rng_seed = int(config["seed"])
    np.random.seed(rng_seed)

    dataset = load_things_eeg2(config)
    paired = pair_images_with_eeg(dataset)
    train_images, test_images = official_split(dataset)

    cache_dir = resolve_path(config, "cache_dir")
    encoder_cfg = config["encoder"]
    train_cache = cache_dir / f"train_{encoder_cfg['cache_filename']}"
    test_cache = cache_dir / f"test_{encoder_cfg['cache_filename']}"

    use_full_cache = train_cache.exists() and test_cache.exists()
    encoder = None
    if not use_full_cache:
        encoder = build_encoder(config)
        encoder_name = encoder.name
        encoder_model_id = encoder.model_id
    else:
        encoder_name = str(encoder_cfg["name"])
        encoder_model_id = str(encoder_cfg["model_id"])

    class _Cached:
        def __init__(self, name: str, model_id: str) -> None:
            self.name = name
            self.model_id = model_id

        def encode_paths(self, paths):
            raise RuntimeError("encoder should already be cached")

    encoder_for_cache = encoder if encoder is not None else _Cached(encoder_name, encoder_model_id)
    if args.limit is not None and not train_cache.exists():
        limited_train = train_images[: args.limit]
        train_features = encoder_for_cache.encode_paths(
            [record.path for record in limited_train]
        )
    else:
        train_features = cache_encoder_features(
            train_cache,
            encoder_for_cache,
            [record.path for record in train_images],
            expected_n=len(train_images),
            expected_dim=int(encoder_cfg["feature_dim"]),
        )
        if args.limit is not None:
            train_features = train_features[: args.limit]
    test_features = cache_encoder_features(
        test_cache,
        encoder_for_cache,
        [record.path for record in test_images],
        expected_n=len(test_images),
        expected_dim=int(encoder_cfg["feature_dim"]),
    )

    if args.limit is not None and train_features.shape[0] < int(config["image_features"]["pca_dim"]):
        raise ValueError(
            f"--limit ({args.limit}) must be >= image_features.pca_dim "
            f"({config['image_features']['pca_dim']})"
        )

    train_x, test_x, image_transform = build_image_inputs(
        config, train_features, test_features
    )
    train_avg, train_y64, eeg_transform = fit_eeg_transform(paired.train.eeg, config)
    test_avg, test_y64 = transform_eeg_split(paired.test.eeg, eeg_transform)
    if args.limit is not None:
        train_avg = train_avg[: args.limit]
        train_y64 = train_y64[: args.limit]
        train_images = train_images[: args.limit]

    table = {
        "image_id": [r.image_id for r in train_images + test_images],
        "concept": [r.concept for r in train_images + test_images],
        "category": [r.category for r in train_images + test_images],
        "split": [r.split for r in train_images + test_images],
        "inputs_64": np.vstack([train_x, test_x]),
        "eeg_64": np.vstack([train_y64, test_y64]),
        "encoder": encoder_name,
        "model_id": encoder_model_id,
    }
    results_dir = resolve_path(config, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        results_dir / "paired_table.npz",
        image_id=np.array(table["image_id"]),
        concept=np.array(table["concept"]),
        category=np.array(table["category"]),
        split=np.array(table["split"]),
        inputs_64=table["inputs_64"],
        eeg_64=table["eeg_64"],
    )

    # Compact 64-to-64 ridge, fit on training only.
    compact = fit_ridge(train_x, train_y64, config)
    compact_pred = compact.predict(test_x)
    compact_score = float(
        np.mean(
            [
                np.corrcoef(compact_pred[:, k], test_y64[:, k])[0, 1]
                if np.std(compact_pred[:, k]) > 0 and np.std(test_y64[:, k]) > 0
                else 0.0
                for k in range(test_y64.shape[1])
            ]
        )
    )

    times_ms = times_to_ms(
        paired.train.eeg.times_s,
        float(config["eeg"]["time_unit_seconds_if_max_abs_below"]),
    )
    window_mask = window_mask_from_times(
        times_ms,
        float(config["eeg"]["window_start_ms"]),
        float(config["eeg"]["window_end_ms"]),
    )

    real_pred, real_time_model = predict_timecourse(train_x, test_x, train_avg, config)
    real_scores = accuracy_over_time(real_pred, test_avg)

    shuffled_avg = shuffled_training_targets(train_avg, rng_seed)
    shuffled_pred, shuffled_model = predict_timecourse(
        train_x, test_x, shuffled_avg, config
    )
    shuffled_scores = accuracy_over_time(shuffled_pred, test_avg)

    real_window = window_mean(real_scores, window_mask)
    shuffled_window = window_mean(shuffled_scores, window_mask)
    chance_abs_max = float(config["experiment0"]["chance_abs_max"])
    margin = float(config["experiment0"]["real_minus_shuffled_min"])
    passed = (
        real_window > shuffled_window + margin
        and real_window > chance_abs_max
        and abs(shuffled_window) <= chance_abs_max
    )

    figures_dir = resolve_path(config, "figures_dir")
    extra_dir = Path(args.figures_dir) if args.figures_dir else None
    fig_cfg = config["figures"]
    example_indices = [int(i) for i in config["experiment0"]["example_indices"]]
    example_indices = [i for i in example_indices if i < len(train_images)]
    if len(example_indices) < int(config["experiment0"]["n_example_photos"]):
        example_indices = list(range(int(config["experiment0"]["n_example_photos"])))

    photo_name = fig_cfg["photo_eeg_filename"]
    acc_name = fig_cfg["accuracy_filename"]
    shuf_name = fig_cfg["shuffled_filename"]
    dpi = int(fig_cfg["dpi"])

    plot_photos_and_eeg(
        train_images,
        averaged_eeg(paired.train.eeg),
        times_ms,
        example_indices,
        figures_dir / photo_name,
        dpi,
    )
    plot_accuracy(
        times_ms,
        real_scores,
        window_mask,
        "Held-out photos: EEG predicted from the paired image",
        figures_dir / acc_name,
        dpi,
        color="#1f4e79",
    )
    plot_accuracy(
        times_ms,
        shuffled_scores,
        window_mask,
        "Held-out photos: EEG predicted after shuffling the pairing",
        figures_dir / shuf_name,
        dpi,
        color="#8b1e3f",
    )
    if extra_dir is not None:
        extra_dir.mkdir(parents=True, exist_ok=True)
        for name in (photo_name, acc_name, shuf_name):
            target = extra_dir / name
            target.write_bytes((figures_dir / name).read_bytes())

    summary = {
        "encoder": encoder_name,
        "model_id": encoder_model_id,
        "feature": encoder_cfg["feature"],
        "n_train": len(train_images),
        "n_test": len(test_images),
        "held_out_by": "concept",
        "window_ms": [
            config["eeg"]["window_start_ms"],
            config["eeg"]["window_end_ms"],
        ],
        "times_ms_first_last": [float(times_ms[0]), float(times_ms[-1])],
        "image_pca_fit_split": image_transform.fit_split_,
        "image_pca_n_samples_fit": image_transform.n_samples_fit_,
        "eeg_pca_fit_split": eeg_transform.fit_split_,
        "eeg_pca_n_samples_fit": eeg_transform.n_samples_fit_,
        "ridge_fit_split": real_time_model.fit_split_,
        "ridge_n_samples_fit": real_time_model.n_samples_fit_,
        "compact_64_held_out_mean_r": compact_score,
        "held_out_window_mean_r": real_window,
        "shuffled_window_mean_r": shuffled_window,
        "held_out_peak_r": float(np.max(real_scores)),
        "shuffled_peak_r": float(np.max(shuffled_scores)),
        "check_passed": passed,
        "real_scores": real_scores.tolist(),
        "shuffled_scores": shuffled_scores.tolist(),
        "times_ms": times_ms.tolist(),
    }
    (results_dir / "experiment0_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: summary[k] for k in summary if k not in {"real_scores", "shuffled_scores", "times_ms"}}, indent=2))
    if not passed:
        raise SystemExit(
            "Experiment 0 check failed: real pairing must beat chance and "
            "shuffled pairing must fall to chance."
        )


if __name__ == "__main__":
    main()
