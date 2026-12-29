#!/usr/bin/env python3
"""Milestone 2: untaught dish on THINGS-EEG2 photos, compared with no dish."""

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
from src.data.pairing import pair_images_with_eeg
from src.data.splits import official_split
from src.data.things_eeg2 import load_things_eeg2
from src.encoders.factory import build_encoder
from src.metrics import accuracy_over_time, window_mean
from src.network import build_network
from src.readout import fit_ridge
from src.stimulus import build_image_inputs, cache_encoder_features
from src.targets import (
    fit_eeg_transform,
    times_to_ms,
    transform_eeg_split,
    window_mask_from_times,
)
from src.targets import fit_standardizer_on_training


def _guard_no_standins(config: dict) -> None:
    if config["dataset"]["name"] != "things-eeg2":
        raise RuntimeError("Milestone 2 must use THINGS-EEG2, not a stand-in dataset")


def predict_timecourse(train_x, test_x, train_avg, config):
    n_images, n_channels, n_times = train_avg.shape
    flat = train_avg.reshape(n_images, n_channels * n_times)
    standardizer = fit_standardizer_on_training(flat)
    train_y = standardizer.transform(flat)
    model = fit_ridge(train_x, train_y, config)
    pred_std = model.predict(test_x)
    pred = pred_std * standardizer.scale_ + standardizer.mean_
    pred = pred.reshape(test_x.shape[0], n_channels, n_times)
    return pred, model


def cache_spikes(path: Path, dish, inputs: np.ndarray, batch_size: int) -> np.ndarray:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        cached = np.load(path)
        if cached.shape[0] == inputs.shape[0]:
            return cached
    spikes = dish.transform(inputs, batch_size=batch_size)
    np.save(path, spikes)
    return spikes


def plot_accuracy(times_ms, scores, window_mask, title, out_path, dpi, color):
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


def plot_comparison(times_ms, dish_scores, nodish_scores, window_mask, out_path, dpi):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(times_ms, dish_scores, color="#1f4e79", linewidth=2, label="untaught dish")
    ax.plot(times_ms, nodish_scores, color="#2e7d32", linewidth=2, label="no dish")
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
    ax.set_title("Held-out photos: dish readout versus skipping the dish")
    ax.legend(loc="upper right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "milestone2.yaml"))
    parser.add_argument("--figures-dir", default=None)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional debug limit on training photos. Held-out test stays complete.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    _guard_no_standins(config)
    np.random.seed(int(config["seed"]))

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

    encoder_for_cache = encoder if encoder is not None else _Cached(
        encoder_name, encoder_model_id
    )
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
    test_avg, _test_y64 = transform_eeg_split(paired.test.eeg, eeg_transform)

    if args.limit is not None:
        train_avg = train_avg[: args.limit]
        train_y64 = train_y64[: args.limit]

    dish = build_network(config)
    batch_size = int(config["dish"]["batch_size"])
    root = Path(config["_root"])
    train_spike_path = root / config["dish"]["spike_cache_train"]
    test_spike_path = root / config["dish"]["spike_cache_test"]
    if args.limit is not None:
        train_spikes = dish.transform(train_x, batch_size=batch_size)
        test_spikes = dish.transform(test_x, batch_size=batch_size)
    else:
        train_spikes = cache_spikes(train_spike_path, dish, train_x, batch_size)
        test_spikes = cache_spikes(test_spike_path, dish, test_x, batch_size)

    times_ms = times_to_ms(
        paired.train.eeg.times_s,
        float(config["eeg"]["time_unit_seconds_if_max_abs_below"]),
    )
    window_mask = window_mask_from_times(
        times_ms,
        float(config["eeg"]["window_start_ms"]),
        float(config["eeg"]["window_end_ms"]),
    )

    dish_pred, dish_model = predict_timecourse(
        train_spikes, test_spikes, train_avg, config
    )
    nodish_pred, nodish_model = predict_timecourse(train_x, test_x, train_avg, config)
    dish_scores = accuracy_over_time(dish_pred, test_avg)
    nodish_scores = accuracy_over_time(nodish_pred, test_avg)

    shuffled_avg = shuffled_training_targets(train_avg, int(config["seed"]))
    shuffled_pred, _ = predict_timecourse(
        train_spikes, test_spikes, shuffled_avg, config
    )
    shuffled_scores = accuracy_over_time(shuffled_pred, test_avg)

    dish_window = window_mean(dish_scores, window_mask)
    nodish_window = window_mean(nodish_scores, window_mask)
    shuffled_window = window_mean(shuffled_scores, window_mask)

    figures_dir = resolve_path(config, "figures_dir")
    extra_dir = Path(args.figures_dir) if args.figures_dir else None
    fig_cfg = config["figures"]
    dpi = int(fig_cfg["dpi"])
    plot_comparison(
        times_ms,
        dish_scores,
        nodish_scores,
        window_mask,
        figures_dir / fig_cfg["comparison_filename"],
        dpi,
    )
    plot_accuracy(
        times_ms,
        dish_scores,
        window_mask,
        "Held-out photos: EEG predicted from untaught dish spikes",
        figures_dir / fig_cfg["dish_accuracy_filename"],
        dpi,
        color="#1f4e79",
    )
    plot_accuracy(
        times_ms,
        shuffled_scores,
        window_mask,
        "Held-out photos: dish readout after shuffling the pairing",
        figures_dir / fig_cfg["shuffled_filename"],
        dpi,
        color="#8b1e3f",
    )
    names = [
        fig_cfg["comparison_filename"],
        fig_cfg["dish_accuracy_filename"],
        fig_cfg["shuffled_filename"],
    ]
    if extra_dir is not None:
        extra_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            (extra_dir / name).write_bytes((figures_dir / name).read_bytes())

    summary = {
        "encoder": encoder_name,
        "model_id": encoder_model_id,
        "feature": encoder_cfg["feature"],
        "n_train": int(train_x.shape[0]),
        "n_test": int(test_x.shape[0]),
        "n_neurons": int(train_spikes.shape[1]),
        "mean_train_spikes": float(train_spikes.mean()),
        "held_out_by": "concept",
        "image_pca_fit_split": image_transform.fit_split_,
        "dish_ridge_fit_split": dish_model.fit_split_,
        "nodish_ridge_fit_split": nodish_model.fit_split_,
        "dish_window_mean_r": dish_window,
        "nodish_window_mean_r": nodish_window,
        "shuffled_window_mean_r": shuffled_window,
        "dish_minus_nodish": dish_window - nodish_window,
        "untaught": True,
    }
    results_dir = resolve_path(config, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "milestone2_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
