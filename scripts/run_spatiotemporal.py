#!/usr/bin/env python3
"""Spatiotemporal dish: DINOv3 patch pulses, time-binned spikes, linear readout."""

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

from src.config import load_config, resolve_path
from src.data.pairing import pair_images_with_eeg
from src.data.splits import official_split
from src.data.things_eeg2 import load_things_eeg2
from src.encoders.factory import build_encoder
from src.metrics import (
    accuracy_over_time,
    mean_feature_r,
    rsa_spearman,
    window_mean,
)
from src.network import build_network
from src.readout import fit_ridge, shuffle_pairing
from src.spatiotemporal import (
    cache_patch_maps,
    fit_dino_code_transform,
    fit_site_pulse_transform,
    flatten_binned_spikes,
    flatten_pulses,
)
from src.targets import (
    fit_eeg_transform,
    fit_standardizer_on_training,
    times_to_ms,
    transform_eeg_split,
    window_mask_from_times,
)


def _guard_no_standins(config: dict) -> None:
    if config["dataset"]["name"] != "things-eeg2":
        raise RuntimeError(
            "The spatiotemporal experiment must use THINGS-EEG2, not a stand-in dataset"
        )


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


def score_eeg(train_x, test_x, train_avg, test_avg, window_mask, config):
    pred, model = predict_timecourse(train_x, test_x, train_avg, config)
    scores = accuracy_over_time(pred, test_avg)
    return {
        "scores": scores,
        "window_mean_r": window_mean(scores, window_mask),
        "fit_split": model.fit_split_,
        "n_samples_fit": model.n_samples_fit_,
    }


def score_recovery(train_x, test_x, train_y, test_y, config):
    model = fit_ridge(train_x, train_y, config)
    pred = model.predict(test_x)
    return {
        "held_out_mean_r": mean_feature_r(pred, test_y),
        "fit_split": model.fit_split_,
        "n_samples_fit": model.n_samples_fit_,
    }


def plot_bars(labels, values, title, ylabel, out_path, dpi, colors):
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.bar(labels, values, color=colors)
    ax.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_eeg(times_ms, curves, window_mask, out_path, dpi):
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for label, scores, color in curves:
        ax.plot(times_ms, scores, linewidth=2, label=label, color=color)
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
    ax.set_title("Later check: held-out EEG from each readout")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def _cache_or_encode_maps(config, encoder, images, cache_path, limit_encode):
    enc = config["encoder"]
    stim = config["stimulus"]
    pool_rows = int(stim["pool_rows"])
    pool_cols = int(stim["pool_cols"])
    expected_n = len(images) if not limit_encode else len(images)
    expected = (
        expected_n,
        pool_rows,
        pool_cols,
        int(enc["feature_dim"]),
    )
    if cache_path.exists() and not limit_encode:
        cached = np.load(cache_path)
        if cached.shape == (
            expected_n,
            pool_rows,
            pool_cols,
            int(enc["feature_dim"]),
        ):
            return cached
    if encoder is None:
        raise RuntimeError(f"Missing patch-map cache {cache_path}")
    maps = encoder.encode_mid_patch_maps(
        [record.path for record in images],
        layer_index=int(enc["mid_layer_index"]),
        pool_rows=pool_rows,
        pool_cols=pool_cols,
    )
    if not limit_encode:
        np.save(cache_path, maps)
    if maps.shape != expected:
        raise ValueError(f"Encoded patch maps shape {maps.shape} != {expected}")
    return maps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "spatiotemporal.yaml")
    )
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
    stim_cfg = config["stimulus"]
    dish_cfg = config["dish"]
    train_cache = cache_dir / f"train_{encoder_cfg['cache_filename']}"
    test_cache = cache_dir / f"test_{encoder_cfg['cache_filename']}"

    encoder = None
    if not (train_cache.exists() and test_cache.exists()):
        encoder = build_encoder(config)
        encoder_name = encoder.name
        encoder_model_id = encoder.model_id
    else:
        encoder_name = str(encoder_cfg["name"])
        encoder_model_id = str(encoder_cfg["model_id"])

    train_for_encode = train_images[: args.limit] if args.limit is not None else train_images
    if args.limit is not None and train_cache.exists():
        train_maps = np.load(train_cache)[: args.limit]
    elif args.limit is not None:
        train_maps = _cache_or_encode_maps(
            config, encoder, train_for_encode, train_cache, limit_encode=True
        )
    else:
        if encoder is None:
            train_maps = cache_patch_maps(
                train_cache,
                type("Cached", (), {"name": encoder_name, "model_id": encoder_model_id})(),
                [record.path for record in train_images],
                (
                    len(train_images),
                    int(stim_cfg["pool_rows"]),
                    int(stim_cfg["pool_cols"]),
                    int(encoder_cfg["feature_dim"]),
                ),
                int(encoder_cfg["mid_layer_index"]),
                int(stim_cfg["pool_rows"]),
                int(stim_cfg["pool_cols"]),
            )
        else:
            train_maps = cache_patch_maps(
                train_cache,
                encoder,
                [record.path for record in train_images],
                (
                    len(train_images),
                    int(stim_cfg["pool_rows"]),
                    int(stim_cfg["pool_cols"]),
                    int(encoder_cfg["feature_dim"]),
                ),
                int(encoder_cfg["mid_layer_index"]),
                int(stim_cfg["pool_rows"]),
                int(stim_cfg["pool_cols"]),
            )

    if test_cache.exists():
        test_maps = np.load(test_cache)
        expected_test = (
            len(test_images),
            int(stim_cfg["pool_rows"]),
            int(stim_cfg["pool_cols"]),
            int(encoder_cfg["feature_dim"]),
        )
        if test_maps.shape != expected_test:
            test_maps = None
        else:
            test_maps = test_maps
    else:
        test_maps = None
    if test_maps is None:
        if encoder is None:
            encoder = build_encoder(config)
        test_maps = cache_patch_maps(
            test_cache,
            encoder,
            [record.path for record in test_images],
            (
                len(test_images),
                int(stim_cfg["pool_rows"]),
                int(stim_cfg["pool_cols"]),
                int(encoder_cfg["feature_dim"]),
            ),
            int(encoder_cfg["mid_layer_index"]),
            int(stim_cfg["pool_rows"]),
            int(stim_cfg["pool_cols"]),
        )

    if args.limit is not None and train_maps.shape[0] < int(
        config["image_features"]["pca_dim"]
    ):
        raise ValueError(
            f"--limit ({args.limit}) must be >= image_features.pca_dim "
            f"({config['image_features']['pca_dim']})"
        )

    pulse_transform = fit_site_pulse_transform(train_maps, config)
    dino_transform = fit_dino_code_transform(train_maps, config)
    train_pulses = pulse_transform.transform(train_maps)
    test_pulses = pulse_transform.transform(test_maps)
    train_dino = dino_transform.transform(train_maps)
    test_dino = dino_transform.transform(test_maps)

    train_avg, _train_y64, eeg_transform = fit_eeg_transform(paired.train.eeg, config)
    test_avg, _test_y64 = transform_eeg_split(paired.test.eeg, eeg_transform)
    if args.limit is not None:
        train_avg = train_avg[: args.limit]

    dish = build_network(config)
    pad_indices = np.asarray(stim_cfg["stim_pad_indices"], dtype=np.int64)
    batch_size = int(dish_cfg["batch_size"])
    run_kwargs = dict(
        stim_pad_indices=pad_indices,
        warmup_steps=int(dish_cfg["warmup_steps"]),
        frame_steps=int(dish_cfg["frame_steps"]),
        response_steps=int(dish_cfg["response_steps"]),
        n_bins=int(dish_cfg["n_bins"]),
    )
    print("simulating spatiotemporal dish responses", flush=True)
    train_binned = dish.transform_spatiotemporal(
        train_pulses, batch_size=batch_size, **run_kwargs
    )
    test_binned = dish.transform_spatiotemporal(
        test_pulses, batch_size=batch_size, **run_kwargs
    )
    train_spikes = flatten_binned_spikes(train_binned)
    test_spikes = flatten_binned_spikes(test_binned)
    train_pulse_x = flatten_pulses(train_pulses)
    test_pulse_x = flatten_pulses(test_pulses)

    times_ms = times_to_ms(
        paired.train.eeg.times_s,
        float(config["eeg"]["time_unit_seconds_if_max_abs_below"]),
    )
    window_mask = window_mask_from_times(
        times_ms,
        float(config["eeg"]["window_start_ms"]),
        float(config["eeg"]["window_end_ms"]),
    )

    print("question 1: photo pattern separability", flush=True)
    spike_rsa = rsa_spearman(test_dino, test_spikes)
    pulse_rsa = rsa_spearman(test_dino, test_pulse_x)
    shuffled_spikes = shuffle_pairing(test_spikes, int(config["seed"]))
    shuffled_rsa = rsa_spearman(test_dino, shuffled_spikes)
    spike_across_std = float(test_spikes.std(axis=0).mean())
    pulse_across_std = float(test_pulse_x.std(axis=0).mean())

    print("question 2 and 3: recover the DINO code", flush=True)
    nodish_recovery = score_recovery(
        train_dino, test_dino, train_dino, test_dino, config
    )
    pulse_recovery = score_recovery(
        train_pulse_x, test_pulse_x, train_dino, test_dino, config
    )
    dish_recovery = score_recovery(
        train_spikes, test_spikes, train_dino, test_dino, config
    )

    print("later check: EEG", flush=True)
    nodish_eeg = score_eeg(
        train_dino, test_dino, train_avg, test_avg, window_mask, config
    )
    pulse_eeg = score_eeg(
        train_pulse_x, test_pulse_x, train_avg, test_avg, window_mask, config
    )
    dish_eeg = score_eeg(
        train_spikes, test_spikes, train_avg, test_avg, window_mask, config
    )

    figures_dir = resolve_path(config, "figures_dir")
    extra_dir = Path(args.figures_dir) if args.figures_dir else None
    fig_cfg = config["figures"]
    dpi = int(fig_cfg["dpi"])
    plot_bars(
        ["pulses", "dish spikes", "shuffled spikes"],
        [pulse_rsa, spike_rsa, shuffled_rsa],
        "Held-out photos: do patterns follow the DINO code?",
        "RSA Spearman r",
        figures_dir / fig_cfg["rsa_filename"],
        dpi,
        ["#8a5a00", "#1f4e79", "#8b1e3f"],
    )
    plot_bars(
        ["no dish", "pulses alone", "dish spikes"],
        [
            nodish_recovery["held_out_mean_r"],
            pulse_recovery["held_out_mean_r"],
            dish_recovery["held_out_mean_r"],
        ],
        "Held-out photos: recover the DINO code",
        "Mean Pearson r",
        figures_dir / fig_cfg["recovery_filename"],
        dpi,
        ["#2e7d32", "#8a5a00", "#1f4e79"],
    )
    plot_eeg(
        times_ms,
        [
            ("no dish", nodish_eeg["scores"], "#2e7d32"),
            ("pulses alone", pulse_eeg["scores"], "#8a5a00"),
            ("dish spikes", dish_eeg["scores"], "#1f4e79"),
        ],
        window_mask,
        figures_dir / fig_cfg["eeg_filename"],
        dpi,
    )
    names = [
        fig_cfg["rsa_filename"],
        fig_cfg["recovery_filename"],
        fig_cfg["eeg_filename"],
    ]
    if extra_dir is not None:
        extra_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            (extra_dir / name).write_bytes((figures_dir / name).read_bytes())

    summary = {
        "encoder": encoder_name,
        "model_id": encoder_model_id,
        "feature": encoder_cfg["feature"],
        "mid_layer_index": int(encoder_cfg["mid_layer_index"]),
        "n_train": int(train_maps.shape[0]),
        "n_test": int(test_maps.shape[0]),
        "n_sites": int(stim_cfg["n_sites"]),
        "n_frames": int(stim_cfg["n_frames"]),
        "n_bins": int(dish_cfg["n_bins"]),
        "n_neurons": int(train_binned.shape[2]),
        "held_out_by": "concept",
        "pulse_pca_fit_split": pulse_transform.fit_split_,
        "dino_pca_fit_split": dino_transform.fit_split_,
        "eeg_pca_fit_split": eeg_transform.fit_split_,
        "question1_pulse_rsa": pulse_rsa,
        "question1_spike_rsa": spike_rsa,
        "question1_shuffled_spike_rsa": shuffled_rsa,
        "question1_spike_across_photo_std": spike_across_std,
        "question1_pulse_across_photo_std": pulse_across_std,
        "question1_photos_make_different_spike_patterns": bool(
            spike_rsa > shuffled_rsa
            and spike_rsa > float(config["experiment0"]["chance_abs_max"])
        ),
        "question2_nodish_dino_recovery_r": nodish_recovery["held_out_mean_r"],
        "question2_pulse_dino_recovery_r": pulse_recovery["held_out_mean_r"],
        "question2_dish_dino_recovery_r": dish_recovery["held_out_mean_r"],
        "question2_dish_recovers_dino": bool(
            dish_recovery["held_out_mean_r"]
            > float(config["experiment0"]["chance_abs_max"])
        ),
        "question3_dish_minus_pulses_recovery_r": (
            dish_recovery["held_out_mean_r"] - pulse_recovery["held_out_mean_r"]
        ),
        "question3_dish_beats_pulses": bool(
            dish_recovery["held_out_mean_r"] > pulse_recovery["held_out_mean_r"]
        ),
        "eeg_nodish_window_mean_r": nodish_eeg["window_mean_r"],
        "eeg_pulse_window_mean_r": pulse_eeg["window_mean_r"],
        "eeg_dish_window_mean_r": dish_eeg["window_mean_r"],
        "mean_train_spikes_per_bin": float(train_binned.mean()),
        "ridge_fit_split": dish_recovery["fit_split"],
        "untaught": True,
    }
    results_dir = resolve_path(config, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "spatiotemporal_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
