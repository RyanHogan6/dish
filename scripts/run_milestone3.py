#!/usr/bin/env python3
"""Milestone 3: teach the dish with EEG or DINOv3, then score held-out EEG."""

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
from src.metrics import accuracy_over_time, pearson_safe, window_mean
from src.network import build_network
from src.readout import fit_ridge
from src.stimulus import build_image_inputs, cache_encoder_features
from src.targets import (
    fit_eeg_transform,
    fit_standardizer_on_training,
    times_to_ms,
    transform_eeg_split,
    window_mask_from_times,
)
from src.teaching.train import (
    _device,
    fit_spike_normalizer,
    normalize_spike_counts,
    spike_counts,
    teach_dish,
)
from src.teaching.torch_dish import TeachableDish, build_teachable_dish


def _guard_no_standins(config: dict) -> None:
    if config["dataset"]["name"] != "things-eeg2":
        raise RuntimeError("Milestone 3 must use THINGS-EEG2, not a stand-in dataset")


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


def score_readout(train_x, test_x, train_avg, test_avg, window_mask, config):
    pred, model = predict_timecourse(train_x, test_x, train_avg, config)
    scores = accuracy_over_time(pred, test_avg)
    return {
        "scores": scores,
        "window_mean_r": window_mean(scores, window_mask),
        "fit_split": model.fit_split_,
        "n_samples_fit": model.n_samples_fit_,
    }


def prepare_spike_features(train_counts, test_counts, n_steps, normalize):
    if not normalize:
        return train_counts, test_counts, "none"
    scaler = fit_spike_normalizer(train_counts, n_steps)
    return (
        normalize_spike_counts(train_counts, n_steps, scaler),
        normalize_spike_counts(test_counts, n_steps, scaler),
        scaler.fit_split_,
    )


def mean_feature_r(predicted, actual):
    scores = [
        pearson_safe(predicted[:, k], actual[:, k]) for k in range(actual.shape[1])
    ]
    return float(np.mean(scores))


def score_photo_recovery(train_spikes, test_spikes, train_x, test_x, config):
    model = fit_ridge(train_spikes, train_x, config)
    pred = model.predict(test_spikes)
    return {
        "held_out_mean_r": mean_feature_r(pred, test_x),
        "fit_split": model.fit_split_,
        "n_samples_fit": model.n_samples_fit_,
    }


def clone_taught_dish(config, source, trained: TeachableDish) -> TeachableDish:
    clone = build_teachable_dish(config, source)
    clone.load_state_dict(
        {key: value.detach().cpu() for key, value in trained.state_dict().items()}
    )
    return clone


def plot_comparison(times_ms, curves, window_mask, out_path, dpi):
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
    ax.set_title("Held-out photos: taught dish versus controls")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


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


def _standardize_teacher(train_y: np.ndarray, test_y: np.ndarray | None = None):
    scaler = fit_standardizer_on_training(train_y)
    train_s = scaler.transform(train_y).astype(np.float32)
    if test_y is None:
        return train_s, scaler
    return train_s, scaler.transform(test_y).astype(np.float32), scaler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "milestone3.yaml"))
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
    encoder = None
    if not (train_cache.exists() and test_cache.exists()):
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
        train_features = encoder_for_cache.encode_paths(
            [record.path for record in train_images[: args.limit]]
        )
        train_dino = train_features
    else:
        train_features = cache_encoder_features(
            train_cache,
            encoder_for_cache,
            [record.path for record in train_images],
            expected_n=len(train_images),
            expected_dim=int(encoder_cfg["feature_dim"]),
        )
        train_dino = train_features
        if args.limit is not None:
            train_features = train_features[: args.limit]
            train_dino = train_dino[: args.limit]
    test_features = cache_encoder_features(
        test_cache,
        encoder_for_cache,
        [record.path for record in test_images],
        expected_n=len(test_images),
        expected_dim=int(encoder_cfg["feature_dim"]),
    )
    if args.limit is not None and train_features.shape[0] < int(
        config["image_features"]["pca_dim"]
    ):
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

    times_ms = times_to_ms(
        paired.train.eeg.times_s,
        float(config["eeg"]["time_unit_seconds_if_max_abs_below"]),
    )
    window_mask = window_mask_from_times(
        times_ms,
        float(config["eeg"]["window_start_ms"]),
        float(config["eeg"]["window_end_ms"]),
    )

    source = build_network(config)
    eval_batch = int(config["teaching"]["eval_batch_size"])
    seed = int(config["seed"])
    n_steps = int(config["dish"]["n_steps"])
    normalize = bool(config["teaching"]["normalize_spikes"])
    recover_first = bool(config["teaching"]["recover_photo_numbers_first"])

    print("scoring no-dish control", flush=True)
    nodish = score_readout(train_x, test_x, train_avg, test_avg, window_mask, config)

    print("scoring untaught dish", flush=True)
    untaught_dish = build_teachable_dish(config, source).to(_device(config))
    untaught_train_counts = spike_counts(untaught_dish, train_x, eval_batch, seed)
    untaught_test_counts = spike_counts(untaught_dish, test_x, eval_batch, seed + 17)
    untaught_train, untaught_test, spike_fit_split = prepare_spike_features(
        untaught_train_counts, untaught_test_counts, n_steps, normalize
    )
    untaught = score_readout(
        untaught_train, untaught_test, train_avg, test_avg, window_mask, config
    )
    untaught_recovery = score_photo_recovery(
        untaught_train, untaught_test, train_x, test_x, config
    )

    eeg_teacher, _ = _standardize_teacher(train_y64)
    shuffled_teacher = shuffled_training_targets(eeg_teacher, seed)
    dino_teacher, _ = _standardize_teacher(train_dino)
    photo_teacher, _ = _standardize_teacher(train_x)

    recovered = None
    recovered_recovery = None
    recovered_loss = None
    if recover_first:
        print("teaching dish to recover the 64 photo numbers", flush=True)
        recovered = teach_dish(
            config,
            source,
            train_x,
            photo_teacher,
            "photo_numbers",
            epochs=int(config["teaching"]["input_epochs"]),
        )
        recovered_train_counts = spike_counts(
            recovered.dish, train_x, eval_batch, seed
        )
        recovered_test_counts = spike_counts(
            recovered.dish, test_x, eval_batch, seed + 17
        )
        recovered_train, recovered_test, recovered_spike_split = (
            prepare_spike_features(
                recovered_train_counts,
                recovered_test_counts,
                n_steps,
                normalize,
            )
        )
        recovered_recovery = score_photo_recovery(
            recovered_train, recovered_test, train_x, test_x, config
        )
        recovered_loss = recovered.epoch_losses[-1]
        print(
            "photo-number recovery held-out r "
            f"{recovered_recovery['held_out_mean_r']:.4f} "
            f"(untaught {untaught_recovery['held_out_mean_r']:.4f})",
            flush=True,
        )
        if recovered_spike_split != spike_fit_split and normalize:
            raise RuntimeError("Spike normalizer split changed after recovery teaching")

    def _start_dish():
        if recovered is None:
            return None
        return clone_taught_dish(config, source, recovered.dish)

    print("teaching dish with EEG", flush=True)
    eeg_taught = teach_dish(
        config, source, train_x, eeg_teacher, "eeg", start_dish=_start_dish()
    )
    print("teaching dish with shuffled EEG", flush=True)
    shuffled_taught = teach_dish(
        config,
        source,
        train_x,
        shuffled_teacher,
        "eeg_shuffled",
        start_dish=_start_dish(),
    )
    print("teaching dish with DINOv3 features", flush=True)
    dino_taught = teach_dish(
        config, source, train_x, dino_teacher, "dinov3", start_dish=_start_dish()
    )

    taught_runs = {}
    for name, result in (
        ("eeg_taught", eeg_taught),
        ("shuffled_taught", shuffled_taught),
        ("dino_taught", dino_taught),
    ):
        train_counts = spike_counts(result.dish, train_x, eval_batch, seed)
        test_counts = spike_counts(result.dish, test_x, eval_batch, seed + 17)
        train_spikes, test_spikes, taught_spike_split = prepare_spike_features(
            train_counts, test_counts, n_steps, normalize
        )
        taught_runs[name] = score_readout(
            train_spikes, test_spikes, train_avg, test_avg, window_mask, config
        )
        recovery = score_photo_recovery(
            train_spikes, test_spikes, train_x, test_x, config
        )
        taught_runs[name]["teacher_fit_split"] = result.fit_split_
        taught_runs[name]["teacher_n_samples_fit"] = result.n_samples_fit_
        taught_runs[name]["final_train_loss"] = result.epoch_losses[-1]
        taught_runs[name]["mean_train_spikes"] = float(train_counts.mean())
        taught_runs[name]["photo_recovery_r"] = recovery["held_out_mean_r"]
        taught_runs[name]["spike_fit_split"] = taught_spike_split
        taught_runs[name]["teaching_spike_fit_split"] = result.spike_fit_split_

    figures_dir = resolve_path(config, "figures_dir")
    extra_dir = Path(args.figures_dir) if args.figures_dir else None
    fig_cfg = config["figures"]
    dpi = int(fig_cfg["dpi"])
    plot_comparison(
        times_ms,
        [
            ("no dish", nodish["scores"], "#2e7d32"),
            ("untaught dish", untaught["scores"], "#6b6b6b"),
            ("EEG-taught dish", taught_runs["eeg_taught"]["scores"], "#1f4e79"),
            ("DINOv3-taught dish", taught_runs["dino_taught"]["scores"], "#8a5a00"),
            ("shuffled-teacher dish", taught_runs["shuffled_taught"]["scores"], "#8b1e3f"),
        ],
        window_mask,
        figures_dir / fig_cfg["comparison_filename"],
        dpi,
    )
    plot_accuracy(
        times_ms,
        taught_runs["eeg_taught"]["scores"],
        window_mask,
        "Held-out photos: EEG predicted from EEG-taught dish spikes",
        figures_dir / fig_cfg["taught_accuracy_filename"],
        dpi,
        color="#1f4e79",
    )
    plot_accuracy(
        times_ms,
        taught_runs["shuffled_taught"]["scores"],
        window_mask,
        "Held-out photos: dish taught with shuffled EEG answers",
        figures_dir / fig_cfg["shuffled_filename"],
        dpi,
        color="#8b1e3f",
    )
    names = [
        fig_cfg["comparison_filename"],
        fig_cfg["taught_accuracy_filename"],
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
        "n_neurons": int(untaught_train.shape[1]),
        "held_out_by": "concept",
        "image_pca_fit_split": image_transform.fit_split_,
        "eeg_pca_fit_split": eeg_transform.fit_split_,
        "dino_teacher": config["teaching"]["dino_teacher"],
        "dino_teacher_note": (
            "Larger DINOv3 weights are not available here; "
            "the alternative teacher is DINOv3 ViT-S class tokens."
        ),
        "normalize_spikes": normalize,
        "recover_photo_numbers_first": recover_first,
        "input_epochs": int(config["teaching"]["input_epochs"]),
        "teacher_epochs": int(config["teaching"]["epochs"]),
        "spike_fit_split": spike_fit_split,
        "nodish_window_mean_r": nodish["window_mean_r"],
        "untaught_window_mean_r": untaught["window_mean_r"],
        "untaught_photo_recovery_r": untaught_recovery["held_out_mean_r"],
        "recovered_photo_recovery_r": (
            None
            if recovered_recovery is None
            else recovered_recovery["held_out_mean_r"]
        ),
        "recovered_final_train_loss": recovered_loss,
        "eeg_taught_window_mean_r": taught_runs["eeg_taught"]["window_mean_r"],
        "dino_taught_window_mean_r": taught_runs["dino_taught"]["window_mean_r"],
        "shuffled_taught_window_mean_r": taught_runs["shuffled_taught"]["window_mean_r"],
        "eeg_taught_photo_recovery_r": taught_runs["eeg_taught"]["photo_recovery_r"],
        "dino_taught_photo_recovery_r": taught_runs["dino_taught"]["photo_recovery_r"],
        "shuffled_taught_photo_recovery_r": taught_runs["shuffled_taught"][
            "photo_recovery_r"
        ],
        "eeg_taught_minus_untaught": (
            taught_runs["eeg_taught"]["window_mean_r"] - untaught["window_mean_r"]
        ),
        "eeg_taught_minus_nodish": (
            taught_runs["eeg_taught"]["window_mean_r"] - nodish["window_mean_r"]
        ),
        "eeg_taught_minus_shuffled_taught": (
            taught_runs["eeg_taught"]["window_mean_r"]
            - taught_runs["shuffled_taught"]["window_mean_r"]
        ),
        "untaught_mean_train_spikes": float(untaught_train_counts.mean()),
        "eeg_taught_mean_train_spikes": taught_runs["eeg_taught"]["mean_train_spikes"],
        "eeg_taught_final_train_loss": taught_runs["eeg_taught"]["final_train_loss"],
        "shuffled_taught_final_train_loss": taught_runs["shuffled_taught"][
            "final_train_loss"
        ],
        "dino_taught_final_train_loss": taught_runs["dino_taught"]["final_train_loss"],
        "teaching_fit_split": eeg_taught.fit_split_,
        "teaching_spike_fit_split": eeg_taught.spike_fit_split_,
        "ridge_fit_split": taught_runs["eeg_taught"]["fit_split"],
    }
    results_dir = resolve_path(config, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "milestone3_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
