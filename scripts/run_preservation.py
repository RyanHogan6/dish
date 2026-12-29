#!/usr/bin/env python3
"""Ask whether the dish, a trivial stimulus, or a reservoir keeps the pulse code."""

from __future__ import annotations

import argparse
import copy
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
from src.data.splits import official_split
from src.data.things_eeg2 import load_things_eeg2
from src.encoders.factory import build_encoder
from src.metrics import mean_feature_r
from src.network import build_network
from src.readout import fit_ridge
from src.reservoir import EchoStateReservoir
from src.spatiotemporal import (
    cache_patch_maps,
    fit_dino_code_transform,
    fit_site_pulse_transform,
    flatten_binned_spikes,
    flatten_pulses,
)


def _guard_no_standins(config: dict) -> None:
    if config["dataset"]["name"] != "things-eeg2":
        raise RuntimeError(
            "The preservation suite must use THINGS-EEG2, not a stand-in dataset"
        )


def score_recovery(train_x, test_x, train_y, test_y, config):
    model = fit_ridge(train_x, train_y, config)
    pred = model.predict(test_x)
    return {
        "held_out_mean_r": mean_feature_r(pred, test_y),
        "fit_split": model.fit_split_,
        "n_samples_fit": model.n_samples_fit_,
    }


def plot_bars(labels, values, title, ylabel, out_path, dpi, color):
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.bar(labels, values, color=color)
    ax.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def _load_maps(config, cache_dir, train_images, test_images, pool_rows, pool_cols, cache_name, limit):
    encoder_cfg = config["encoder"]
    train_cache = cache_dir / f"train_{cache_name}"
    test_cache = cache_dir / f"test_{cache_name}"
    expected_train_n = len(train_images) if limit is None else min(limit, len(train_images))
    encoder = None

    def _encode(images, cache_path, expected_n, write_cache):
        nonlocal encoder
        if cache_path.exists() and write_cache:
            cached = np.load(cache_path)
            if cached.shape == (
                expected_n if write_cache and limit is None else cached.shape[0],
                pool_rows,
                pool_cols,
                int(encoder_cfg["feature_dim"]),
            ) and (limit is None or cached.shape[0] >= expected_n):
                return cached[:expected_n]
        if encoder is None:
            encoder = build_encoder(config)
        maps = encoder.encode_mid_patch_maps(
            [record.path for record in images[:expected_n]],
            layer_index=int(encoder_cfg["mid_layer_index"]),
            pool_rows=pool_rows,
            pool_cols=pool_cols,
        )
        if write_cache and limit is None:
            cache_patch_maps(
                cache_path,
                encoder,
                [record.path for record in images],
                (
                    len(images),
                    pool_rows,
                    pool_cols,
                    int(encoder_cfg["feature_dim"]),
                ),
                int(encoder_cfg["mid_layer_index"]),
                pool_rows,
                pool_cols,
            )
            return np.load(cache_path)
        return maps

    train_maps = _encode(
        train_images,
        train_cache,
        expected_train_n,
        write_cache=limit is None,
    )
    test_maps = _encode(
        test_images,
        test_cache,
        len(test_images),
        write_cache=True,
    )
    encoder_name = str(encoder_cfg["name"])
    encoder_model_id = str(encoder_cfg["model_id"])
    return train_maps, test_maps, encoder_name, encoder_model_id


def _apply_condition(config, condition):
    cfg = copy.deepcopy(config)
    dish = cfg["dish"]
    stim = cfg["stimulus"]
    for key in (
        "pulse_amplitude",
        "noise_exc",
        "noise_inh",
        "max_rate_hz",
        "response_steps",
    ):
        if key in condition:
            dish[key] = condition[key]
    if int(condition.get("n_sites", stim["n_sites"])) == 16:
        stim["n_sites"] = int(stim["n_sites_16"])
        stim["pool_rows"] = int(stim["pool_rows_16"])
        stim["pool_cols"] = int(stim["pool_cols_16"])
        stim["stim_pad_indices"] = list(stim["stim_pad_indices_16"])
        cfg["encoder"]["cache_filename"] = cfg["encoder"]["cache_filename_16"]
    return cfg


def _simulate(config, train_pulses, test_pulses, record_mode):
    dish = build_network(config)
    dish_cfg = config["dish"]
    stim_cfg = config["stimulus"]
    kwargs = dict(
        batch_size=int(dish_cfg["batch_size"]),
        stim_pad_indices=np.asarray(stim_cfg["stim_pad_indices"], dtype=np.int64),
        warmup_steps=int(dish_cfg["warmup_steps"]),
        frame_steps=int(dish_cfg["frame_steps"]),
        response_steps=int(dish_cfg["response_steps"]),
        n_bins=int(dish_cfg["n_bins"]),
        record_mode=record_mode,
    )
    train_binned = dish.transform_spatiotemporal(train_pulses, **kwargs)
    test_binned = dish.transform_spatiotemporal(test_pulses, **kwargs)
    return flatten_binned_spikes(train_binned), flatten_binned_spikes(test_binned)


def _trivial_patterns(n_patterns, n_frames, n_sites):
    patterns = np.zeros((n_patterns, n_frames, n_sites), dtype=np.float32)
    for index in range(n_patterns):
        patterns[index, :, index % n_sites] = 1.0
        patterns[index, index % n_frames, :] = np.maximum(
            patterns[index, index % n_frames, :], 0.75
        )
    return patterns


def _repeat_patterns(patterns, repeats):
    labels = np.repeat(np.arange(patterns.shape[0]), repeats)
    pulses = np.repeat(patterns, repeats, axis=0)
    one_hot = np.eye(patterns.shape[0], dtype=np.float32)[labels]
    return pulses, one_hot, labels


def run_trivial(config):
    spec = config["preservation"]
    stim = config["stimulus"]
    patterns = _trivial_patterns(
        int(spec["trivial_n_patterns"]),
        int(stim["n_frames"]),
        int(stim["n_sites"]),
    )
    train_pulses, train_y, _ = _repeat_patterns(
        patterns, int(spec["trivial_repeats_train"])
    )
    test_pulses, test_y, test_labels = _repeat_patterns(
        patterns, int(spec["trivial_repeats_test"])
    )
    pulse_score = score_recovery(
        flatten_pulses(train_pulses),
        flatten_pulses(test_pulses),
        train_y,
        test_y,
        config,
    )
    train_spikes, test_spikes = _simulate(
        config, train_pulses, test_pulses, record_mode="both"
    )
    dish_score = score_recovery(train_spikes, test_spikes, train_y, test_y, config)
    dish_pred = fit_ridge(train_spikes, train_y, config).predict(test_spikes)
    dish_acc = float(np.mean(np.argmax(dish_pred, axis=1) == test_labels))
    pulse_pred = fit_ridge(
        flatten_pulses(train_pulses), train_y, config
    ).predict(flatten_pulses(test_pulses))
    pulse_acc = float(np.mean(np.argmax(pulse_pred, axis=1) == test_labels))
    chance = 1.0 / patterns.shape[0]
    return {
        "pulse_accuracy": pulse_acc,
        "dish_accuracy": dish_acc,
        "chance_accuracy": chance,
        "pulse_label_r": pulse_score["held_out_mean_r"],
        "dish_label_r": dish_score["held_out_mean_r"],
        "dish_separates_trivial_stimuli": bool(dish_acc > chance + 0.2),
        "fit_split": dish_score["fit_split"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "preservation.yaml"))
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
    train_images, test_images = official_split(dataset)
    cache_dir = resolve_path(config, "cache_dir")
    if args.limit is not None and args.limit < int(config["image_features"]["pca_dim"]):
        raise ValueError(
            f"--limit ({args.limit}) must be >= image_features.pca_dim "
            f"({config['image_features']['pca_dim']})"
        )

    print("loading 8-site DINOv3 patch maps", flush=True)
    train_maps, test_maps, encoder_name, encoder_model_id = _load_maps(
        config,
        cache_dir,
        train_images,
        test_images,
        int(config["stimulus"]["pool_rows"]),
        int(config["stimulus"]["pool_cols"]),
        str(config["encoder"]["cache_filename"]),
        args.limit,
    )
    pulse_transform = fit_site_pulse_transform(train_maps, config)
    dino_transform = fit_dino_code_transform(train_maps, config)
    train_pulses = pulse_transform.transform(train_maps)
    test_pulses = pulse_transform.transform(test_maps)
    train_dino = dino_transform.transform(train_maps)
    test_dino = dino_transform.transform(test_maps)
    train_pulse_x = flatten_pulses(train_pulses)
    test_pulse_x = flatten_pulses(test_pulses)

    print("trivial stimulus control", flush=True)
    trivial = run_trivial(config)

    print("echo-state reservoir comparison", flush=True)
    reservoir = EchoStateReservoir(
        n_inputs=int(config["stimulus"]["n_sites"]),
        config=config,
        seed=int(config["seed"]),
    )
    train_res = reservoir.transform(train_pulses)
    test_res = reservoir.transform(test_pulses)
    reservoir_pulse = score_recovery(
        train_res, test_res, train_pulse_x, test_pulse_x, config
    )
    reservoir_dino = score_recovery(train_res, test_res, train_dino, test_dino, config)
    pulse_dino = score_recovery(
        train_pulse_x, test_pulse_x, train_dino, test_dino, config
    )

    maps16 = None
    sweep_rows = []
    print("dish preservation sweep", flush=True)
    for condition in config["preservation"]["sweep"]:
        name = str(condition["name"])
        print(f"sweep {name}", flush=True)
        cfg = _apply_condition(config, condition)
        if int(cfg["stimulus"]["n_sites"]) == 16:
            if maps16 is None:
                print("loading 16-site DINOv3 patch maps", flush=True)
                maps16 = _load_maps(
                    cfg,
                    cache_dir,
                    train_images,
                    test_images,
                    int(cfg["stimulus"]["pool_rows"]),
                    int(cfg["stimulus"]["pool_cols"]),
                    str(cfg["encoder"]["cache_filename"]),
                    args.limit,
                )
            train_maps_c, test_maps_c = maps16[0], maps16[1]
            pulse_c = fit_site_pulse_transform(train_maps_c, cfg)
            dino_c = fit_dino_code_transform(train_maps_c, cfg)
            train_pulses_c = pulse_c.transform(train_maps_c)
            test_pulses_c = pulse_c.transform(test_maps_c)
            train_dino_c = dino_c.transform(train_maps_c)
            test_dino_c = dino_c.transform(test_maps_c)
        else:
            train_pulses_c, test_pulses_c = train_pulses, test_pulses
            train_dino_c, test_dino_c = train_dino, test_dino
        train_spikes, test_spikes = _simulate(
            cfg,
            train_pulses_c,
            test_pulses_c,
            record_mode=str(condition["record_mode"]),
        )
        pulse_rec = score_recovery(
            train_spikes,
            test_spikes,
            flatten_pulses(train_pulses_c),
            flatten_pulses(test_pulses_c),
            cfg,
        )
        dino_rec = score_recovery(
            train_spikes, test_spikes, train_dino_c, test_dino_c, cfg
        )
        sweep_rows.append(
            {
                "name": name,
                "record_mode": str(condition["record_mode"]),
                "n_sites": int(cfg["stimulus"]["n_sites"]),
                "pulse_recovery_r": pulse_rec["held_out_mean_r"],
                "dino_recovery_r": dino_rec["held_out_mean_r"],
                "fit_split": pulse_rec["fit_split"],
                "n_features": int(train_spikes.shape[1]),
            }
        )

    best = max(sweep_rows, key=lambda row: row["pulse_recovery_r"])
    gate = float(config["preservation"]["teaching_gate_pulse_recovery_r"])
    teaching_ran = False
    teaching_reason = (
        "Teaching stayed off because no dish condition recovered the pulse "
        f"code above r={gate}."
    )
    if best["pulse_recovery_r"] > gate:
        teaching_reason = (
            "A dish condition recovered the pulse code above the teaching gate, "
            "but this suite records that gate result and does not start a new "
            "teacher until the preserved code is the one being taught."
        )

    figures_dir = resolve_path(config, "figures_dir")
    extra_dir = Path(args.figures_dir) if args.figures_dir else None
    fig_cfg = config["figures"]
    dpi = int(fig_cfg["dpi"])
    plot_bars(
        [row["name"] for row in sweep_rows],
        [row["pulse_recovery_r"] for row in sweep_rows],
        "Held-out photos: can dish spikes recover the pulse code?",
        "Mean Pearson r",
        figures_dir / fig_cfg["sweep_filename"],
        dpi,
        "#1f4e79",
    )
    plot_bars(
        ["pulses", "reservoir", "best dish"],
        [
            pulse_dino["held_out_mean_r"],
            reservoir_dino["held_out_mean_r"],
            best["dino_recovery_r"],
        ],
        "Held-out photos: recover the DINO code",
        "Mean Pearson r",
        figures_dir / fig_cfg["compare_filename"],
        dpi,
        "#2e7d32",
    )
    plot_bars(
        ["pulses", "dish spikes", "chance"],
        [
            trivial["pulse_accuracy"],
            trivial["dish_accuracy"],
            trivial["chance_accuracy"],
        ],
        "Trivial stimulus: can spikes tell the patterns apart?",
        "Held-out accuracy",
        figures_dir / fig_cfg["trivial_filename"],
        dpi,
        "#8a5a00",
    )
    names = [
        fig_cfg["sweep_filename"],
        fig_cfg["compare_filename"],
        fig_cfg["trivial_filename"],
    ]
    if extra_dir is not None:
        extra_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            (extra_dir / name).write_bytes((figures_dir / name).read_bytes())

    summary = {
        "encoder": encoder_name,
        "model_id": encoder_model_id,
        "feature": config["encoder"]["feature"],
        "n_train": int(train_maps.shape[0]),
        "n_test": int(test_maps.shape[0]),
        "held_out_by": "concept",
        "pulse_pca_fit_split": pulse_transform.fit_split_,
        "dino_pca_fit_split": dino_transform.fit_split_,
        "trivial_pulse_accuracy": trivial["pulse_accuracy"],
        "trivial_dish_accuracy": trivial["dish_accuracy"],
        "trivial_chance_accuracy": trivial["chance_accuracy"],
        "trivial_dish_separates_stimuli": trivial["dish_separates_trivial_stimuli"],
        "pulse_dino_recovery_r": pulse_dino["held_out_mean_r"],
        "reservoir_pulse_recovery_r": reservoir_pulse["held_out_mean_r"],
        "reservoir_dino_recovery_r": reservoir_dino["held_out_mean_r"],
        "sweep": sweep_rows,
        "best_sweep_name": best["name"],
        "best_sweep_pulse_recovery_r": best["pulse_recovery_r"],
        "best_sweep_dino_recovery_r": best["dino_recovery_r"],
        "dish_preserves_pulse_code": bool(best["pulse_recovery_r"] > gate),
        "teaching_ran": teaching_ran,
        "teaching_reason": teaching_reason,
        "ridge_fit_split": "train",
        "untaught": True,
    }
    results_dir = resolve_path(config, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "preservation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
