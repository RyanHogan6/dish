#!/usr/bin/env python3
"""Can the dish carry a picture from the left quarter to the right? Validation only."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adapter import TwoLayerPulseAdapter, maps_to_sites
from src.config import load_config, resolve_path
from src.data.splits import held_out_concepts_from_training, official_split
from src.data.things_eeg2 import load_things_eeg2
from src.metrics import mean_feature_r
from src.network import build_network
from src.spatiotemporal import fit_dino_code_transform
from scripts.run_noise_wiring import _fit_alpha, _score_with_alpha, _val_concepts

LEFT_PADS = [8, 9, 24, 25, 40, 41, 56, 57]
TARGET_FIRING = 2.0
FIRING_TOLERANCE = 0.15


def _dish_cfg(base, noise_seed: int, pulse_amplitude: float, recurrent: bool):
    cfg = copy.deepcopy(base)
    cfg["seed"] = 0
    cfg["noise_seed"] = int(noise_seed)
    cfg["dish"]["pulse_mode"] = "amplitude"
    cfg["dish"]["pulse_amplitude"] = float(pulse_amplitude)
    cfg["dish"]["stagger_steps"] = 0
    cfg["dish"]["max_rate_hz"] = 80
    cfg["dish"]["recurrent"] = bool(recurrent)
    cfg["dish"]["membrane_noise"] = True
    cfg["dish"]["membrane_noise_scale"] = 1.0
    return cfg


def _column_index(cols: range) -> np.ndarray:
    index = []
    for row in range(16):
        for col in cols:
            index.append(row * 16 + col)
    return np.asarray(index, dtype=np.int64)


def _groups() -> dict[str, np.ndarray]:
    return {
        "left": _column_index(range(0, 4)),
        "center": _column_index(range(6, 10)),
        "right": _column_index(range(12, 16)),
    }


def _strips() -> list[tuple[str, np.ndarray, float]]:
    strips = []
    for start in range(0, 16, 2):
        cols = range(start, start + 2)
        x = float(np.mean([col / 15.0 for col in cols]))
        strips.append((f"cols_{start}_{start + 1}", _column_index(cols), x))
    return strips


def _apply_middle_cut(dish) -> None:
    cols = np.arange(dish.config.n_neurons) % 16
    left = cols < 8
    crossing = left[:, None] != left[None, :]
    dish.W = dish.W.copy()
    dish.W[crossing] = 0.0


def _simulate(cfg, pulses, pads, cut: str):
    dish = build_network(cfg)
    if cut == "middle_cut":
        _apply_middle_cut(dish)
    binned = dish.transform_spatiotemporal(
        pulses,
        batch_size=int(cfg["dish"]["batch_size"]),
        stim_pad_indices=np.asarray(pads, dtype=np.int64),
        warmup_steps=int(cfg["dish"]["warmup_steps"]),
        frame_steps=int(cfg["dish"]["frame_steps"]),
        response_steps=int(cfg["dish"]["response_steps"]),
        n_bins=int(cfg["dish"]["n_bins"]),
        record_mode="both",
    )
    return binned.astype(np.float32)


def _group_features(binned: np.ndarray, cells: np.ndarray) -> np.ndarray:
    return binned[:, :, cells].reshape(binned.shape[0], -1)


def _adapter_pulses(adapter, sites, device) -> np.ndarray:
    adapter.eval()
    chunks = []
    tensor = torch.from_numpy(np.asarray(sites, dtype=np.float32))
    with torch.no_grad():
        for start in range(0, tensor.shape[0], 256):
            chunks.append(adapter(tensor[start : start + 256].to(device)).cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def _layout(config) -> dict:
    dish = build_network(_dish_cfg(config, 11, 36.0, True))
    pads = []
    for pad in LEFT_PADS:
        coupling = dish.coupling[pad]
        grid = coupling.reshape(16, 16)
        reach_cols = [
            int(col)
            for col in range(16)
            if float(grid[:, col].max()) >= 0.01
        ]
        pads.append(
            {
                "pad": int(pad),
                "pad_row": int(pad // 8),
                "pad_col": int(pad % 8),
                "x": float(dish.pad_positions[pad, 1]),
                "y": float(dish.pad_positions[pad, 0]),
                "max_coupling_right_quarter": float(grid[:, 12:].max()),
                "columns_with_coupling_at_least_0.01": reach_cols,
                "column_mean_coupling": [float(v) for v in grid.mean(axis=0)],
            }
        )
    return {
        "pads": pads,
        "left_columns": [0, 1, 2, 3],
        "center_columns": [6, 7, 8, 9],
        "right_columns": [12, 13, 14, 15],
        "middle_cut_between_columns": [7, 8],
        "pad_spread": float(config["dish"]["pad_spread"]),
    }


def _score_features(fit_x, val_x, fit_y, val_y, config) -> dict:
    alpha, _ = _fit_alpha(fit_x, fit_y, val_x, val_y, config)
    score = _score_with_alpha(fit_x, fit_y, val_x, val_y, alpha, config)
    return {"val_dino_r": float(score), "alpha": float(alpha)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "adapter.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.limit is not None:
        raise RuntimeError("This carry test uses the validation split, not --limit")
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = resolve_path(config, "results_dir")
    figures_dir = resolve_path(config, "figures_dir")
    figures_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_things_eeg2(config)
    train_images, _ = official_split(dataset)
    cache_dir = resolve_path(config, "cache_dir")
    train_maps = np.load(cache_dir / f"train_{config['encoder']['cache_filename']}")
    dino_transform = fit_dino_code_transform(train_maps, config)
    train_dino = dino_transform.transform(train_maps)
    train_sites = maps_to_sites(train_maps, int(config["stimulus"]["n_sites"]))
    val_concepts = _val_concepts(train_images, int(config["adapter"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)

    adapter_path = results_dir / "stage3" / "nodish_seed0.pt"
    if not adapter_path.exists():
        raise FileNotFoundError(f"Frozen no-dish adapter missing: {adapter_path}")
    adapter = TwoLayerPulseAdapter(
        train_sites.shape[2],
        int(config["stimulus"]["n_frames"]),
        int(config["adapter"]["stage2_hidden"]),
    ).to(device)
    adapter.load_state_dict(torch.load(adapter_path, map_location=device))
    pulses = _adapter_pulses(adapter, train_sites, device)
    flat_pulses = pulses.reshape(pulses.shape[0], -1)

    print("reference: no-dish adapter pulses alone", flush=True)
    reference = _score_features(
        flat_pulses[fit_idx],
        flat_pulses[val_idx],
        train_dino[fit_idx],
        train_dino[val_idx],
        config,
    )
    print(f"  pulse-only val dino {reference['val_dino_r']:.4f}", flush=True)

    layout = _layout(config)
    print("layout", json.dumps(layout, indent=2), flush=True)

    print("measure firing with left-quarter sites at amplitude 36", flush=True)
    probe = _simulate(_dish_cfg(config, 11, 36.0, True), pulses[val_idx], LEFT_PADS, "normal")
    firing_36 = float(probe.mean())
    pulse_amplitude = 36.0
    retuned = False
    print(f"  firing at 36.0: {firing_36:.3f}", flush=True)
    if abs(firing_36 - TARGET_FIRING) > FIRING_TOLERANCE:
        best_amp = 36.0
        best_gap = abs(firing_36 - TARGET_FIRING)
        for amp in (24.0, 28.0, 32.0, 40.0, 44.0, 48.0, 56.0):
            trial = _simulate(
                _dish_cfg(config, 11, amp, True), pulses[val_idx], LEFT_PADS, "normal"
            )
            fire = float(trial.mean())
            print(f"  firing at {amp:.1f}: {fire:.3f}", flush=True)
            gap = abs(fire - TARGET_FIRING)
            if gap < best_gap:
                best_gap = gap
                best_amp = amp
        pulse_amplitude = float(best_amp)
        retuned = True
        print(f"  froze pulse amplitude at {pulse_amplitude:.1f}", flush=True)

    groups = _groups()
    strips = _strips()
    noise_seeds = [int(v) for v in config["adapter"]["audit_noise_seeds"]]
    conditions = [
        ("normal", True, "normal"),
        ("connections_off", False, "normal"),
        ("middle_cut", True, "middle_cut"),
    ]
    rows = []
    strip_rows = []
    for condition, recurrent, cut in conditions:
        for noise_seed in noise_seeds:
            print(f"simulate {condition} noise {noise_seed}", flush=True)
            cfg = _dish_cfg(config, noise_seed, pulse_amplitude, recurrent)
            fit_binned = _simulate(cfg, pulses[fit_idx], LEFT_PADS, cut)
            val_binned = _simulate(cfg, pulses[val_idx], LEFT_PADS, cut)
            for name, cells in groups.items():
                scored = _score_features(
                    _group_features(fit_binned, cells),
                    _group_features(val_binned, cells),
                    train_dino[fit_idx],
                    train_dino[val_idx],
                    cfg,
                )
                firing = float(val_binned[:, :, cells].mean())
                rows.append(
                    {
                        "condition": condition,
                        "noise_seed": noise_seed,
                        "group": name,
                        "val_dino_r": scored["val_dino_r"],
                        "firing_rate": firing,
                        "alpha": scored["alpha"],
                    }
                )
                print(
                    f"  {name} dino {scored['val_dino_r']:.4f} fire {firing:.3f}",
                    flush=True,
                )
            stim_x = float(np.mean([pad["x"] for pad in layout["pads"]]))
            for name, cells, x in strips:
                scored = _score_features(
                    _group_features(fit_binned, cells),
                    _group_features(val_binned, cells),
                    train_dino[fit_idx],
                    train_dino[val_idx],
                    cfg,
                )
                strip_rows.append(
                    {
                        "condition": condition,
                        "noise_seed": noise_seed,
                        "strip": name,
                        "distance": abs(x - stim_x),
                        "val_dino_r": scored["val_dino_r"],
                    }
                )

    def _mean(condition, group, key):
        chosen = [
            row[key]
            for row in rows
            if row["condition"] == condition and row["group"] == group
        ]
        return float(np.mean(chosen))

    summary_groups = []
    for condition, _, _ in conditions:
        for group in ("left", "center", "right"):
            summary_groups.append(
                {
                    "condition": condition,
                    "group": group,
                    "mean_val_dino_r": _mean(condition, group, "val_dino_r"),
                    "mean_firing_rate": _mean(condition, group, "firing_rate"),
                }
            )

    plot_path = figures_dir / "side-carry-recovery.png"
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for condition, _, _ in conditions:
        distances = []
        scores = []
        for name, _, _ in strips:
            chosen = [
                row
                for row in strip_rows
                if row["condition"] == condition and row["strip"] == name
            ]
            distances.append(float(np.mean([row["distance"] for row in chosen])))
            scores.append(float(np.mean([row["val_dino_r"] for row in chosen])))
        ax.plot(distances, scores, marker="o", label=condition)
    ax.axhline(0.173, color="0.4", linestyle="--", linewidth=1)
    ax.set_xlabel("Distance from stimulation sites")
    ax.set_ylabel("Validation DINOv3 recovery")
    ax.set_title("Picture recovery against distance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_path, dpi=int(config["figures"]["dpi"]))
    plt.close(fig)

    right_normal = _mean("normal", "right", "val_dino_r")
    right_off = _mean("connections_off", "right", "val_dino_r")
    right_cut = _mean("middle_cut", "right", "val_dino_r")
    elapsed = time.time() - started
    summary = {
        "experiment": "side_carry",
        "wiring_seed": 0,
        "adapter": "stage3_nodish_seed0",
        "test_photos_used": False,
        "reference_pulse_only_val_dino_r": reference["val_dino_r"],
        "layout": layout,
        "firing_at_amplitude_36": firing_36,
        "pulse_amplitude": pulse_amplitude,
        "retuned_pulse_amplitude": retuned,
        "rows": rows,
        "strip_rows": strip_rows,
        "group_summary": summary_groups,
        "right_normal": right_normal,
        "right_connections_off": right_off,
        "right_middle_cut": right_cut,
        "passed": bool(
            right_normal >= 0.173 and abs(right_off) < 0.05 and abs(right_cut) < 0.05
        ),
        "plot": str(plot_path),
        "seconds": elapsed,
        "gpu_cost_usd": elapsed * float(config["adapter"]["a10_usd_per_sec"]),
        "middle_cut_rule": "Remove only connections whose source and target lie on opposite sides of the vertical midline.",
    }
    (results_dir / "side_carry_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
