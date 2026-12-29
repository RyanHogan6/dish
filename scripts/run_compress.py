#!/usr/bin/env python3
"""Can the frozen dish compress a 256-value input? Validation photos only."""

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
from PIL import Image
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data.splits import held_out_concepts_from_training, official_split
from src.data.things_eeg2 import load_things_eeg2
from src.network import build_network
from src.spatiotemporal import fit_dino_code_transform
from scripts.run_noise_wiring import _fit_alpha, _score_with_alpha, _val_concepts

SITE_PADS = (
    list(range(0, 8))
    + list(range(16, 24))
    + list(range(32, 40))
    + list(range(48, 56))
)
K_VALUES = (16, 32, 64, 128)
N_DRAWS = 20
TARGET_FIRING = 2.0
AMP_GRID = (8.0, 12.0, 16.0, 22.0, 28.0, 36.0, 44.0, 52.0, 64.0)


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


def _simulate_totals(cfg, pulses):
    dish = build_network(cfg)
    binned = dish.transform_spatiotemporal(
        pulses,
        batch_size=int(cfg["dish"]["batch_size"]),
        stim_pad_indices=np.asarray(SITE_PADS, dtype=np.int64),
        warmup_steps=int(cfg["dish"]["warmup_steps"]),
        frame_steps=int(cfg["dish"]["frame_steps"]),
        response_steps=int(cfg["dish"]["response_steps"]),
        n_bins=int(cfg["dish"]["n_bins"]),
        record_mode="both",
    )
    firing = float(binned.mean())
    totals = binned.sum(axis=1).astype(np.float32)
    return totals, firing


def _thumb16(path: Path) -> np.ndarray:
    image = Image.open(path).convert("L").resize((16, 16), Image.Resampling.BOX)
    array = np.asarray(image, dtype=np.float32) / 255.0
    image.close()
    return array.reshape(-1)


def _to_pulses(values_01: np.ndarray) -> np.ndarray:
    framed = values_01.reshape(values_01.shape[0], 8, 32)
    return framed.astype(np.float32)


def _scale_train(train_x: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = train_x.min(axis=0)
    hi = train_x.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    def apply(x):
        return np.clip((x - lo) / span, 0.0, 1.0).astype(np.float32)
    return apply(train_x), apply(other)


def _score(fit_x, val_x, fit_y, val_y, config) -> float:
    alpha, _ = _fit_alpha(fit_x, fit_y, val_x, val_y, config)
    return float(_score_with_alpha(fit_x, fit_y, val_x, val_y, alpha, config))


def _cell_draws(k: int) -> list[np.ndarray]:
    rng = np.random.default_rng(1000 + k)
    draws = []
    for _ in range(N_DRAWS):
        draws.append(np.sort(rng.choice(256, size=k, replace=False)))
    return draws


def _projections(k: int) -> list[np.ndarray]:
    rng = np.random.default_rng(2000 + k)
    mats = []
    for _ in range(N_DRAWS):
        mats.append(rng.normal(size=(256, k)).astype(np.float32) / np.sqrt(256))
    return mats


def _tune_amplitude(config, pulses_val) -> tuple[float, float, list[dict]]:
    rows = []
    best_amp = AMP_GRID[0]
    best_gap = 1e9
    best_fire = 0.0
    for amp in AMP_GRID:
        _, firing = _simulate_totals(_dish_cfg(config, 11, amp, True), pulses_val)
        gap = abs(firing - TARGET_FIRING)
        rows.append({"pulse_amplitude": amp, "firing_rate": firing})
        print(f"  amplitude {amp:.1f} firing {firing:.3f}", flush=True)
        if gap < best_gap:
            best_gap = gap
            best_amp = amp
            best_fire = firing
    return float(best_amp), float(best_fire), rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "adapter.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.limit is not None:
        raise RuntimeError("This compression test uses the validation split, not --limit")
    started = time.time()
    results_dir = resolve_path(config, "results_dir")
    figures_dir = resolve_path(config, "figures_dir")
    figures_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = results_dir / "compress"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_things_eeg2(config)
    train_images, _ = official_split(dataset)
    cache_dir = resolve_path(config, "cache_dir")
    train_maps = np.load(cache_dir / f"train_{config['encoder']['cache_filename']}")
    dino_transform = fit_dino_code_transform(train_maps, config)
    target = dino_transform.transform(train_maps)
    val_concepts = _val_concepts(train_images, int(config["adapter"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)

    flat_maps = train_maps.reshape(train_maps.shape[0], -1)
    input_pca = PCA(n_components=256, random_state=0)
    dino_256 = input_pca.fit_transform(flat_maps).astype(np.float32)

    thumbs = np.stack([_thumb16(record.path) for record in train_images], axis=0)
    pixel_mean = thumbs.mean(axis=0)
    pixel_std = thumbs.std(axis=0)
    pixel_std = np.where(pixel_std > 1e-6, pixel_std, 1.0)
    pixel_z = ((thumbs - pixel_mean) / pixel_std).astype(np.float32)

    inputs = {}
    for name, raw in (("dino", dino_256), ("pixels", pixel_z)):
        scaled, _ = _scale_train(raw, raw)
        inputs[name] = scaled

    noise_seeds = [int(v) for v in config["adapter"]["audit_noise_seeds"]]
    tuned = {}
    spike_bank = {}
    for name, values in inputs.items():
        pulses = _to_pulses(values)
        print(f"tune firing for {name}", flush=True)
        amp, fire, sweep = _tune_amplitude(config, pulses[val_idx])
        tuned[name] = {"pulse_amplitude": amp, "tune_firing": fire, "sweep": sweep}
        print(f"  froze {name} amplitude at {amp:.1f}", flush=True)
        for recurrent, label in ((True, "on"), (False, "off")):
            for noise_seed in noise_seeds:
                key = f"{name}_{label}_{noise_seed}"
                path = ckpt_dir / f"{key}.npz"
                if path.exists():
                    payload = np.load(path)
                    totals, firing = payload["totals"], float(payload["firing"])
                else:
                    print(f"simulate {key} amplitude {amp:.1f}", flush=True)
                    totals, firing = _simulate_totals(
                        _dish_cfg(config, noise_seed, amp, recurrent), pulses
                    )
                    np.savez(path, totals=totals, firing=np.asarray(firing))
                spike_bank[key] = {"totals": totals, "firing": firing}
                print(f"  firing {firing:.3f}", flush=True)

    rows = []
    for name, values in inputs.items():
        ref = _score(values[fit_idx], values[val_idx], target[fit_idx], target[val_idx], config)
        rows.append(
            {
                "input": name,
                "method": "reference_256",
                "k": 256,
                "draw": None,
                "noise_seed": None,
                "val_dino_r": ref,
            }
        )
        print(f"{name} reference 256: {ref:.4f}", flush=True)
        for k in K_VALUES:
            pca = PCA(n_components=k, random_state=0)
            fit_p = pca.fit_transform(values[fit_idx])
            val_p = pca.transform(values[val_idx])
            pca_score = _score(fit_p, val_p, target[fit_idx], target[val_idx], config)
            rows.append(
                {
                    "input": name,
                    "method": "pca",
                    "k": k,
                    "draw": None,
                    "noise_seed": None,
                    "val_dino_r": pca_score,
                }
            )
            for draw, matrix in enumerate(_projections(k)):
                proj_score = _score(
                    values[fit_idx] @ matrix,
                    values[val_idx] @ matrix,
                    target[fit_idx],
                    target[val_idx],
                    config,
                )
                rows.append(
                    {
                        "input": name,
                        "method": "random_projection",
                        "k": k,
                        "draw": draw,
                        "noise_seed": None,
                        "val_dino_r": proj_score,
                    }
                )
            for draw, cells in enumerate(_cell_draws(k)):
                for label in ("on", "off"):
                    for noise_seed in noise_seeds:
                        totals = spike_bank[f"{name}_{label}_{noise_seed}"]["totals"]
                        score = _score(
                            totals[fit_idx][:, cells],
                            totals[val_idx][:, cells],
                            target[fit_idx],
                            target[val_idx],
                            config,
                        )
                        rows.append(
                            {
                                "input": name,
                                "method": f"dish_{label}",
                                "k": k,
                                "draw": draw,
                                "noise_seed": noise_seed,
                                "val_dino_r": score,
                            }
                        )
            print(f"{name} finished k={k}", flush=True)

    def collect(input_name, method, k):
        return [
            row["val_dino_r"]
            for row in rows
            if row["input"] == input_name and row["method"] == method and row["k"] == k
        ]

    summary_rows = []
    checks = []
    for name in inputs:
        for k in K_VALUES:
            for method in ("dish_on", "dish_off", "pca", "random_projection"):
                vals = collect(name, method, k)
                summary_rows.append(
                    {
                        "input": name,
                        "method": method,
                        "k": k,
                        "mean_val_dino_r": float(np.mean(vals)),
                        "std_val_dino_r": float(np.std(vals)),
                        "min_val_dino_r": float(np.min(vals)),
                        "max_val_dino_r": float(np.max(vals)),
                        "n": len(vals),
                    }
                )
        on = float(np.mean(collect(name, "dish_on", 32)))
        off = float(np.mean(collect(name, "dish_off", 32)))
        pca = float(np.mean(collect(name, "pca", 32)))
        rnd = float(np.mean(collect(name, "random_projection", 32)))
        checks.append(
            {
                "input": name,
                "dish_on": on,
                "dish_off": off,
                "pca": pca,
                "random_projection": rnd,
                "beats_off_by_002": bool(on >= off + 0.02),
                "beats_pca_by_002": bool(on >= pca + 0.02),
                "beats_random_by_002": bool(on >= rnd + 0.02),
                "passed": bool(on >= off + 0.02 and on >= pca + 0.02 and on >= rnd + 0.02),
            }
        )

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    for ax, name, title in (
        (axes[0], "dino", "DINOv3 input"),
        (axes[1], "pixels", "Pixel input"),
    ):
        for method, label, color in (
            ("dish_on", "Dish on", "#1f4e79"),
            ("dish_off", "Dish off", "#7a7a7a"),
            ("pca", "PCA", "#c47b4a"),
            ("random_projection", "Random projection", "#4f7cac"),
        ):
            means, stds = [], []
            for k in K_VALUES:
                vals = collect(name, method, k)
                means.append(float(np.mean(vals)))
                stds.append(float(np.std(vals)))
            ax.errorbar(K_VALUES, means, yerr=stds, marker="o", label=label, color=color)
        ref = collect(name, "reference_256", 256)[0]
        ax.axhline(ref, color="#444444", ls="--", lw=0.8, label="All 256")
        ax.set_title(title)
        ax.set_xlabel("k")
        ax.set_xticks(list(K_VALUES))
    axes[0].set_ylabel("Validation DINOv3 recovery")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    plot_path = figures_dir / "compress-recovery.png"
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)

    elapsed = time.time() - started
    summary = {
        "experiment": "compress",
        "wiring_seed": 0,
        "test_photos_used": False,
        "site_pads": SITE_PADS,
        "tuned": tuned,
        "firing": {
            key: value["firing"] for key, value in spike_bank.items()
        },
        "rows": rows,
        "summary_rows": summary_rows,
        "k32_checks": checks,
        "passed": bool(all(item["passed"] for item in checks)),
        "plot": str(plot_path),
        "seconds": elapsed,
        "gpu_cost_usd": elapsed * float(config["adapter"]["a10_usd_per_sec"]),
    }
    (results_dir / "compress_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: summary[k] for k in summary if k != "rows"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
