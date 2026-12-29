#!/usr/bin/env python3
"""Audit Stage 1 scores from saved recordings. No new training or dish plays."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adapter import DishStandIn, alter_pulses, blend_pulses, center_features, random_pulses
from src.config import load_config, resolve_path
from src.data.splits import held_out_concepts_from_training, official_split
from src.data.things_eeg2 import load_things_eeg2
from src.metrics import mean_feature_r
from src.spatiotemporal import fit_dino_code_transform, fit_site_pulse_transform
from scripts.run_noise_wiring import _val_concepts


def _centered_corr(pred: np.ndarray, actual: np.ndarray) -> float:
    return float(mean_feature_r(center_features(pred), center_features(actual)))


def _load_standin(path: Path) -> DishStandIn:
    payload = torch.load(path, map_location="cpu")
    model = DishStandIn(
        int(payload["n_in"]),
        int(payload["n_out"]),
        int(payload["hidden"]),
        int(payload["depth"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def _predict(model: DishStandIn, pulses: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        mean, _ = model(torch.from_numpy(np.asarray(pulses, dtype=np.float32)))
    return mean.numpy()


def main() -> None:
    config = load_config(ROOT / "configs" / "adapter.yaml")
    results_dir = resolve_path(config, "results_dir")
    recordings = np.load(results_dir / "adapter_stage1_responses.npz")
    train_pulses = recordings["train_pulses"]
    train_spikes = recordings["train_spikes"]
    val_pca = recordings["val_pca_repeats"]
    val_alt = recordings["val_alt_repeats"]

    pca_half_equal = bool(np.array_equal(val_pca[:10], val_pca[10:]))
    alt_half_equal = bool(np.array_equal(val_alt[:10], val_alt[10:]))
    pca_repeats_identical = bool(all(np.array_equal(val_pca[0], val_pca[i]) for i in range(1, 20)))
    alt_repeats_identical = bool(all(np.array_equal(val_alt[0], val_alt[i]) for i in range(1, 20)))

    dataset = load_things_eeg2(config)
    train_images, _ = official_split(dataset)
    cache_dir = resolve_path(config, "cache_dir")
    train_maps = np.load(cache_dir / f"train_{config['encoder']['cache_filename']}")
    train_rates = fit_site_pulse_transform(train_maps, config).transform(train_maps)
    dino = fit_dino_code_transform(train_maps, config).transform(train_maps)
    val_concepts = _val_concepts(train_images, int(config["adapter"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    val_rates = train_rates[val_idx]
    val_pca_pulses = val_rates.reshape(val_rates.shape[0], -1)
    val_alt_pulses = np.concatenate(
        [
            alter_pulses(val_rates, float(config["adapter"]["alter_noise_std"]), seed=4),
            blend_pulses(val_rates, seed=5),
            random_pulses(
                val_rates.shape[0],
                int(config["stimulus"]["n_frames"]),
                int(config["stimulus"]["n_sites"]),
                seed=6,
            ),
        ],
        axis=0,
    ).reshape(-1, 64)

    model = _load_standin(results_dir / "adapter_standin.pt")
    pred_pca = _predict(model, val_pca_pulses)
    pred_alt = _predict(model, val_alt_pulses)
    pred_train = _predict(model, train_pulses)

    def _curve(pred, repeats):
        rows = []
        for n in (1, 5, 10, 20):
            avg = repeats[:n].mean(axis=0)
            rows.append(
                {
                    "n_repeats_averaged": n,
                    "averages_equal_to_first_play": bool(np.array_equal(avg, repeats[0])),
                    "standin_spike_corr": _centered_corr(pred, avg),
                }
            )
        return rows

    n_fit = fit_idx.shape[0]
    readout = Ridge(alpha=10000.0, fit_intercept=True, random_state=0)
    readout.fit(train_spikes[:n_fit], dino[fit_idx])
    half_a = readout.predict(val_pca[:10].mean(axis=0))
    half_b = readout.predict(val_pca[10:].mean(axis=0))
    alt_half_a = readout.predict(val_alt[:10].mean(axis=0))
    alt_half_b = readout.predict(val_alt[10:].mean(axis=0))

    summary = {
        "audit_only": True,
        "new_training": False,
        "new_recordings": False,
        "score_targets": {
            "existing_standin_train_spike_corr": "single play",
            "existing_standin_val_pca_spike_corr": "intended 20-repeat average; saved repeats are identical, so effectively a single play",
            "existing_standin_val_altered_spike_corr": "intended 20-repeat average; saved repeats are identical, so effectively a single play",
            "data_curve_heldout_scores": "intended 20-repeat average; saved repeats are identical, so effectively a single play",
            "repair_readout_scores": "intended 20-repeat average; saved repeats are identical, so effectively a single play",
            "dish_half_readout_corr": "two 10-repeat halves; saved halves are identical",
        },
        "pca_halves_identical": pca_half_equal,
        "altered_halves_identical": alt_half_equal,
        "pca_all_20_repeats_identical": pca_repeats_identical,
        "altered_all_20_repeats_identical": alt_repeats_identical,
        "pca_half_mean_abs_diff": float(np.mean(np.abs(val_pca[:10].mean(0) - val_pca[10:].mean(0)))),
        "altered_half_mean_abs_diff": float(np.mean(np.abs(val_alt[:10].mean(0) - val_alt[10:].mean(0)))),
        "pca_readout_half_corr_centered": _centered_corr(half_a, half_b),
        "altered_readout_half_corr_centered": _centered_corr(alt_half_a, alt_half_b),
        "pca_spike_half_corr_centered": _centered_corr(val_pca[:10].mean(0), val_pca[10:].mean(0)),
        "altered_spike_half_corr_centered": _centered_corr(val_alt[:10].mean(0), val_alt[10:].mean(0)),
        "original_standin_train_vs_single_play": _centered_corr(pred_train, train_spikes),
        "original_standin_val_pca_vs_repeat_averages": _curve(pred_pca, val_pca),
        "original_standin_val_altered_vs_repeat_averages": _curve(pred_alt, val_alt),
        "corrected_20_repeat_score_possible_from_saved_data": False,
        "reason": (
            "Each saved repeat rebuilt the dish with the same seed, so every play "
            "replayed the same noise. A true 20-repeat average is not in the saved data."
        ),
    }
    (results_dir / "adapter_stage1_audit.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
