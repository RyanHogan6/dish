#!/usr/bin/env python3
"""Full adapter test. Train on training photos, then score the 200 test photos once."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adapter import (
    DishStandIn,
    TwoLayerPulseAdapter,
    alter_pulses,
    blend_pulses,
    maps_to_sites,
    random_pulses,
    standin_loss,
)
from src.config import load_config, resolve_path
from src.data.pairing import averaged_eeg, pair_images_with_eeg
from src.data.splits import held_out_concepts_from_training, official_split
from src.data.things_eeg2 import load_things_eeg2
from src.metrics import accuracy_over_time, mean_feature_r, window_mean
from src.network import build_network
from src.spatiotemporal import fit_dino_code_transform, fit_site_pulse_transform
from src.targets import (
    fit_standardizer_on_training,
    times_to_ms,
    window_mask_from_times,
)
from scripts.run_noise_wiring import _fit_alpha, _score_with_alpha, _val_concepts


def _dish_cfg(base, wiring_seed: int, noise_seed: int):
    cfg = copy.deepcopy(base)
    cfg["seed"] = int(wiring_seed)
    cfg["noise_seed"] = int(noise_seed)
    cfg["dish"]["pulse_mode"] = "amplitude"
    cfg["dish"]["pulse_amplitude"] = 36.0
    cfg["dish"]["stagger_steps"] = 0
    cfg["dish"]["max_rate_hz"] = 80
    cfg["dish"]["recurrent"] = True
    cfg["dish"]["membrane_noise"] = True
    cfg["dish"]["membrane_noise_scale"] = 1.0
    return cfg


def _simulate(cfg, pulses):
    dish = build_network(cfg)
    binned = dish.transform_spatiotemporal(
        pulses,
        batch_size=int(cfg["dish"]["batch_size"]),
        stim_pad_indices=np.asarray(cfg["stimulus"]["stim_pad_indices"], dtype=np.int64),
        warmup_steps=int(cfg["dish"]["warmup_steps"]),
        frame_steps=int(cfg["dish"]["frame_steps"]),
        response_steps=int(cfg["dish"]["response_steps"]),
        n_bins=int(cfg["dish"]["n_bins"]),
        record_mode="both",
    )
    return binned.reshape(binned.shape[0], -1).astype(np.float32), float(binned.mean())


def _train_standin(pulses, spikes, config, device):
    model = DishStandIn(
        pulses.shape[1],
        spikes.shape[1],
        int(config["adapter"]["standin_hidden"]),
        int(config["adapter"]["standin_depth"]),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["adapter"]["standin_lr"]))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.from_numpy(pulses.astype(np.float32)),
            torch.from_numpy(spikes.astype(np.float32)),
        ),
        batch_size=int(config["adapter"]["standin_batch_size"]),
        shuffle=True,
    )
    for epoch in range(int(config["adapter"]["standin_epochs"])):
        model.train()
        total = 0.0
        n_batches = 0
        for batch_x, batch_y in loader:
            mean, logvar = model(batch_x.to(device))
            loss = standin_loss(mean, logvar, batch_y.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu())
            n_batches += 1
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"    standin epoch {epoch + 1} loss {total / max(n_batches, 1):.5f}", flush=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def _adapter_pulses(adapter, sites, device):
    adapter.eval()
    chunks = []
    tensor = torch.from_numpy(np.asarray(sites, dtype=np.float32))
    with torch.no_grad():
        for start in range(0, tensor.shape[0], 256):
            chunks.append(adapter(tensor[start : start + 256].to(device)).cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def _train_adapter(
    adapter,
    sites,
    targets,
    device,
    config,
    seed,
    standin=None,
    readout=None,
    residuals=None,
    dish_free=False,
):
    torch.manual_seed(int(seed))
    adapter.train()
    params = list(adapter.parameters())
    pulse_head = None
    if dish_free:
        pulse_head = nn.Linear(64, targets.shape[1]).to(device)
        params += list(pulse_head.parameters())
    optimizer = torch.optim.Adam(params, lr=float(config["adapter"]["stage2_lr"]))
    site_t = torch.from_numpy(np.asarray(sites, dtype=np.float32))
    target_t = torch.from_numpy(np.asarray(targets, dtype=np.float32))
    batch = int(config["adapter"]["stage2_batch_size"])
    for epoch in range(int(config["adapter"]["stage2_epochs"])):
        order = torch.randperm(site_t.shape[0])
        total = 0.0
        n_batches = 0
        for start in range(0, site_t.shape[0], batch):
            index = order[start : start + batch]
            pulses = adapter(site_t[index].to(device))
            flat = pulses.reshape(pulses.shape[0], -1)
            if dish_free:
                pred = pulse_head(flat)
            else:
                mean, _ = standin(flat)
                if residuals is not None:
                    pick = torch.randint(0, residuals.shape[0], (mean.shape[0],), device=device)
                    mean = mean + residuals[pick]
                pred = mean @ readout[0].T + readout[1]
            loss = torch.mean((pred - target_t[index].to(device)) ** 2)
            if not dish_free:
                loss = loss + 0.01 * torch.mean((mean.mean() - 2.0) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu())
            n_batches += 1
        print(f"    adapter epoch {epoch + 1} loss {total / max(n_batches, 1):.5f}", flush=True)
    adapter.eval()
    return adapter


def _eeg_score(train_x, test_x, train_avg, test_avg, window_mask, alpha, config):
    n_images, n_channels, n_times = train_avg.shape
    flat = train_avg.reshape(n_images, n_channels * n_times)
    standardizer = fit_standardizer_on_training(flat)
    model = Ridge(alpha=float(alpha), fit_intercept=True, random_state=int(config["seed"]))
    model.fit(train_x, standardizer.transform(flat))
    pred = model.predict(test_x) * standardizer.scale_ + standardizer.mean_
    pred = pred.reshape(test_x.shape[0], n_channels, n_times)
    return float(window_mean(accuracy_over_time(pred, test_avg), window_mask))


def _choose_eeg_alpha(train_x, val_x, train_avg, val_avg, window_mask, config):
    best_alpha = float(config["ridge"]["alpha"])
    best = -1e9
    for alpha in config["ridge"]["alpha_grid"]:
        score = _eeg_score(train_x, val_x, train_avg, val_avg, window_mask, alpha, config)
        if score > best:
            best = score
            best_alpha = float(alpha)
    return best_alpha


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "adapter.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.limit is not None:
        raise RuntimeError("Stage 3 uses the full photo sets, not --limit")
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = resolve_path(config, "results_dir")
    ckpt_dir = results_dir / "stage3"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_things_eeg2(config)
    paired = pair_images_with_eeg(dataset)
    train_images, test_images = official_split(dataset)
    cache_dir = resolve_path(config, "cache_dir")
    train_maps = np.load(cache_dir / f"train_{config['encoder']['cache_filename']}")
    test_maps = np.load(cache_dir / f"test_{config['encoder']['cache_filename']}")
    pulse_transform = fit_site_pulse_transform(train_maps, config)
    dino_transform = fit_dino_code_transform(train_maps, config)
    train_dino = dino_transform.transform(train_maps)
    test_dino = dino_transform.transform(test_maps)
    train_sites = maps_to_sites(train_maps, int(config["stimulus"]["n_sites"]))
    test_sites = maps_to_sites(test_maps, int(config["stimulus"]["n_sites"]))
    train_pca = pulse_transform.transform(train_maps)
    test_pca = pulse_transform.transform(test_maps)
    val_concepts = _val_concepts(train_images, int(config["adapter"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)

    train_avg = averaged_eeg(paired.train.eeg)
    test_avg = averaged_eeg(paired.test.eeg)
    times_ms = times_to_ms(
        paired.train.eeg.times_s,
        float(config["eeg"]["time_unit_seconds_if_max_abs_below"]),
    )
    window_mask = window_mask_from_times(
        times_ms,
        float(config["eeg"]["window_start_ms"]),
        float(config["eeg"]["window_end_ms"]),
    )

    fit_pca = train_pca[fit_idx]
    n_frames = int(config["stimulus"]["n_frames"])
    n_sites = int(config["stimulus"]["n_sites"])
    standin_pulses = np.concatenate(
        [
            fit_pca,
            alter_pulses(fit_pca, float(config["adapter"]["alter_noise_std"]), seed=1),
            blend_pulses(fit_pca, seed=2),
            random_pulses(int(config["adapter"]["n_random_train"]), n_frames, n_sites, seed=3),
        ],
        axis=0,
    )
    standin_flat = standin_pulses.reshape(standin_pulses.shape[0], -1)

    adapter_seeds = [int(v) for v in config["adapter"]["stage3_adapter_seeds"]]
    noise_seeds = [int(v) for v in config["adapter"]["audit_noise_seeds"]]
    wirings = [int(v) for v in config["noise_wiring"]["seeds"]]

    print("train no-dish adapters", flush=True)
    nodish_pulses_train = []
    nodish_pulses_test = []
    for seed in adapter_seeds:
        path = ckpt_dir / f"nodish_seed{seed}.pt"
        adapter = TwoLayerPulseAdapter(
            train_sites.shape[2], n_frames, int(config["adapter"]["stage2_hidden"])
        ).to(device)
        if path.exists():
            adapter.load_state_dict(torch.load(path, map_location=device))
        else:
            adapter = _train_adapter(
                adapter,
                train_sites[fit_idx],
                train_dino[fit_idx],
                device,
                config,
                seed,
                dish_free=True,
            )
            torch.save(adapter.state_dict(), path)
        nodish_pulses_train.append(_adapter_pulses(adapter, train_sites, device))
        nodish_pulses_test.append(_adapter_pulses(adapter, test_sites, device))

    dish_train_pulses = {wiring: [] for wiring in wirings}
    dish_test_pulses = {wiring: [] for wiring in wirings}
    for wiring in wirings:
        print(f"wiring {wiring}: record stand-in data and train", flush=True)
        standin_path = ckpt_dir / f"standin_wiring{wiring}.pt"
        cfg = _dish_cfg(config, wiring, noise_seed=100 + wiring)
        spike_path = ckpt_dir / f"standin_spikes_wiring{wiring}.npy"
        if spike_path.exists():
            standin_spikes = np.load(spike_path)
        else:
            standin_spikes, _ = _simulate(cfg, standin_pulses)
            np.save(spike_path, standin_spikes)
        if standin_path.exists():
            standin = DishStandIn(
                standin_flat.shape[1],
                standin_spikes.shape[1],
                int(config["adapter"]["standin_hidden"]),
                int(config["adapter"]["standin_depth"]),
            ).to(device)
            standin.load_state_dict(torch.load(standin_path, map_location=device))
            standin.eval()
            for param in standin.parameters():
                param.requires_grad_(False)
        else:
            standin = _train_standin(standin_flat, standin_spikes, config, device)
            torch.save(standin.state_dict(), standin_path)

        residual_path = ckpt_dir / f"residuals_wiring{wiring}.npy"
        if residual_path.exists():
            residuals = np.load(residual_path)
        else:
            reps = []
            for rep in range(int(config["adapter"]["stage3_residual_repeats"])):
                spikes, _ = _simulate(_dish_cfg(config, wiring, 2000 + wiring * 10 + rep), train_pca[val_idx])
                reps.append(spikes)
            stacked = np.stack(reps, axis=0)
            residuals = (stacked - stacked.mean(axis=0, keepdims=True)).reshape(-1, stacked.shape[-1])
            np.save(residual_path, residuals)
        residual_t = torch.from_numpy(residuals.astype(np.float32)).to(device)

        readout_cfg = _dish_cfg(config, wiring, noise_seed=300 + wiring)
        readout_spikes, _ = _simulate(readout_cfg, train_pca[fit_idx])
        readout = Ridge(alpha=10000.0, fit_intercept=True, random_state=0)
        readout.fit(readout_spikes, train_dino[fit_idx])
        readout_pair = (
            torch.from_numpy(readout.coef_.astype(np.float32)).to(device),
            torch.from_numpy(np.asarray(readout.intercept_, dtype=np.float32)).to(device),
        )

        for seed in adapter_seeds:
            path = ckpt_dir / f"dish_wiring{wiring}_seed{seed}.pt"
            adapter = TwoLayerPulseAdapter(
                train_sites.shape[2], n_frames, int(config["adapter"]["stage2_hidden"])
            ).to(device)
            if path.exists():
                adapter.load_state_dict(torch.load(path, map_location=device))
            else:
                adapter = _train_adapter(
                    adapter,
                    train_sites[fit_idx],
                    train_dino[fit_idx],
                    device,
                    config,
                    seed + 10 * wiring,
                    standin=standin,
                    readout=readout_pair,
                    residuals=residual_t,
                    dish_free=False,
                )
                torch.save(adapter.state_dict(), path)
            dish_train_pulses[wiring].append(_adapter_pulses(adapter, train_sites, device))
            dish_test_pulses[wiring].append(_adapter_pulses(adapter, test_sites, device))

    print("training finished; scoring test photos once", flush=True)
    main_path = ckpt_dir / "main_rows.json"
    swap_path = ckpt_dir / "swap_rows.json"
    main_rows = json.loads(main_path.read_text(encoding="utf-8")) if main_path.exists() else []
    swap_rows = json.loads(swap_path.read_text(encoding="utf-8")) if swap_path.exists() else []
    done_main = {
        (row["wiring_seed"], row["noise_seed"], row["method"], row["adapter_seed"])
        for row in main_rows
    }
    done_swap = {
        (row["dish_wiring"], row["adapter_wiring"], row["adapter_seed"], row["noise_seed"])
        for row in swap_rows
    }
    for wiring in wirings:
        for noise_seed in noise_seeds:
            cfg = _dish_cfg(config, wiring, noise_seed)
            methods = [("pca", None, train_pca, test_pca)]
            for seed_i, seed in enumerate(adapter_seeds):
                methods.append(("no_dish", seed, nodish_pulses_train[seed_i], nodish_pulses_test[seed_i]))
                methods.append(("dish", seed, dish_train_pulses[wiring][seed_i], dish_test_pulses[wiring][seed_i]))
            for name, seed, train_pulses, test_pulses in methods:
                if (wiring, noise_seed, name, seed) in done_main:
                    print(f"skip wiring {wiring} noise {noise_seed} {name} seed {seed}", flush=True)
                    continue
                print(f"score wiring {wiring} noise {noise_seed} {name} seed {seed}", flush=True)
                train_spikes, _ = _simulate(cfg, train_pulses)
                test_spikes, firing = _simulate(cfg, test_pulses)
                alpha, _ = _fit_alpha(
                    train_spikes[fit_idx],
                    train_dino[fit_idx],
                    train_spikes[val_idx],
                    train_dino[val_idx],
                    cfg,
                )
                dino_r = _score_with_alpha(
                    train_spikes, train_dino, test_spikes, test_dino, alpha, cfg
                )
                eeg_alpha = _choose_eeg_alpha(
                    train_spikes[fit_idx],
                    train_spikes[val_idx],
                    train_avg[fit_idx],
                    train_avg[val_idx],
                    window_mask,
                    cfg,
                )
                eeg_r = _eeg_score(
                    train_spikes, test_spikes, train_avg, test_avg, window_mask, eeg_alpha, cfg
                )
                main_rows.append(
                    {
                        "wiring_seed": wiring,
                        "noise_seed": noise_seed,
                        "method": name,
                        "adapter_seed": seed,
                        "test_dino_r": float(dino_r),
                        "test_eeg_r": float(eeg_r),
                        "firing_rate": float(firing),
                        "dino_alpha": float(alpha),
                        "eeg_alpha": float(eeg_alpha),
                    }
                )
                print(f"  dino {dino_r:.4f} eeg {eeg_r:.4f} fire {firing:.3f}", flush=True)
                main_path.write_text(json.dumps(main_rows, indent=2) + "\n", encoding="utf-8")

            if noise_seed != noise_seeds[0]:
                continue
            for source in wirings:
                if source == wiring:
                    continue
                for seed_i, seed in enumerate(adapter_seeds):
                    if (wiring, source, seed, noise_seed) in done_swap:
                        print(
                            f"skip swap adapter wiring {source} seed {seed} on dish {wiring} noise {noise_seed}",
                            flush=True,
                        )
                        continue
                    print(
                        f"swap adapter wiring {source} seed {seed} on dish {wiring} noise {noise_seed}",
                        flush=True,
                    )
                    train_spikes, _ = _simulate(cfg, dish_train_pulses[source][seed_i])
                    test_spikes, firing = _simulate(cfg, dish_test_pulses[source][seed_i])
                    alpha, _ = _fit_alpha(
                        train_spikes[fit_idx],
                        train_dino[fit_idx],
                        train_spikes[val_idx],
                        train_dino[val_idx],
                        cfg,
                    )
                    dino_r = _score_with_alpha(
                        train_spikes, train_dino, test_spikes, test_dino, alpha, cfg
                    )
                    swap_rows.append(
                        {
                            "dish_wiring": wiring,
                            "adapter_wiring": source,
                            "adapter_seed": seed,
                            "noise_seed": noise_seed,
                            "test_dino_r": float(dino_r),
                            "firing_rate": float(firing),
                        }
                    )
                    print(f"  dino {dino_r:.4f}", flush=True)
                    swap_path.write_text(json.dumps(swap_rows, indent=2) + "\n", encoding="utf-8")

    def _mean(rows, **filters):
        chosen = [
            row["test_dino_r"]
            for row in rows
            if all(row[key] == value for key, value in filters.items())
        ]
        return float(np.mean(chosen)) if chosen else None

    wiring_summary = []
    for wiring in wirings:
        pca = _mean(main_rows, wiring_seed=wiring, method="pca")
        dish = float(
            np.mean(
                [
                    row["test_dino_r"]
                    for row in main_rows
                    if row["wiring_seed"] == wiring and row["method"] == "dish"
                ]
            )
        )
        nodish = float(
            np.mean(
                [
                    row["test_dino_r"]
                    for row in main_rows
                    if row["wiring_seed"] == wiring and row["method"] == "no_dish"
                ]
            )
        )
        foreign_on_this = float(
            np.mean([row["test_dino_r"] for row in swap_rows if row["dish_wiring"] == wiring])
        )
        own_on_others = float(
            np.mean([row["test_dino_r"] for row in swap_rows if row["adapter_wiring"] == wiring])
        )
        wiring_summary.append(
            {
                "wiring_seed": wiring,
                "pca_test_dino_r": pca,
                "dish_adapter_test_dino_r": dish,
                "no_dish_adapter_test_dino_r": nodish,
                "dish_minus_pca": dish - pca,
                "dish_minus_no_dish": dish - nodish,
                "own_adapter_on_other_dishes": own_on_others,
                "foreign_adapters_on_this_dish": foreign_on_this,
                "beats_pca_by_002": bool(dish >= pca + 0.02),
                "beats_no_dish": bool(dish > nodish),
                "better_on_own_dish": bool(dish > own_on_others),
            }
        )

    elapsed = time.time() - started
    summary = {
        "stage": 3,
        "stopped_after": "stage3",
        "test_photos_scored_once": True,
        "swap_noise_seeds": [noise_seeds[0]],
        "swap_note": "Swap used noise seed 11 and all three adapter seeds so the full test stayed under the $4 cap. Main DINOv3 and EEG scores used noise seeds 11, 22 and 33.",
        "main_rows": main_rows,
        "swap_rows": swap_rows,
        "wiring_summary": wiring_summary,
        "main_pass": bool(all(row["beats_pca_by_002"] for row in wiring_summary)),
        "dish_specific_pass": bool(
            all(row["beats_no_dish"] for row in wiring_summary)
            and all(row["better_on_own_dish"] for row in wiring_summary)
        ),
        "seconds": elapsed,
        "gpu_cost_usd": elapsed * float(config["adapter"]["a10_usd_per_sec"]),
    }
    (results_dir / "adapter_stage3_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
