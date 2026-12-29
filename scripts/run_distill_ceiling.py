#!/usr/bin/env python3
"""Learnable ceiling: small MLP from the same pixel pulses to the DINOv3 code."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data.splits import held_out_concepts_from_training, official_split
from src.data.things_eeg2 import load_things_eeg2
from src.metrics import mean_feature_r
from src.pixel_pulses import cache_thumbnails, fit_pixel_pulse_transform
from src.pulse_codes import deliver_amplitude
from src.spatiotemporal import fit_dino_code_transform, flatten_pulses
from src.targets import fit_standardizer_on_training
from scripts.run_noise_wiring import _val_concepts


def _guard_no_standins(config: dict) -> None:
    if config["dataset"]["name"] != "things-eeg2":
        raise RuntimeError("The ceiling check must use THINGS-EEG2, not a stand-in dataset")
    if config["encoder"]["name"] != "dinov3":
        raise RuntimeError("The ceiling target must stay DINOv3")


class SmallMLP(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden: int, depth: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = n_in
        for _ in range(depth):
            layers.append(nn.Linear(width, hidden))
            layers.append(nn.ReLU())
            width = hidden
        layers.append(nn.Linear(width, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


def _predict(model: nn.Module, inputs: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    tensor = torch.from_numpy(np.asarray(inputs, dtype=np.float32)).to(device)
    with torch.no_grad():
        pred = model(tensor).detach().cpu().numpy()
    return pred.astype(np.float32)


def _train_one(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray | None,
    val_y: np.ndarray | None,
    hidden: int,
    depth: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
    fixed_epochs: int | None = None,
) -> tuple[nn.Module, int, float]:
    torch.manual_seed(seed)
    model = SmallMLP(train_x.shape[1], train_y.shape[1], hidden, depth).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    x = torch.from_numpy(np.asarray(train_x, dtype=np.float32))
    y = torch.from_numpy(np.asarray(train_y, dtype=np.float32))
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    best_epoch = 1
    best_val = -1e9
    stale = 0
    n_epochs = int(fixed_epochs) if fixed_epochs is not None else int(max_epochs)
    for epoch in range(n_epochs):
        model.train()
        order = torch.randperm(x.shape[0])
        for start in range(0, x.shape[0], batch_size):
            index = order[start : start + batch_size]
            pred = model(x[index].to(device))
            loss = torch.mean((pred - y[index].to(device)) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if val_x is None or val_y is None:
            best_epoch = epoch + 1
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            continue
        val_pred = _predict(model, val_x, device)
        score = mean_feature_r(val_pred, val_y)
        if score > best_val:
            best_val = score
            best_epoch = epoch + 1
            stale = 0
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return model, best_epoch, float(best_val)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "distill.yaml"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    _guard_no_standins(config)

    dataset = load_things_eeg2(config)
    train_images, test_images = official_split(dataset)
    cache_dir = resolve_path(config, "cache_dir")
    train_maps = np.load(cache_dir / f"train_{config['encoder']['cache_filename']}")
    test_maps = np.load(cache_dir / f"test_{config['encoder']['cache_filename']}")
    if args.limit is not None:
        train_images = train_images[: args.limit]
        train_maps = train_maps[: args.limit]

    train_thumbs = cache_thumbnails(
        cache_dir / config["distill"]["thumb_cache_train"],
        [record.path for record in train_images],
    )
    test_thumbs = cache_thumbnails(
        cache_dir / config["distill"]["thumb_cache_test"],
        [record.path for record in test_images],
    )
    pixel_transform = fit_pixel_pulse_transform(train_thumbs, config)
    dino_transform = fit_dino_code_transform(train_maps, config)
    train_x = flatten_pulses(deliver_amplitude(pixel_transform.transform(train_thumbs)))
    test_x = flatten_pulses(deliver_amplitude(pixel_transform.transform(test_thumbs)))
    train_y = dino_transform.transform(train_maps)
    test_y = dino_transform.transform(test_maps)

    val_concepts = _val_concepts(train_images, int(config["distill"]["n_val_concepts"]))
    fit_idx, val_idx = held_out_concepts_from_training(train_images, val_concepts)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)

    x_scaler = fit_standardizer_on_training(train_x[fit_idx])
    y_scaler = fit_standardizer_on_training(train_y[fit_idx])
    fit_x = x_scaler.transform(train_x[fit_idx]).astype(np.float32)
    val_x = x_scaler.transform(train_x[val_idx]).astype(np.float32)
    fit_y = y_scaler.transform(train_y[fit_idx]).astype(np.float32)
    val_y_raw = train_y[val_idx]

    ceiling = config["distill"]["ceiling"]
    device = torch.device("cpu")
    trials = []
    for hidden in ceiling["hidden_grid"]:
        for depth in ceiling["depth_grid"]:
            for lr in ceiling["lr_grid"]:
                print(f"tune hidden {hidden} depth {depth} lr {lr}", flush=True)
                model, best_epoch, best_val_std = _train_one(
                    fit_x,
                    fit_y,
                    val_x,
                    y_scaler.transform(val_y_raw).astype(np.float32),
                    int(hidden),
                    int(depth),
                    float(lr),
                    float(ceiling["weight_decay"]),
                    int(ceiling["batch_size"]),
                    int(ceiling["max_epochs"]),
                    int(ceiling["patience"]),
                    int(config["seed"]),
                    device,
                )
                val_pred_std = _predict(model, val_x, device)
                val_pred = val_pred_std * y_scaler.scale_ + y_scaler.mean_
                val_r = mean_feature_r(val_pred, val_y_raw)
                trials.append(
                    {
                        "hidden": int(hidden),
                        "depth": int(depth),
                        "lr": float(lr),
                        "best_epoch": int(best_epoch),
                        "val_dino_r": float(val_r),
                    }
                )
                print(
                    f"  epoch {best_epoch} val {val_r:.4f} std {best_val_std:.4f}",
                    flush=True,
                )

    chosen = max(trials, key=lambda row: row["val_dino_r"])
    print(f"chosen {chosen}", flush=True)

    full_x_scaler = fit_standardizer_on_training(train_x)
    full_y_scaler = fit_standardizer_on_training(train_y)
    full_x = full_x_scaler.transform(train_x).astype(np.float32)
    full_y = full_y_scaler.transform(train_y).astype(np.float32)
    final_model, _, _ = _train_one(
        full_x,
        full_y,
        None,
        None,
        int(chosen["hidden"]),
        int(chosen["depth"]),
        float(chosen["lr"]),
        float(ceiling["weight_decay"]),
        int(ceiling["batch_size"]),
        int(ceiling["max_epochs"]),
        int(ceiling["patience"]),
        int(config["seed"]),
        device,
        fixed_epochs=int(chosen["best_epoch"]),
    )
    test_x_std = full_x_scaler.transform(test_x).astype(np.float32)
    test_pred_std = _predict(final_model, test_x_std, device)
    test_pred = test_pred_std * full_y_scaler.scale_ + full_y_scaler.mean_
    test_r = float(mean_feature_r(test_pred, test_y))

    ridge = Ridge(alpha=100.0, fit_intercept=True, random_state=0)
    ridge.fit(train_x, train_y)
    ridge_test = float(mean_feature_r(ridge.predict(test_x), test_y))

    summary = {
        "teaching_paused": True,
        "input": "same untrained pixel amplitude pulses as the untaught dish",
        "target": "DINOv3 mid-layer pooled code, train-only PCA to 64",
        "linear_ridge_test_dino_r": ridge_test,
        "trials": trials,
        "chosen": chosen,
        "ceiling_test_dino_r": test_r,
        "ceiling_pass_r": float(config["distill"]["ceiling_pass_r"]),
        "ceiling_passed": bool(test_r >= float(config["distill"]["ceiling_pass_r"])),
        "untaught_dish_mean_test_dino_r": 0.12419277753832123,
        "pixel_pulses_no_dish_test_dino_r": 0.13058174859195898,
    }
    results_dir = resolve_path(config, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "distill_ceiling_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
