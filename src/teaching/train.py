"""Teach dish weights from a teacher signal. Fit on training photos only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from src.network import SimulatedDish
from src.targets import TrainOnlyStandardizer, fit_standardizer_on_training
from src.teaching.torch_dish import TeachableDish, build_teachable_dish


@dataclass
class TeachingResult:
    dish: TeachableDish
    readout: nn.Linear
    teacher_name: str
    n_samples_fit_: int
    fit_split_: str
    epoch_losses: list[float]
    spike_fit_split_: str
    normalize_spikes: bool


def _device(config: dict[str, Any]) -> torch.device:
    requested = str(config["teaching"].get("device", "auto"))
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def spike_rates(counts: np.ndarray, n_steps: int) -> np.ndarray:
    """Convert spike counts to rates in roughly [0, 1]."""
    return np.asarray(counts, dtype=np.float32) / float(n_steps)


def fit_spike_normalizer(
    train_counts: np.ndarray,
    n_steps: int,
) -> TrainOnlyStandardizer:
    """Fit spike-rate mean and scale on training photos only."""
    return fit_standardizer_on_training(spike_rates(train_counts, n_steps))


def normalize_spike_counts(
    counts: np.ndarray,
    n_steps: int,
    scaler: TrainOnlyStandardizer,
) -> np.ndarray:
    return scaler.transform(spike_rates(counts, n_steps)).astype(np.float32)


def _apply_spike_norm(
    counts: torch.Tensor,
    n_steps: int,
    scaler: TrainOnlyStandardizer | None,
) -> torch.Tensor:
    rates = counts / float(n_steps)
    if scaler is None:
        return rates
    mean = torch.as_tensor(scaler.mean_, device=counts.device, dtype=counts.dtype)
    scale = torch.as_tensor(scaler.scale_, device=counts.device, dtype=counts.dtype)
    return (rates - mean) / scale


def teach_dish(
    config: dict[str, Any],
    source: SimulatedDish,
    train_rates: np.ndarray,
    train_targets: np.ndarray,
    teacher_name: str,
    epochs: int | None = None,
    start_dish: TeachableDish | None = None,
) -> TeachingResult:
    if train_rates.shape[0] != train_targets.shape[0]:
        raise ValueError("Teacher rows must match training photos")
    device = _device(config)
    teach = config["teaching"]
    seed = int(config["seed"])
    torch.manual_seed(seed)
    if start_dish is None:
        dish = build_teachable_dish(config, source).to(device)
    else:
        dish = start_dish.to(device)
    readout = nn.Linear(dish.n_neurons, train_targets.shape[1]).to(device)
    params = list(dish.parameters()) + list(readout.parameters())
    optimizer = torch.optim.Adam(
        params,
        lr=float(teach["lr"]),
        weight_decay=float(teach["weight_decay"]),
    )
    rates = torch.from_numpy(np.asarray(train_rates, dtype=np.float32))
    targets = torch.from_numpy(np.asarray(train_targets, dtype=np.float32))
    batch_size = int(teach["batch_size"])
    n_epochs = int(teach["epochs"] if epochs is None else epochs)
    normalize = bool(teach.get("normalize_spikes", False))
    n_steps = int(dish.cfg.n_steps)
    eval_batch = int(teach["eval_batch_size"])
    losses: list[float] = []
    spike_fit_split = "train" if normalize else "none"
    for epoch in range(n_epochs):
        scaler = None
        if normalize:
            train_counts = spike_counts(dish, train_rates, eval_batch, seed + epoch)
            scaler = fit_spike_normalizer(train_counts, n_steps)
            if scaler.fit_split_ != "train":
                raise RuntimeError("Spike normalizer must be fit on training photos")
        order = torch.randperm(rates.shape[0])
        epoch_loss = 0.0
        n_batches = 0
        dish.train()
        readout.train()
        for start in range(0, rates.shape[0], batch_size):
            index = order[start : start + batch_size]
            batch_rates = rates[index].to(device)
            batch_targets = targets[index].to(device)
            generator = torch.Generator(device=device)
            generator.manual_seed(seed + epoch * 1009 + start)
            spikes = dish(batch_rates, generator=generator)
            features = _apply_spike_norm(spikes, n_steps, scaler)
            pred = readout(features)
            loss = torch.mean((pred - batch_targets) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            n_batches += 1
        mean_loss = epoch_loss / max(n_batches, 1)
        losses.append(mean_loss)
        print(
            f"teach {teacher_name} epoch {epoch + 1}/{n_epochs} loss {mean_loss:.5f}",
            flush=True,
        )
    dish.eval()
    readout.eval()
    return TeachingResult(
        dish=dish,
        readout=readout,
        teacher_name=teacher_name,
        n_samples_fit_=int(train_rates.shape[0]),
        fit_split_="train",
        epoch_losses=losses,
        spike_fit_split_=spike_fit_split,
        normalize_spikes=normalize,
    )


def spatiotemporal_spike_features(
    dish: TeachableDish,
    pulses: np.ndarray,
    batch_size: int,
    seed: int,
    stim_pad_indices: np.ndarray,
    warmup_steps: int,
    frame_steps: int,
    response_steps: int,
    n_bins: int,
    record_mode: str,
) -> np.ndarray:
    device = next(dish.parameters()).device
    dish.eval()
    chunks: list[np.ndarray] = []
    tensor = torch.from_numpy(np.asarray(pulses, dtype=np.float32))
    pads = torch.as_tensor(stim_pad_indices, device=device, dtype=torch.long)
    with torch.no_grad():
        for start in range(0, tensor.shape[0], batch_size):
            generator = torch.Generator(device=device)
            generator.manual_seed(seed + start)
            batch = tensor[start : start + batch_size].to(device)
            spikes = dish.forward_spatiotemporal(
                batch,
                pads,
                warmup_steps,
                frame_steps,
                response_steps,
                n_bins,
                record_mode=record_mode,
                generator=generator,
            )
            chunks.append(spikes.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def teach_spatiotemporal_dish(
    config: dict[str, Any],
    source: SimulatedDish,
    train_pulses: np.ndarray,
    train_targets: np.ndarray,
    teacher_name: str,
    start_dish: TeachableDish | None = None,
) -> TeachingResult:
    if train_pulses.shape[0] != train_targets.shape[0]:
        raise ValueError("Teacher rows must match training photos")
    device = _device(config)
    teach = config["teaching"]
    dish_cfg = config["dish"]
    stim_cfg = config["stimulus"]
    seed = int(config["seed"])
    torch.manual_seed(seed)
    if start_dish is None:
        dish = build_teachable_dish(config, source).to(device)
    else:
        dish = start_dish.to(device)
    n_features = (
        int(stim_cfg["n_frames"]) + int(dish_cfg["n_bins"])
    ) * dish.n_neurons
    if str(teach.get("record_mode", "both")) == "stimulus":
        n_features = int(stim_cfg["n_frames"]) * dish.n_neurons
    elif str(teach.get("record_mode", "both")) == "response":
        n_features = int(dish_cfg["n_bins"]) * dish.n_neurons
    readout = nn.Linear(n_features, train_targets.shape[1]).to(device)
    params = [param for param in dish.parameters() if param.requires_grad]
    params.extend(readout.parameters())
    optimizer = torch.optim.Adam(
        params,
        lr=float(teach["lr"]),
        weight_decay=float(teach["weight_decay"]),
    )
    pulses = torch.from_numpy(np.asarray(train_pulses, dtype=np.float32))
    targets = torch.from_numpy(np.asarray(train_targets, dtype=np.float32))
    pads = torch.as_tensor(
        stim_cfg["stim_pad_indices"], device=device, dtype=torch.long
    )
    batch_size = int(teach["batch_size"])
    n_epochs = int(teach["epochs"])
    record_mode = str(teach.get("record_mode", "both"))
    losses: list[float] = []
    for epoch in range(n_epochs):
        order = torch.randperm(pulses.shape[0])
        epoch_loss = 0.0
        n_batches = 0
        dish.train()
        readout.train()
        for start in range(0, pulses.shape[0], batch_size):
            index = order[start : start + batch_size]
            batch_pulses = pulses[index].to(device)
            batch_targets = targets[index].to(device)
            generator = torch.Generator(device=device)
            generator.manual_seed(seed + epoch * 1009 + start)
            spikes = dish.forward_spatiotemporal(
                batch_pulses,
                pads,
                int(dish_cfg["warmup_steps"]),
                int(dish_cfg["frame_steps"]),
                int(dish_cfg["response_steps"]),
                int(dish_cfg["n_bins"]),
                record_mode=record_mode,
                generator=generator,
            )
            pred = readout(spikes)
            loss = torch.mean((pred - batch_targets) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            n_batches += 1
        mean_loss = epoch_loss / max(n_batches, 1)
        losses.append(mean_loss)
        print(
            f"teach {teacher_name} epoch {epoch + 1}/{n_epochs} loss {mean_loss:.5f}",
            flush=True,
        )
    dish.eval()
    readout.eval()
    return TeachingResult(
        dish=dish,
        readout=readout,
        teacher_name=teacher_name,
        n_samples_fit_=int(train_pulses.shape[0]),
        fit_split_="train",
        epoch_losses=losses,
        spike_fit_split_="none",
        normalize_spikes=False,
    )


def spike_counts(
    dish: TeachableDish,
    rates: np.ndarray,
    batch_size: int,
    seed: int,
) -> np.ndarray:
    device = next(dish.parameters()).device
    dish.eval()
    chunks: list[np.ndarray] = []
    tensor = torch.from_numpy(np.asarray(rates, dtype=np.float32))
    with torch.no_grad():
        for start in range(0, tensor.shape[0], batch_size):
            generator = torch.Generator(device=device)
            generator.manual_seed(seed + start)
            batch = tensor[start : start + batch_size].to(device)
            spikes = dish(batch, generator=generator)
            chunks.append(spikes.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)
