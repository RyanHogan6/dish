"""Differentiable copy of the simulated dish, used only for teaching.

EEG is never an input. The dish sees the same 64 pad rates as milestone 2.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from src.network import SimulatedDish, dish_config_from_yaml


class SpikeStep(torch.autograd.Function):
    """Hard spike in the forward pass, smooth surrogate gradient backward."""

    @staticmethod
    def forward(ctx, voltage: torch.Tensor, threshold: float, scale: float):
        ctx.save_for_backward(voltage)
        ctx.threshold = float(threshold)
        ctx.scale = float(scale)
        return (voltage >= threshold).to(voltage.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (voltage,) = ctx.saved_tensors
        scaled = ctx.scale * (voltage - ctx.threshold).abs() + 1.0
        surrogate = 1.0 / (scaled * scaled)
        return grad_output * surrogate, None, None


class TeachableDish(nn.Module):
    def __init__(self, source: SimulatedDish, config: dict[str, Any]) -> None:
        super().__init__()
        teach = config["teaching"]
        self.cfg = dish_config_from_yaml(config)
        self.surrogate_scale = float(teach["surrogate_scale"])
        self.n_neurons = self.cfg.n_neurons
        mask = (np.abs(source.W) > 0).astype(np.float32)
        signs = np.where(source.is_exc, 1.0, -1.0).astype(np.float32)
        magnitudes = np.abs(source.W).astype(np.float32)
        self.register_buffer("mask", torch.from_numpy(mask))
        self.register_buffer("signs", torch.from_numpy(signs))
        self.register_buffer("a", torch.from_numpy(source.a.astype(np.float32)))
        self.register_buffer("b", torch.from_numpy(source.b.astype(np.float32)))
        self.register_buffer("c", torch.from_numpy(source.c.astype(np.float32)))
        self.register_buffer("d", torch.from_numpy(source.d.astype(np.float32)))
        noise_scale = float(
            self.cfg.membrane_noise_scale if self.cfg.membrane_noise else 0.0
        )
        self.register_buffer(
            "noise_sd",
            torch.from_numpy((source.noise_sd * noise_scale).astype(np.float32)),
        )
        raw = np.log(np.expm1(np.clip(magnitudes, 1e-4, None)))
        self.raw_w = nn.Parameter(torch.from_numpy(raw.astype(np.float32)))
        coupling = np.clip(source.coupling, 1e-4, None)
        self.raw_coupling = nn.Parameter(
            torch.from_numpy(np.log(np.expm1(coupling)).astype(np.float32))
        )
        self.train_coupling = bool(teach["train_coupling"])
        if not self.train_coupling:
            self.raw_coupling.requires_grad_(False)

    def weights(self) -> torch.Tensor:
        magnitudes = torch.nn.functional.softplus(self.raw_w)
        return self.mask * magnitudes * self.signs[:, None]

    def coupling(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_coupling)

    def forward(self, pad_rates: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        cfg = self.cfg
        stim = pad_rates.clamp(0.0, 1.0)
        batch = stim.shape[0]
        device = stim.device
        dtype = stim.dtype
        voltage = torch.full((batch, self.n_neurons), -65.0, device=device, dtype=dtype)
        recovery = self.b * voltage
        current_syn = torch.zeros_like(voltage)
        syn_decay = float(np.exp(-cfg.dt / cfg.tau_syn))
        pulse_prob = stim * (cfg.max_rate_hz * cfg.dt / 1000.0)
        spikes = torch.zeros_like(voltage)
        counts = torch.zeros_like(voltage)
        weights = self.weights()
        coupling = self.coupling()
        total_steps = cfg.warmup_steps + cfg.n_steps
        for step in range(total_steps):
            current_syn = current_syn * syn_decay
            current_syn = current_syn + spikes @ weights
            noise = torch.randn(
                batch,
                self.n_neurons,
                device=device,
                dtype=dtype,
                generator=generator,
            )
            current = current_syn + self.noise_sd * noise
            if step >= cfg.warmup_steps:
                draws = torch.rand(
                    batch,
                    stim.shape[1],
                    device=device,
                    dtype=dtype,
                    generator=generator,
                )
                pulses = (draws < pulse_prob).to(dtype)
                current = current + (pulses @ coupling) * cfg.pulse_amplitude
            for _ in range(2):
                voltage = voltage + 0.5 * (
                    0.04 * voltage * voltage + 5.0 * voltage + 140.0 - recovery + current
                )
                voltage = torch.clamp(voltage, max=35.0)
                recovery = recovery + self.a * (self.b * voltage - recovery)
            spikes = SpikeStep.apply(voltage, 30.0, self.surrogate_scale)
            voltage = torch.where(spikes > 0, self.c.expand_as(voltage), voltage)
            recovery = recovery + spikes * self.d
            if step >= cfg.warmup_steps:
                counts = counts + spikes
        return counts

    def forward_spatiotemporal(
        self,
        site_rates: torch.Tensor,
        stim_pad_indices: torch.Tensor,
        warmup_steps: int,
        frame_steps: int,
        response_steps: int,
        n_bins: int,
        record_mode: str = "both",
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        cfg = self.cfg
        stim = site_rates.clamp(0.0, 1.0)
        batch, n_frames, n_sites = stim.shape
        device = stim.device
        dtype = stim.dtype
        voltage = torch.full((batch, self.n_neurons), -65.0, device=device, dtype=dtype)
        recovery = self.b * voltage
        current_syn = torch.zeros_like(voltage)
        syn_decay = float(np.exp(-cfg.dt / cfg.tau_syn))
        spikes = torch.zeros_like(voltage)
        weights = self.weights()
        coupling = self.coupling()[stim_pad_indices]
        stim_steps = n_frames * frame_steps
        if record_mode == "stimulus":
            n_bins_out = n_frames
        elif record_mode == "both":
            n_bins_out = n_frames + n_bins
        else:
            n_bins_out = n_bins
        binned = torch.zeros(batch, n_bins_out, self.n_neurons, device=device, dtype=dtype)
        total_steps = warmup_steps + stim_steps + (
            0 if record_mode == "stimulus" else response_steps
        )
        stim_start = warmup_steps
        response_start = warmup_steps + stim_steps
        response_bin_width = max(response_steps // max(n_bins, 1), 1)
        for step in range(total_steps):
            current_syn = current_syn * syn_decay
            current_syn = current_syn + spikes @ weights
            noise = torch.randn(
                batch,
                self.n_neurons,
                device=device,
                dtype=dtype,
                generator=generator,
            )
            current = current_syn + self.noise_sd * noise
            in_stim = stim_start <= step < response_start
            frame = 0
            if in_stim:
                frame = (step - stim_start) // frame_steps
                pulses = self._pulses(
                    stim[:, frame, :],
                    step - stim_start,
                    frame_steps,
                    generator,
                )
                current = current + (pulses @ coupling) * cfg.pulse_amplitude
            for _ in range(2):
                voltage = voltage + 0.5 * (
                    0.04 * voltage * voltage + 5.0 * voltage + 140.0 - recovery + current
                )
                voltage = torch.clamp(voltage, max=35.0)
                recovery = recovery + self.a * (self.b * voltage - recovery)
            spikes = SpikeStep.apply(voltage, 30.0, self.surrogate_scale)
            voltage = torch.where(spikes > 0, self.c.expand_as(voltage), voltage)
            recovery = recovery + spikes * self.d
            if in_stim and record_mode in {"stimulus", "both"}:
                binned[:, frame, :] = binned[:, frame, :] + spikes
            if step >= response_start and record_mode in {"response", "both"}:
                bin_i = (step - response_start) // response_bin_width
                offset = n_frames if record_mode == "both" else 0
                binned[:, offset + bin_i, :] = binned[:, offset + bin_i, :] + spikes
        return binned.reshape(batch, -1)

    def _pulses(
        self,
        frame_rates: torch.Tensor,
        stim_step: int,
        frame_steps: int,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        cfg = self.cfg
        batch, n_sites = frame_rates.shape
        if cfg.pulse_mode == "amplitude":
            step_in_frame = stim_step % frame_steps
            pulses = torch.zeros_like(frame_rates)
            for site in range(n_sites):
                fire_at = (site * int(cfg.stagger_steps)) % frame_steps
                if step_in_frame == fire_at:
                    pulses[:, site] = frame_rates[:, site]
            return pulses
        pulse_prob = frame_rates * (cfg.max_rate_hz * cfg.dt / 1000.0)
        draws = torch.rand(
            batch,
            n_sites,
            device=frame_rates.device,
            dtype=frame_rates.dtype,
            generator=generator,
        )
        return (draws < pulse_prob).to(frame_rates.dtype)

    def export_numpy(self) -> tuple[np.ndarray, np.ndarray]:
        weights = self.weights().detach().cpu().numpy().astype(np.float32)
        coupling = self.coupling().detach().cpu().numpy().astype(np.float32)
        return weights, coupling


def build_teachable_dish(config: dict[str, Any], source: SimulatedDish) -> TeachableDish:
    return TeachableDish(source, config)
