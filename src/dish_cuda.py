"""CUDA spatiotemporal dish simulation that keeps the NumPy random stream.

Noise and Poisson draws stay on the CPU generator so a GPU run matches the
NumPy dish for the same seed, batch size, and pulse mode. Dynamics run on
the GPU in large batches.
"""

from __future__ import annotations

import numpy as np
import torch

F32 = np.float32


def cuda_available() -> bool:
    return bool(torch.cuda.is_available())


def _run_spatiotemporal_torch(
    dish,
    site_rates: np.ndarray,
    stim_pad_indices: np.ndarray,
    warmup_steps: int,
    frame_steps: int,
    response_steps: int,
    n_bins: int,
    record_mode: str = "response",
    return_pulses: bool = False,
    torch_device: torch.device | str = "cuda",
):
    cfg = dish.config
    stim = np.clip(np.asarray(site_rates, dtype=F32), 0.0, 1.0)
    if stim.ndim != 3:
        raise ValueError(f"Expected (batch, frames, sites) rates, got {stim.shape}")
    pad_index = np.asarray(stim_pad_indices, dtype=np.int64)
    if pad_index.ndim != 1 or pad_index.shape[0] != stim.shape[2]:
        raise ValueError("stim_pad_indices must match the site count")
    if np.any(pad_index < 0) or np.any(pad_index >= cfg.n_pads):
        raise ValueError("stim_pad_indices must land on the 64-pad grid")
    if record_mode not in {"response", "stimulus", "both"}:
        raise ValueError(f"Unknown record_mode {record_mode}")
    if record_mode != "stimulus" and response_steps % n_bins != 0:
        raise ValueError("response_steps must be divisible by n_bins")
    if int(cfg.response_delay_steps) < 0:
        raise ValueError("response_delay_steps must be non-negative")

    device = torch.device(torch_device)
    batch, n_frames, n_sites = stim.shape
    n = cfg.n_neurons
    v = torch.full((batch, n), -65.0, device=device, dtype=torch.float32)
    b = torch.as_tensor(np.asarray(dish.b, dtype=F32), device=device)
    a = torch.as_tensor(np.asarray(dish.a, dtype=F32), device=device)
    c = torch.as_tensor(np.asarray(dish.c, dtype=F32), device=device)
    d = torch.as_tensor(np.asarray(dish.d, dtype=F32), device=device)
    u = b * v
    weights = torch.as_tensor(np.asarray(dish.W, dtype=F32), device=device)
    coupling = torch.as_tensor(np.asarray(dish.coupling[pad_index], dtype=F32), device=device)
    noise_sd = torch.as_tensor(np.asarray(dish.noise_sd, dtype=F32), device=device)
    i_syn = torch.zeros((batch, n), device=device, dtype=torch.float32)
    syn_decay = float(np.exp(-cfg.dt / cfg.tau_syn))
    spikes = torch.zeros((batch, n), device=device, dtype=torch.float32)
    stim_steps = n_frames * frame_steps
    if record_mode == "stimulus":
        n_bins_out = n_frames
    elif record_mode == "both":
        n_bins_out = n_frames + n_bins
    else:
        n_bins_out = n_bins
    binned = torch.zeros((batch, n_bins_out, n), device=device, dtype=torch.float32)
    delay_steps = 0 if record_mode == "stimulus" else int(cfg.response_delay_steps)
    total_steps = warmup_steps + stim_steps + (
        0 if record_mode == "stimulus" else delay_steps + response_steps
    )
    stim_start = warmup_steps
    stim_end = warmup_steps + stim_steps
    record_response_start = stim_end + delay_steps
    response_bin_width = max(response_steps // max(n_bins, 1), 1)
    delivered = np.zeros((batch, n_frames, n_sites), dtype=F32)
    noise_scale = float(cfg.membrane_noise_scale if cfg.membrane_noise else 0.0)
    even_remainder = np.zeros((batch, n_sites), dtype=F32)
    even_schedule = np.zeros((batch, frame_steps, n_sites), dtype=bool)
    last_frame = -1
    pulse_scale = float(cfg.max_rate_hz * cfg.dt / 1000.0)
    amplitude = float(cfg.pulse_amplitude)
    stagger = int(cfg.stagger_steps)

    for k in range(total_steps):
        i_syn = i_syn * syn_decay
        i_syn = i_syn + spikes @ weights
        if noise_scale > 0:
            noise = dish._rng.standard_normal((batch, n), dtype=F32)
            current = i_syn + (noise_sd * noise_scale) * torch.as_tensor(
                noise, device=device, dtype=torch.float32
            )
        else:
            current = i_syn
        in_stim = stim_start <= k < stim_end
        if in_stim:
            frame = (k - stim_start) // frame_steps
            step_in_frame = (k - stim_start) % frame_steps
            if cfg.pulse_mode == "amplitude":
                pulses_np = np.zeros((batch, n_sites), dtype=F32)
                fire_at = (np.arange(n_sites) * stagger) % frame_steps
                pulses_np[:, fire_at == step_in_frame] = stim[:, frame, fire_at == step_in_frame]
            elif cfg.pulse_mode == "even":
                if frame != last_frame:
                    expected = stim[:, frame, :] * F32(
                        cfg.max_rate_hz * frame_steps * cfg.dt / 1000.0
                    )
                    even_remainder = even_remainder + expected
                    n_fire = np.floor(even_remainder).astype(np.int32)
                    even_remainder = even_remainder - n_fire.astype(F32)
                    even_schedule = np.zeros((batch, frame_steps, n_sites), dtype=bool)
                    for batch_i in range(batch):
                        for site in range(n_sites):
                            count = int(n_fire[batch_i, site])
                            if count <= 0:
                                continue
                            slots = np.linspace(0, frame_steps - 1, count)
                            even_schedule[batch_i, np.rint(slots).astype(np.int32), site] = True
                    last_frame = frame
                pulses_np = even_schedule[:, step_in_frame, :].astype(F32)
            else:
                p_pulse = stim[:, frame, :] * F32(pulse_scale)
                pulses_np = (dish._rng.uniform(size=(batch, n_sites)) < p_pulse).astype(F32)
            delivered[:, frame, :] += pulses_np
            if np.any(pulses_np):
                pulses_t = torch.as_tensor(pulses_np, device=device, dtype=torch.float32)
                current = current + (pulses_t @ coupling) * amplitude
        for _ in range(2):
            v = v + 0.5 * (0.04 * v * v + 5.0 * v + 140.0 - u + current)
            v = torch.clamp(v, max=35.0)
            u = u + a * (b * v - u)
        spiked = v >= 30.0
        spikes = spiked.to(torch.float32)
        v = torch.where(spiked, c.expand_as(v), v)
        u = u + spikes * d
        if in_stim and record_mode in {"stimulus", "both"}:
            binned[:, frame, :] += spikes
        if k >= record_response_start and record_mode in {"response", "both"}:
            bin_i = (k - record_response_start) // response_bin_width
            offset = n_frames if record_mode == "both" else 0
            binned[:, offset + bin_i, :] += spikes

    binned_np = binned.detach().cpu().numpy().astype(F32)
    if return_pulses:
        return binned_np, delivered
    return binned_np


def run_spatiotemporal_cuda(
    dish,
    site_rates: np.ndarray,
    stim_pad_indices: np.ndarray,
    warmup_steps: int,
    frame_steps: int,
    response_steps: int,
    n_bins: int,
    record_mode: str = "response",
    return_pulses: bool = False,
):
    if not cuda_available():
        raise RuntimeError("CUDA is not available")
    return _run_spatiotemporal_torch(
        dish,
        site_rates,
        stim_pad_indices,
        warmup_steps,
        frame_steps,
        response_steps,
        n_bins,
        record_mode=record_mode,
        return_pulses=return_pulses,
        torch_device=torch.device("cuda"),
    )
