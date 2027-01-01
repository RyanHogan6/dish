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


def _run_spatiotemporal_sequence_torch(
    dish,
    video_rates: np.ndarray,
    stim_pad_indices: np.ndarray,
    warmup_steps: int,
    frame_steps: int,
    gap_steps: int,
    response_steps: int,
    n_bins: int,
    record_final_only: bool = True,
    torch_device: torch.device | str = "cuda",
    reset_between_frames: bool = False,
) -> np.ndarray:
    cfg = dish.config
    stim = np.clip(np.asarray(video_rates, dtype=F32), 0.0, 1.0)
    if stim.ndim != 4:
        raise ValueError(
            f"Expected (batch, video_frames, pulse_frames, sites) rates, got {stim.shape}"
        )
    pad_index = np.asarray(stim_pad_indices, dtype=np.int64)
    if pad_index.ndim != 1 or pad_index.shape[0] != stim.shape[3]:
        raise ValueError("stim_pad_indices must match the site count")
    if np.any(pad_index < 0) or np.any(pad_index >= cfg.n_pads):
        raise ValueError("stim_pad_indices must land on the 64-pad grid")
    if int(warmup_steps) < 0 or int(gap_steps) < 0 or int(frame_steps) < 1:
        raise ValueError("warmup_steps >= 0, gap_steps >= 0, frame_steps >= 1 required")
    if int(response_steps) < 0 or int(n_bins) < 0:
        raise ValueError("response_steps and n_bins must be non-negative")
    if int(response_steps) > 0 and (int(n_bins) == 0 or int(response_steps) % int(n_bins) != 0):
        raise ValueError("response_steps must be divisible by positive n_bins")
    if int(response_steps) == 0 and int(n_bins) != 0:
        raise ValueError("n_bins must be 0 when response_steps is 0")
    if int(cfg.response_delay_steps) < 0:
        raise ValueError("response_delay_steps must be non-negative")

    device = torch.device(torch_device)
    batch, n_video_frames, n_pulse_frames, n_sites = stim.shape
    if n_video_frames < 1 or n_pulse_frames < 1:
        raise ValueError("n_video_frames and n_pulse_frames must be >= 1")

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

    video_frame_steps = n_pulse_frames * int(frame_steps)
    stride = video_frame_steps + int(gap_steps)
    stim_start = int(warmup_steps)
    stim_end = stim_start + (n_video_frames - 1) * stride + video_frame_steps
    delay_steps = int(cfg.response_delay_steps) if int(response_steps) > 0 else 0
    record_response_start = stim_end + delay_steps
    total_steps = stim_end + (delay_steps + int(response_steps) if int(response_steps) > 0 else 0)
    response_bin_width = max(int(response_steps) // max(int(n_bins), 1), 1)

    stim_bins_out = n_pulse_frames if record_final_only else (n_video_frames * n_pulse_frames)
    binned = torch.zeros((batch, stim_bins_out + int(n_bins), n), device=device, dtype=torch.float32)

    noise_scale = float(cfg.membrane_noise_scale if cfg.membrane_noise else 0.0)
    even_remainder = np.zeros((batch, n_sites), dtype=F32)
    even_schedule = np.zeros((batch, int(frame_steps), n_sites), dtype=bool)
    last_global_pframe = -1
    pulse_scale = float(cfg.max_rate_hz * cfg.dt / 1000.0)
    amplitude = float(cfg.pulse_amplitude)
    fire_at = (np.arange(n_sites) * int(cfg.stagger_steps)) % int(frame_steps)

    for k in range(total_steps):
        if reset_between_frames and stim_start <= k < stim_end:
            rel_reset = k - stim_start
            vf_reset = rel_reset // stride
            within_reset = rel_reset % stride
            if vf_reset > 0 and within_reset == 0:
                v = torch.full((batch, n), -65.0, device=device, dtype=torch.float32)
                u = b * v
                i_syn = torch.zeros((batch, n), device=device, dtype=torch.float32)
                spikes = torch.zeros((batch, n), device=device, dtype=torch.float32)
                even_remainder = np.zeros((batch, n_sites), dtype=F32)
                last_global_pframe = -1
        i_syn = i_syn * syn_decay
        i_syn = i_syn + spikes @ weights
        if noise_scale > 0:
            noise = dish._rng.standard_normal((batch, n), dtype=F32)
            current = i_syn + (noise_sd * noise_scale) * torch.as_tensor(
                noise, device=device, dtype=torch.float32
            )
        else:
            current = i_syn

        in_stim = False
        vf = -1
        pframe = -1
        if stim_start <= k < stim_end:
            rel = k - stim_start
            vf = rel // stride
            within = rel % stride
            if within < video_frame_steps:
                in_stim = True
                pframe = within // int(frame_steps)
                step_in_frame = within % int(frame_steps)
                global_pframe = vf * n_pulse_frames + pframe
                rates_now = stim[:, vf, pframe, :]
                if cfg.pulse_mode == "amplitude":
                    pulses_np = np.zeros((batch, n_sites), dtype=F32)
                    pulses_np[:, fire_at == step_in_frame] = rates_now[:, fire_at == step_in_frame]
                elif cfg.pulse_mode == "even":
                    if global_pframe != last_global_pframe:
                        expected = rates_now * F32(
                            cfg.max_rate_hz * int(frame_steps) * cfg.dt / 1000.0
                        )
                        even_remainder = even_remainder + expected
                        n_fire = np.floor(even_remainder).astype(np.int32)
                        even_remainder = even_remainder - n_fire.astype(F32)
                        even_schedule = np.zeros((batch, int(frame_steps), n_sites), dtype=bool)
                        for b_i in range(batch):
                            for s_i in range(n_sites):
                                count = int(n_fire[b_i, s_i])
                                if count <= 0:
                                    continue
                                slots = np.linspace(0, int(frame_steps) - 1, count)
                                even_schedule[b_i, np.rint(slots).astype(np.int32), s_i] = True
                        last_global_pframe = global_pframe
                    pulses_np = even_schedule[:, step_in_frame, :].astype(F32)
                else:
                    p_pulse = rates_now * F32(pulse_scale)
                    pulses_np = (dish._rng.uniform(size=(batch, n_sites)) < p_pulse).astype(F32)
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

        if in_stim:
            if record_final_only:
                if vf == n_video_frames - 1:
                    binned[:, pframe, :] += spikes
            else:
                binned[:, vf * n_pulse_frames + pframe, :] += spikes
        if int(response_steps) > 0 and k >= record_response_start:
            bin_i = (k - record_response_start) // response_bin_width
            binned[:, stim_bins_out + bin_i, :] += spikes

    return binned.detach().cpu().numpy().astype(F32)


def run_spatiotemporal_sequence_cuda(
    dish,
    video_rates: np.ndarray,
    stim_pad_indices: np.ndarray,
    warmup_steps: int,
    frame_steps: int,
    gap_steps: int,
    response_steps: int,
    n_bins: int,
    record_final_only: bool = True,
    reset_between_frames: bool = False,
) -> np.ndarray:
    if not cuda_available():
        raise RuntimeError("CUDA is not available")
    return _run_spatiotemporal_sequence_torch(
        dish,
        video_rates,
        stim_pad_indices,
        warmup_steps,
        frame_steps,
        gap_steps,
        response_steps,
        n_bins,
        record_final_only=record_final_only,
        torch_device=torch.device("cuda"),
        reset_between_frames=reset_between_frames,
    )
