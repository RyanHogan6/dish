"""Simulated dish: a flat sheet of spiking neurons on a 64-pad electrode grid.

The dish is untaught in milestone 2. Weights stay fixed. EEG is never an input.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


F32 = np.float32


@dataclass
class DishConfig:
    grid_rows: int
    grid_cols: int
    n_pads: int
    frac_exc: float
    conn_lambda: float
    mean_in_degree: float
    w_exc: float
    w_inh: float
    tau_syn: float
    noise_exc: float
    noise_inh: float
    dt: float
    n_steps: int
    warmup_steps: int
    max_rate_hz: float
    pulse_amplitude: float
    pad_spread: float
    seed: int
    noise_seed: int | None = None
    recurrent: bool = True
    recurrent_scale: float = 1.0
    membrane_noise: bool = True
    pulse_mode: str = "poisson"
    membrane_noise_scale: float = 1.0
    stagger_steps: int = 0
    response_delay_steps: int = 0
    reference_abs_row_sum: float | None = None

    @property
    def n_neurons(self) -> int:
        return self.grid_rows * self.grid_cols


def dish_config_from_yaml(config: dict[str, Any]) -> DishConfig:
    d = config["dish"]
    return DishConfig(
        grid_rows=int(d["grid_rows"]),
        grid_cols=int(d["grid_cols"]),
        n_pads=int(d["n_pads"]),
        frac_exc=float(d["frac_exc"]),
        conn_lambda=float(d["conn_lambda"]),
        mean_in_degree=float(d["mean_in_degree"]),
        w_exc=float(d["w_exc"]),
        w_inh=float(d["w_inh"]),
        tau_syn=float(d["tau_syn"]),
        noise_exc=float(d["noise_exc"]),
        noise_inh=float(d["noise_inh"]),
        dt=float(d["dt"]),
        n_steps=int(d["n_steps"]),
        warmup_steps=int(d["warmup_steps"]),
        max_rate_hz=float(d["max_rate_hz"]),
        pulse_amplitude=float(d["pulse_amplitude"]),
        pad_spread=float(d["pad_spread"]),
        seed=int(config["seed"]),
        noise_seed=(
            None if config.get("noise_seed") is None else int(config["noise_seed"])
        ),
        recurrent=bool(d.get("recurrent", True)),
        recurrent_scale=float(d.get("recurrent_scale", 1.0)),
        membrane_noise=bool(d.get("membrane_noise", True)),
        pulse_mode=str(d.get("pulse_mode", "poisson")),
        membrane_noise_scale=float(d.get("membrane_noise_scale", 1.0)),
        stagger_steps=int(d.get("stagger_steps", 0)),
        response_delay_steps=int(d.get("response_delay_steps", 0)),
        reference_abs_row_sum=(
            None
            if d.get("reference_abs_row_sum") is None
            else float(d["reference_abs_row_sum"])
        ),
    )


def _grid_positions(rows: int, cols: int) -> np.ndarray:
    ys = np.linspace(0.0, 1.0, rows)
    xs = np.linspace(0.0, 1.0, cols)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([yy.ravel(), xx.ravel()], axis=1)


class SimulatedDish:
    """Izhikevich sheet with distance-dependent wiring and 64 stimulation pads."""

    def __init__(self, config: DishConfig) -> None:
        if config.n_pads != 64:
            raise ValueError("The dish uses a 64-pad electrode grid")
        self.config = config
        rng = np.random.default_rng(config.seed)
        n = config.n_neurons
        self.n_exc = int(round(config.frac_exc * n))
        self.is_exc = np.zeros(n, dtype=bool)
        self.is_exc[: self.n_exc] = True

        self.positions = _grid_positions(config.grid_rows, config.grid_cols)
        r = rng.uniform(0.0, 1.0, n)
        self.a = np.where(self.is_exc, 0.02, 0.02 + 0.08 * r)
        self.b = np.where(self.is_exc, 0.2, 0.25 - 0.05 * r)
        self.c = np.where(self.is_exc, -65.0 + 15.0 * r**2, -65.0)
        self.d = np.where(self.is_exc, 8.0 - 6.0 * r**2, 2.0)
        self.noise_sd = np.where(self.is_exc, config.noise_exc, config.noise_inh)
        if not config.membrane_noise:
            self.noise_sd = np.zeros_like(self.noise_sd)

        diff = self.positions[:, None, :] - self.positions[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        kernel = np.exp(-dist / config.conn_lambda)
        np.fill_diagonal(kernel, 0.0)
        scale = config.mean_in_degree * n / kernel.sum()
        prob = np.clip(kernel * scale, 0.0, 1.0)
        mask = rng.uniform(size=(n, n)) < prob
        mags = rng.uniform(0.5, 1.5, size=(n, n))
        signs = np.where(self.is_exc, config.w_exc, -config.w_inh)[:, None]
        self.W = (mask * mags * signs).astype(F32)
        self.realized_mean_in_degree = float(mask.sum(axis=1).mean())
        self.mean_abs_row_sum = float(np.abs(self.W).sum(axis=1).mean())
        self.row_sum_scale = 1.0
        reference = config.reference_abs_row_sum
        if (
            reference is not None
            and self.mean_abs_row_sum > 0.0
            and abs(self.mean_abs_row_sum - float(reference)) / float(reference) > 0.10
        ):
            self.row_sum_scale = float(reference) / self.mean_abs_row_sum
            self.W = (self.W * F32(self.row_sum_scale)).astype(F32)
            self.mean_abs_row_sum = float(np.abs(self.W).sum(axis=1).mean())
        scale = float(config.recurrent_scale)
        if not np.isfinite(scale) or scale < 0.0:
            raise ValueError(f"recurrent_scale must be a finite value >= 0, got {scale}")
        if scale != 1.0:
            self.W = (self.W * F32(scale)).astype(F32)
        if not config.recurrent:
            self.W = np.zeros_like(self.W)

        pad_rows = int(np.sqrt(config.n_pads))
        pad_cols = config.n_pads // pad_rows
        self.pad_positions = _grid_positions(pad_rows, pad_cols)
        pad_dist = np.linalg.norm(
            self.pad_positions[:, None, :] - self.positions[None, :, :],
            axis=-1,
        )
        self.coupling = np.exp(
            -(pad_dist**2) / (2 * config.pad_spread**2)
        ).astype(F32)
        if config.pulse_mode not in {"poisson", "even", "amplitude"}:
            raise ValueError(f"Unknown pulse_mode {config.pulse_mode}")
        if config.noise_seed is None:
            self._rng = np.random.default_rng(rng.integers(2**63))
        else:
            self._rng = np.random.default_rng(int(config.noise_seed))

    def rates_to_pulses(self, rates: np.ndarray) -> np.ndarray:
        """Map 64 image numbers in [0, 1] to pad intensities."""
        if rates.ndim != 2 or rates.shape[1] != self.config.n_pads:
            raise ValueError(f"Expected (n, 64) rates, got {rates.shape}")
        return np.clip(rates, 0.0, 1.0).astype(F32)

    def run(self, pad_rates: np.ndarray) -> np.ndarray:
        """Return spike counts, shape (batch, n_neurons)."""
        cfg = self.config
        stim = self.rates_to_pulses(pad_rates)
        batch, n_pads = stim.shape
        n = cfg.n_neurons
        v = np.full((batch, n), -65.0, dtype=F32)
        u = (self.b * v).astype(F32)
        a, b, c, d = (x.astype(F32) for x in (self.a, self.b, self.c, self.d))
        noise_sd = self.noise_sd.astype(F32)
        i_syn = np.zeros((batch, n), dtype=F32)
        syn_decay = F32(np.exp(-cfg.dt / cfg.tau_syn))
        p_pulse = stim * F32(cfg.max_rate_hz * cfg.dt / 1000.0)
        spikes = np.zeros((batch, n), dtype=bool)
        counts = np.zeros((batch, n), dtype=F32)

        total_steps = cfg.warmup_steps + cfg.n_steps
        for k in range(total_steps):
            i_syn *= syn_decay
            if spikes.any():
                i_syn += spikes.astype(F32) @ self.W
            current = i_syn + noise_sd * self._rng.standard_normal(
                (batch, n), dtype=F32
            )
            if k >= cfg.warmup_steps:
                pulses = self._rng.uniform(size=(batch, n_pads)) < p_pulse
                if pulses.any():
                    current += (pulses.astype(F32) @ self.coupling) * F32(
                        cfg.pulse_amplitude
                    )
            for _ in range(2):
                v += F32(0.5) * (
                    F32(0.04) * v * v + F32(5.0) * v + F32(140.0) - u + current
                )
                np.minimum(v, F32(35.0), out=v)
                u += a * (b * v - u)
            spikes = v >= 30.0
            if spikes.any():
                v = np.where(spikes, c, v)
                u += spikes * d
            if k >= cfg.warmup_steps:
                counts += spikes
        return counts

    def begin_session(self, batch: int = 1) -> None:
        """Start a closed-loop session. Membrane state carries across steps."""
        cfg = self.config
        n = cfg.n_neurons
        self._session_batch = int(batch)
        self._session_v = np.full((self._session_batch, n), -65.0, dtype=F32)
        self._session_u = (self.b * self._session_v).astype(F32)
        self._session_i_syn = np.zeros((self._session_batch, n), dtype=F32)
        self._session_spikes = np.zeros((self._session_batch, n), dtype=bool)

    def step_pads(self, pad_rates: np.ndarray) -> np.ndarray:
        """Advance one closed-loop step and return boolean spikes.

        pad_rates: (batch, 64) intensities in [0, 1].
        """
        if not hasattr(self, "_session_v"):
            raise RuntimeError("Call begin_session() before step_pads()")
        cfg = self.config
        stim = self.rates_to_pulses(np.asarray(pad_rates, dtype=F32))
        if stim.shape[0] != self._session_batch:
            raise ValueError(
                f"Expected batch {self._session_batch}, got {stim.shape[0]}"
            )
        n = cfg.n_neurons
        a, b, c, d = (x.astype(F32) for x in (self.a, self.b, self.c, self.d))
        noise_sd = self.noise_sd.astype(F32)
        syn_decay = F32(np.exp(-cfg.dt / cfg.tau_syn))
        p_pulse = stim * F32(cfg.max_rate_hz * cfg.dt / 1000.0)
        v = self._session_v
        u = self._session_u
        i_syn = self._session_i_syn
        spikes = self._session_spikes
        i_syn *= syn_decay
        if spikes.any():
            i_syn += spikes.astype(F32) @ self.W
        current = i_syn + noise_sd * self._rng.standard_normal(
            (self._session_batch, n), dtype=F32
        )
        pulses = self._rng.uniform(size=stim.shape) < p_pulse
        if pulses.any():
            current += (pulses.astype(F32) @ self.coupling) * F32(cfg.pulse_amplitude)
        for _ in range(2):
            v += F32(0.5) * (
                F32(0.04) * v * v + F32(5.0) * v + F32(140.0) - u + current
            )
            np.minimum(v, F32(35.0), out=v)
            u += a * (b * v - u)
        spikes = v >= 30.0
        if spikes.any():
            v = np.where(spikes, c, v)
            u += spikes * d
        self._session_v = v
        self._session_u = u
        self._session_i_syn = i_syn
        self._session_spikes = spikes
        return spikes

    def transform(self, pad_rates: np.ndarray, batch_size: int) -> np.ndarray:
        n = int(pad_rates.shape[0])
        if n == 0:
            return np.zeros((0, self.config.n_neurons), dtype=F32)
        first = self.run(pad_rates[:batch_size])
        out = np.empty((n, first.shape[1]), dtype=first.dtype)
        out[: first.shape[0]] = first
        start = int(first.shape[0])
        while start < n:
            chunk = self.run(pad_rates[start : start + batch_size])
            out[start : start + chunk.shape[0]] = chunk
            start += int(chunk.shape[0])
        return out

    def run_spatiotemporal(
        self,
        site_rates: np.ndarray,
        stim_pad_indices: np.ndarray,
        warmup_steps: int,
        frame_steps: int,
        response_steps: int,
        n_bins: int,
        record_mode: str = "response",
        return_pulses: bool = False,
        device: str = "cpu",
    ):
        """Drive a few pads with a timed pulse sequence and return binned spikes.

        site_rates: (batch, n_frames, n_sites) in [0, 1]
        record_mode: response, stimulus, or both
        returns: (batch, n_bins_out, n_neurons)
        device: cpu, cuda, or auto
        """
        requested = str(device)
        if requested == "auto":
            from src.dish_cuda import cuda_available

            requested = "cuda" if cuda_available() else "cpu"
        if requested == "cuda":
            from src.dish_cuda import run_spatiotemporal_cuda

            return run_spatiotemporal_cuda(
                self,
                site_rates,
                stim_pad_indices,
                warmup_steps,
                frame_steps,
                response_steps,
                n_bins,
                record_mode=record_mode,
                return_pulses=return_pulses,
            )
        cfg = self.config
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

        batch, n_frames, n_sites = stim.shape
        n = cfg.n_neurons
        v = np.full((batch, n), -65.0, dtype=F32)
        u = (self.b * v).astype(F32)
        a, b, c, d = (x.astype(F32) for x in (self.a, self.b, self.c, self.d))
        noise_sd = self.noise_sd.astype(F32)
        i_syn = np.zeros((batch, n), dtype=F32)
        syn_decay = F32(np.exp(-cfg.dt / cfg.tau_syn))
        coupling = self.coupling[pad_index]
        spikes = np.zeros((batch, n), dtype=bool)
        stim_steps = n_frames * frame_steps
        if record_mode == "stimulus":
            n_bins_out = n_frames
        elif record_mode == "both":
            n_bins_out = n_frames + n_bins
        else:
            n_bins_out = n_bins
        binned = np.zeros((batch, n_bins_out, n), dtype=F32)
        delay_steps = 0 if record_mode == "stimulus" else int(cfg.response_delay_steps)
        total_steps = warmup_steps + stim_steps + (
            0 if record_mode == "stimulus" else delay_steps + response_steps
        )
        stim_start = warmup_steps
        stim_end = warmup_steps + stim_steps
        record_response_start = stim_end + delay_steps
        response_bin_width = max(response_steps // max(n_bins, 1), 1)
        delivered = np.zeros((batch, n_frames, n_sites), dtype=F32)
        noise_scale = F32(cfg.membrane_noise_scale if cfg.membrane_noise else 0.0)
        even_remainder = np.zeros((batch, n_sites), dtype=F32)
        even_schedule = np.zeros((batch, frame_steps, n_sites), dtype=bool)
        last_frame = -1

        for k in range(total_steps):
            i_syn *= syn_decay
            if spikes.any():
                i_syn += spikes.astype(F32) @ self.W
            if noise_scale > 0:
                current = i_syn + (noise_sd * noise_scale) * self._rng.standard_normal(
                    (batch, n), dtype=F32
                )
            else:
                current = i_syn
            in_stim = stim_start <= k < stim_end
            if in_stim:
                frame = (k - stim_start) // frame_steps
                p_pulse = stim[:, frame, :] * F32(cfg.max_rate_hz * cfg.dt / 1000.0)
                if cfg.pulse_mode == "amplitude":
                    step_in_frame = (k - stim_start) % frame_steps
                    pulses = np.zeros((batch, n_sites), dtype=F32)
                    fire_at = (np.arange(n_sites) * int(cfg.stagger_steps)) % frame_steps
                    pulses[:, fire_at == step_in_frame] = stim[:, frame, fire_at == step_in_frame]
                elif cfg.pulse_mode == "even":
                    if frame != last_frame:
                        expected = stim[:, frame, :] * F32(
                            cfg.max_rate_hz * frame_steps * cfg.dt / 1000.0
                        )
                        even_remainder = even_remainder + expected
                        n_fire = np.floor(even_remainder).astype(np.int32)
                        even_remainder = even_remainder - n_fire.astype(F32)
                        even_schedule = np.zeros((batch, frame_steps, n_sites), dtype=bool)
                        for b in range(batch):
                            for s in range(n_sites):
                                count = int(n_fire[b, s])
                                if count <= 0:
                                    continue
                                slots = np.linspace(0, frame_steps - 1, count)
                                even_schedule[b, np.rint(slots).astype(np.int32), s] = True
                        last_frame = frame
                    pulses = even_schedule[:, (k - stim_start) % frame_steps, :]
                else:
                    pulses = self._rng.uniform(size=(batch, n_sites)) < p_pulse
                delivered[:, frame, :] += pulses.astype(F32)
                if np.any(pulses):
                    current += (pulses.astype(F32) @ coupling) * F32(
                        cfg.pulse_amplitude
                    )
            for _ in range(2):
                v += F32(0.5) * (
                    F32(0.04) * v * v + F32(5.0) * v + F32(140.0) - u + current
                )
                np.minimum(v, F32(35.0), out=v)
                u += a * (b * v - u)
            spikes = v >= 30.0
            if spikes.any():
                v = np.where(spikes, c, v)
                u += spikes * d
            if in_stim and record_mode in {"stimulus", "both"}:
                binned[:, frame, :] += spikes
            if k >= record_response_start and record_mode in {"response", "both"}:
                bin_i = (k - record_response_start) // response_bin_width
                offset = n_frames if record_mode == "both" else 0
                binned[:, offset + bin_i, :] += spikes
        if return_pulses:
            return binned, delivered
        return binned

    def transform_spatiotemporal(
        self,
        site_rates: np.ndarray,
        batch_size: int,
        stim_pad_indices: np.ndarray,
        warmup_steps: int,
        frame_steps: int,
        response_steps: int,
        n_bins: int,
        record_mode: str = "response",
        return_pulses: bool = False,
        device: str = "cpu",
    ):
        n = int(site_rates.shape[0])
        if n == 0:
            raise ValueError("site_rates must contain at least one image")
        first = self.run_spatiotemporal(
            site_rates[:batch_size],
            stim_pad_indices,
            warmup_steps,
            frame_steps,
            response_steps,
            n_bins,
            record_mode=record_mode,
            return_pulses=return_pulses,
            device=device,
        )
        if return_pulses:
            first_binned, first_delivered = first
        else:
            first_binned = first
            first_delivered = None
        spikes = np.empty((n,) + first_binned.shape[1:], dtype=first_binned.dtype)
        spikes[: first_binned.shape[0]] = first_binned
        delivered = None
        if return_pulses:
            delivered = np.empty((n,) + first_delivered.shape[1:], dtype=first_delivered.dtype)
            delivered[: first_delivered.shape[0]] = first_delivered
        start = int(first_binned.shape[0])
        while start < n:
            result = self.run_spatiotemporal(
                site_rates[start : start + batch_size],
                stim_pad_indices,
                warmup_steps,
                frame_steps,
                response_steps,
                n_bins,
                record_mode=record_mode,
                return_pulses=return_pulses,
                device=device,
            )
            if return_pulses:
                binned, pulse_chunk = result
                delivered[start : start + binned.shape[0]] = pulse_chunk
            else:
                binned = result
            spikes[start : start + binned.shape[0]] = binned
            start += int(binned.shape[0])
        if return_pulses:
            return spikes, delivered
        return spikes

    def run_spatiotemporal_sequence(
        self,
        video_rates: np.ndarray,
        stim_pad_indices: np.ndarray,
        warmup_steps: int,
        frame_steps: int,
        gap_steps: int,
        response_steps: int,
        n_bins: int,
        record_final_only: bool = True,
        device: str = "cpu",
        reset_between_frames: bool = False,
    ) -> np.ndarray:
        """Stream a multi-frame video pulse sequence.

        video_rates: (batch, n_video_frames, n_pulse_frames, n_sites) in [0, 1]
        gap_steps: silent evolution steps between consecutive video frames
        record_final_only: if True, returns ONLY the final video frame's stimulus bins
            plus post-final-frame response bins: (batch, n_pulse_frames + n_bins, n_neurons).
            If False, returns all video frames' stimulus bins plus response bins.
        reset_between_frames: if True, reinitialize v, u, i_syn, and the spike
            buffer at the start of every video frame after the first. The main
            comparison keeps this False so dish state stays continuous.
        """
        requested = str(device)
        if requested == "auto":
            from src.dish_cuda import cuda_available

            requested = "cuda" if cuda_available() else "cpu"
        if requested == "cuda":
            from src.dish_cuda import run_spatiotemporal_sequence_cuda

            return run_spatiotemporal_sequence_cuda(
                self,
                video_rates,
                stim_pad_indices,
                warmup_steps,
                frame_steps,
                gap_steps,
                response_steps,
                n_bins,
                record_final_only=record_final_only,
                reset_between_frames=reset_between_frames,
            )

        cfg = self.config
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

        batch, n_video_frames, n_pulse_frames, n_sites = stim.shape
        if n_video_frames < 1 or n_pulse_frames < 1:
            raise ValueError("n_video_frames and n_pulse_frames must be >= 1")

        n = cfg.n_neurons
        v = np.full((batch, n), -65.0, dtype=F32)
        u = (self.b * v).astype(F32)
        a, b, c, d = (x.astype(F32) for x in (self.a, self.b, self.c, self.d))
        noise_sd = self.noise_sd.astype(F32)
        i_syn = np.zeros((batch, n), dtype=F32)
        syn_decay = F32(np.exp(-cfg.dt / cfg.tau_syn))
        coupling = self.coupling[pad_index]
        spikes = np.zeros((batch, n), dtype=bool)

        video_frame_steps = n_pulse_frames * int(frame_steps)
        stride = video_frame_steps + int(gap_steps)
        stim_start = int(warmup_steps)
        stim_end = stim_start + (n_video_frames - 1) * stride + video_frame_steps
        delay_steps = int(cfg.response_delay_steps) if int(response_steps) > 0 else 0
        record_response_start = stim_end + delay_steps
        total_steps = stim_end + (delay_steps + int(response_steps) if int(response_steps) > 0 else 0)
        response_bin_width = max(int(response_steps) // max(int(n_bins), 1), 1)

        stim_bins_out = n_pulse_frames if record_final_only else (n_video_frames * n_pulse_frames)
        binned = np.zeros((batch, stim_bins_out + int(n_bins), n), dtype=F32)

        noise_scale = F32(cfg.membrane_noise_scale if cfg.membrane_noise else 0.0)
        even_remainder = np.zeros((batch, n_sites), dtype=F32)
        even_schedule = np.zeros((batch, int(frame_steps), n_sites), dtype=bool)
        last_global_pframe = -1
        fire_at = (np.arange(n_sites) * int(cfg.stagger_steps)) % int(frame_steps)

        for k in range(total_steps):
            if reset_between_frames and stim_start <= k < stim_end:
                rel_reset = k - stim_start
                vf_reset = rel_reset // stride
                within_reset = rel_reset % stride
                if vf_reset > 0 and within_reset == 0:
                    v[:] = F32(-65.0)
                    u[:] = (b * v).astype(F32)
                    i_syn[:] = F32(0.0)
                    spikes[:] = False
                    even_remainder[:] = F32(0.0)
                    last_global_pframe = -1
            i_syn *= syn_decay
            if spikes.any():
                i_syn += spikes.astype(F32) @ self.W
            if noise_scale > 0:
                current = i_syn + (noise_sd * noise_scale) * self._rng.standard_normal(
                    (batch, n), dtype=F32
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
                        pulses = np.zeros((batch, n_sites), dtype=F32)
                        pulses[:, fire_at == step_in_frame] = rates_now[:, fire_at == step_in_frame]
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
                        pulses = even_schedule[:, step_in_frame, :]
                    else:
                        p_pulse = rates_now * F32(cfg.max_rate_hz * cfg.dt / 1000.0)
                        pulses = self._rng.uniform(size=(batch, n_sites)) < p_pulse
                    if np.any(pulses):
                        current = current + (pulses.astype(F32) @ coupling) * F32(
                            cfg.pulse_amplitude
                        )

            for _ in range(2):
                v += F32(0.5) * (
                    F32(0.04) * v * v + F32(5.0) * v + F32(140.0) - u + current
                )
                np.minimum(v, F32(35.0), out=v)
                u += a * (b * v - u)
            spikes = v >= 30.0
            if spikes.any():
                v = np.where(spikes, c, v)
                u += spikes * d

            if in_stim:
                if record_final_only:
                    if vf == n_video_frames - 1:
                        binned[:, pframe, :] += spikes
                else:
                    binned[:, vf * n_pulse_frames + pframe, :] += spikes
            if int(response_steps) > 0 and k >= record_response_start:
                bin_i = (k - record_response_start) // response_bin_width
                binned[:, stim_bins_out + bin_i, :] += spikes

        return binned

    def transform_spatiotemporal_sequence(
        self,
        video_rates: np.ndarray,
        batch_size: int,
        stim_pad_indices: np.ndarray,
        warmup_steps: int,
        frame_steps: int,
        gap_steps: int,
        response_steps: int,
        n_bins: int,
        record_final_only: bool = True,
        device: str = "cpu",
        reset_between_frames: bool = False,
    ) -> np.ndarray:
        n = int(video_rates.shape[0])
        if n == 0:
            raise ValueError("video_rates must contain at least one clip")
        first = self.run_spatiotemporal_sequence(
            video_rates[:batch_size],
            stim_pad_indices,
            warmup_steps,
            frame_steps,
            gap_steps,
            response_steps,
            n_bins,
            record_final_only=record_final_only,
            device=device,
            reset_between_frames=reset_between_frames,
        )
        out = np.empty((n,) + first.shape[1:], dtype=first.dtype)
        out[: first.shape[0]] = first
        start = int(first.shape[0])
        while start < n:
            chunk = self.run_spatiotemporal_sequence(
                video_rates[start : start + batch_size],
                stim_pad_indices,
                warmup_steps,
                frame_steps,
                gap_steps,
                response_steps,
                n_bins,
                record_final_only=record_final_only,
                device=device,
                reset_between_frames=reset_between_frames,
            )
            out[start : start + chunk.shape[0]] = chunk
            start += int(chunk.shape[0])
        return out


def build_network(config: dict[str, Any]) -> SimulatedDish:
    return SimulatedDish(dish_config_from_yaml(config))
