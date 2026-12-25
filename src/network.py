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
        self._rng = np.random.default_rng(rng.integers(2**63))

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

    def transform(self, pad_rates: np.ndarray, batch_size: int) -> np.ndarray:
        chunks = []
        for start in range(0, pad_rates.shape[0], batch_size):
            chunks.append(self.run(pad_rates[start : start + batch_size]))
        return np.concatenate(chunks, axis=0)


def build_network(config: dict[str, Any]) -> SimulatedDish:
    return SimulatedDish(dish_config_from_yaml(config))
