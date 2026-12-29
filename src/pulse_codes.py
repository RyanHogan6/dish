"""Deliver pulse codes without a dish, so input loss can be scored alone."""

from __future__ import annotations

import numpy as np


def expected_pulses(rates: np.ndarray, max_rate_hz: float, frame_steps: int, dt: float) -> np.ndarray:
    return rates * (max_rate_hz * frame_steps * dt / 1000.0)


def deliver_amplitude(rates: np.ndarray) -> np.ndarray:
    """One pulse per site per frame. Strength carries the 0-to-1 value."""
    return np.clip(np.asarray(rates, dtype=np.float32), 0.0, 1.0)


def deliver_poisson(
    rates: np.ndarray,
    max_rate_hz: float,
    frame_steps: int,
    dt: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = rates * (max_rate_hz * dt / 1000.0)
    counts = np.zeros(rates.shape, dtype=np.float32)
    for _ in range(frame_steps):
        counts += (rng.uniform(size=rates.shape) < p).astype(np.float32)
    return counts


def deliver_even(
    rates: np.ndarray,
    max_rate_hz: float,
    frame_steps: int,
    dt: float,
) -> np.ndarray:
    expected = expected_pulses(rates, max_rate_hz, frame_steps, dt)
    remainder = np.zeros(rates.shape[0:1] + rates.shape[2:], dtype=np.float32)
    counts = np.zeros(rates.shape, dtype=np.float32)
    for frame in range(rates.shape[1]):
        remainder = remainder + expected[:, frame, :]
        n_fire = np.floor(remainder)
        remainder = remainder - n_fire
        counts[:, frame, :] = n_fire
    return counts.astype(np.float32)
