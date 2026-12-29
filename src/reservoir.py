"""Echo-state reservoir used as a known dynamical baseline for the same pulses."""

from __future__ import annotations

from typing import Any

import numpy as np


class EchoStateReservoir:
    def __init__(self, n_inputs: int, config: dict[str, Any], seed: int) -> None:
        spec = config["reservoir"]
        n_hidden = int(spec["n_hidden"])
        rng = np.random.default_rng(seed)
        self.n_hidden = n_hidden
        self.leak = float(spec["leak"])
        self.input_scale = float(spec["input_scale"])
        win = rng.uniform(-1.0, 1.0, size=(n_hidden, n_inputs)).astype(np.float32)
        weights = rng.normal(0.0, 1.0, size=(n_hidden, n_hidden)).astype(np.float32)
        radius = float(np.max(np.abs(np.linalg.eigvals(weights))))
        if radius == 0:
            raise RuntimeError("Reservoir recurrent matrix has zero spectral radius")
        weights *= float(spec["spectral_radius"]) / radius
        self.win = win
        self.weights = weights.astype(np.float32)

    def run(self, pulses: np.ndarray) -> np.ndarray:
        """pulses: (batch, frames, sites) -> states (batch, frames, hidden)."""
        batch, n_frames, _n_sites = pulses.shape
        state = np.zeros((batch, self.n_hidden), dtype=np.float32)
        states = np.zeros((batch, n_frames, self.n_hidden), dtype=np.float32)
        for frame in range(n_frames):
            drive = pulses[:, frame, :] @ self.win.T
            recurrent = state @ self.weights.T
            updated = np.tanh(self.input_scale * drive + recurrent)
            state = (1.0 - self.leak) * state + self.leak * updated
            states[:, frame, :] = state
        return states

    def transform(self, pulses: np.ndarray) -> np.ndarray:
        states = self.run(pulses)
        return states.reshape(states.shape[0], -1).astype(np.float32)
