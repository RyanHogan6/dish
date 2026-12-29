"""Pulse adapter and dish stand-in. The dish itself stays frozen."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from src.spatiotemporal import SitePulseTransform, _as_sites


class DishStandIn(nn.Module):
    """Predict mean spike counts and log-variance from 64 pulse strengths."""

    def __init__(self, n_in: int, n_out: int, hidden: int, depth: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = n_in
        for _ in range(depth):
            layers.append(nn.Linear(width, hidden))
            layers.append(nn.ReLU())
            width = hidden
        self.body = nn.Sequential(*layers)
        self.mean_head = nn.Linear(width, n_out)
        self.logvar_head = nn.Linear(width, n_out)

    def forward(self, pulses: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.body(pulses)
        mean = torch.relu(self.mean_head(hidden))
        logvar = self.logvar_head(hidden).clamp(-8.0, 6.0)
        return mean, logvar


class LinearPulseAdapter(nn.Module):
    """Map each site's 384-d DINOv3 vector to 8 pulse strengths."""

    def __init__(
        self,
        n_in: int,
        n_frames: int,
        n_sites: int,
        scale_min: np.ndarray,
        scale_max: np.ndarray,
    ) -> None:
        super().__init__()
        self.n_frames = n_frames
        self.n_sites = n_sites
        self.linear = nn.Linear(n_in, n_frames)
        self.register_buffer("scale_min", torch.from_numpy(scale_min.astype(np.float32)))
        self.register_buffer("scale_max", torch.from_numpy(scale_max.astype(np.float32)))

    def forward(self, sites: torch.Tensor) -> torch.Tensor:
        # sites: (batch, n_sites, n_in) -> (batch, n_frames, n_sites)
        raw = self.linear(sites)
        flat = raw.reshape(raw.shape[0], -1)
        span = torch.where(
            self.scale_max > self.scale_min,
            self.scale_max - self.scale_min,
            torch.ones_like(self.scale_max),
        )
        scaled = (flat - self.scale_min) / span
        scaled = torch.clamp(scaled, 0.0, 1.0)
        return scaled.reshape(raw.shape[0], self.n_frames, self.n_sites)


class TwoLayerPulseAdapter(nn.Module):
    """Small per-site network from DINOv3 features to pulse strengths."""

    def __init__(self, n_in: int, n_frames: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_frames),
        )

    def forward(self, sites: torch.Tensor) -> torch.Tensor:
        pulses = torch.sigmoid(self.net(sites))
        return pulses.transpose(1, 2)


def pca_adapter_from_transform(transform: SitePulseTransform) -> LinearPulseAdapter:
    pca = transform.pca
    adapter = LinearPulseAdapter(
        pca.components_.shape[1],
        pca.components_.shape[0],
        transform.n_sites,
        transform.scaler.min_,
        transform.scaler.max_,
    )
    with torch.no_grad():
        adapter.linear.weight.copy_(torch.from_numpy(pca.components_.astype(np.float32)))
        adapter.linear.bias.copy_(
            torch.from_numpy((-pca.mean_ @ pca.components_.T).astype(np.float32))
        )
    return adapter


def maps_to_sites(maps: np.ndarray, n_sites: int) -> np.ndarray:
    return _as_sites(maps, n_sites).astype(np.float32)


def alter_pulses(rates: np.ndarray, noise_std: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = rates + rng.normal(0.0, noise_std, size=rates.shape).astype(np.float32)
    return np.clip(noisy, 0.0, 1.0).astype(np.float32)


def blend_pulses(rates: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    other = rng.permutation(rates.shape[0])
    mix = rng.uniform(0.25, 0.75, size=(rates.shape[0], 1, 1)).astype(np.float32)
    blended = mix * rates + (1.0 - mix) * rates[other]
    return np.clip(blended, 0.0, 1.0).astype(np.float32)


def random_pulses(n_patterns: int, n_frames: int, n_sites: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=(n_patterns, n_frames, n_sites)).astype(np.float32)


def standin_loss(
    mean: torch.Tensor,
    logvar: torch.Tensor,
    observed: torch.Tensor,
) -> torch.Tensor:
    """Heteroscedastic Gaussian loss from one noisy play of each pattern."""
    inv_var = torch.exp(-logvar)
    return torch.mean(0.5 * (logvar + (observed - mean) ** 2 * inv_var))


def center_features(values: np.ndarray) -> np.ndarray:
    return values - values.mean(axis=0, keepdims=True)
