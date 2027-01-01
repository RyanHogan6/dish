"""Composable dish pipeline: visual features → pulses → simulated dish → readout.

Existing round scripts keep their own orchestration. This module wraps the
same train-only transforms, the Izhikevich simulator, and ridge / category
readouts behind small protocols so a caller can swap encoder, packaging, or
recurrence scale without rewriting the loop.

PCA, scalers, pulse transforms, crosstalk pad order, and readouts are fit on
training photographs only. Wetware backends are out of scope; ``DishBackend``
is the extension point.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

from src.encoders.base import ImageEncoder
from src.fast_ridge import PrecomputedRidge, resolve_device
from src.network import DishConfig, SimulatedDish, dish_config_from_yaml
from src.readout import FittedRidge, fit_ridge
from src.round3a import PADS_K64
from src.round4_packaging import (
    CrosstalkAwarePadOrder,
    PCASpectrumTransform,
    fit_crosstalk_aware_pad_order,
    fit_pca_spectrum_transform,
)
from src.spatiotemporal import SitePulseTransform, fit_site_pulse_transform
from src.stimulus import ImageFeatureTransform, fit_image_transform

F32 = np.float32

PULSE_MODES = ("site_pulse", "pca_spectrum", "pca_minmax")
READOUT_KINDS = ("ridge", "category")
RECURRENCE_OFF_ALIASES = frozenset({"connections_off", "off", "0", "0.0", "0.00"})


def _as_2d(features: np.ndarray) -> np.ndarray:
    arr = np.asarray(features, dtype=F32)
    if arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected >=2D features, got {features.shape}")
    return arr


def _flatten_spikes(spikes: np.ndarray) -> np.ndarray:
    arr = np.asarray(spikes, dtype=F32)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr.reshape(arr.shape[0], -1)


def parse_recurrence_scale(value: float | str | None) -> tuple[bool, float]:
    """Map a scale or ``connections_off`` alias to ``(recurrent, scale)``."""
    if value is None:
        return True, 1.0
    if isinstance(value, str):
        key = value.strip().lower()
        if key in RECURRENCE_OFF_ALIASES:
            return False, 0.0
        if key.startswith("scale_"):
            key = key[len("scale_") :]
        value = float(key)
    scale = float(value)
    if not np.isfinite(scale) or scale < 0.0:
        raise ValueError(f"recurrence_scale must be a finite value >= 0, got {value!r}")
    if scale == 0.0:
        return False, 0.0
    return True, scale


def _require_train_fit(obj: Any, *, what: str) -> None:
    split = getattr(obj, "fit_split_", None)
    n_fit = getattr(obj, "n_samples_fit_", None)
    if split != "train":
        raise RuntimeError(f"{what} must be fit on the training split, got fit_split_={split!r}")
    if n_fit is None or int(n_fit) <= 0:
        raise RuntimeError(f"{what} is missing a positive n_samples_fit_")


# ---------------------------------------------------------------------------
# Visual encoders
# ---------------------------------------------------------------------------


@runtime_checkable
class VisualEncoder(Protocol):
    """Maps photographs or already-cached arrays to a feature tensor."""

    name: str

    def encode(self, inputs: Any) -> np.ndarray:
        """Return features with a leading sample axis."""


class IdentityVisualEncoder:
    """Pass through cached encoder features or patch maps."""

    def __init__(self, name: str = "cached") -> None:
        self.name = str(name)

    def encode(self, inputs: Any) -> np.ndarray:
        return np.asarray(inputs, dtype=F32)


class PixelPCAVisualEncoder:
    """Flatten RGB pixels. Downstream ``pca_minmax`` packaging supplies the PCA."""

    def __init__(self, name: str = "pixel_pca") -> None:
        self.name = str(name)

    def encode(self, inputs: Any) -> np.ndarray:
        arr = np.asarray(inputs, dtype=F32)
        if arr.ndim == 1:
            return arr.reshape(1, -1)
        return arr.reshape(arr.shape[0], -1)


class ImageEncoderVisualEncoder:
    """Wrap an existing ``ImageEncoder`` (DINOv3 ViT-S/16, ConvNeXt, pixels)."""

    def __init__(self, encoder: ImageEncoder, *, name: str | None = None) -> None:
        self._encoder = encoder
        self.name = str(name or encoder.name)

    def encode(self, inputs: Any) -> np.ndarray:
        if isinstance(inputs, np.ndarray):
            return np.asarray(inputs, dtype=F32)
        paths = [Path(p) for p in inputs]
        return np.asarray(self._encoder.encode_paths(paths), dtype=F32)

    def encode_mid_patch_maps(
        self,
        paths: Sequence[Path | str],
        *,
        layer_index: int,
        pool_rows: int,
        pool_cols: int,
    ) -> np.ndarray:
        encode_maps = getattr(self._encoder, "encode_mid_patch_maps", None)
        if encode_maps is None:
            raise TypeError(f"{self.name} does not expose encode_mid_patch_maps")
        return np.asarray(
            encode_maps(
                [Path(p) for p in paths],
                layer_index=int(layer_index),
                pool_rows=int(pool_rows),
                pool_cols=int(pool_cols),
            ),
            dtype=F32,
        )


def build_visual_encoder(
    name: str,
    config: dict[str, Any] | None = None,
    *,
    encoder: ImageEncoder | None = None,
) -> VisualEncoder:
    """Construct a visual encoder by short name.

    ``dinov3_vits16`` / ``dinov3_convnext_tiny`` wrap ``DinoV3Encoder`` and need
    local weights. ``pixel_pca`` / ``pixels`` flatten pixels. ``cached`` is the
    identity used when features are already on disk.
    """
    key = str(name).strip().lower()
    if key in {"cached", "identity"}:
        return IdentityVisualEncoder(name=key)
    if key in {"pixel_pca", "pixels", "pixel"}:
        if encoder is not None:
            return ImageEncoderVisualEncoder(encoder, name="pixel_pca")
        return PixelPCAVisualEncoder()
    if encoder is not None:
        return ImageEncoderVisualEncoder(encoder, name=key)
    if config is None:
        raise ValueError(f"Visual encoder {name!r} needs a config or a prebuilt ImageEncoder")
    from src.encoders.dinov3 import DinoV3Encoder

    if key in {"dinov3", "dinov3_vits16", "dinov3_convnext_tiny", "convnext"}:
        return ImageEncoderVisualEncoder(DinoV3Encoder(config), name=key)
    raise ValueError(f"Unknown visual encoder {name!r}")


# ---------------------------------------------------------------------------
# Pulse encoders
# ---------------------------------------------------------------------------


@runtime_checkable
class PulseEncoder(Protocol):
    """Train-only map from visual features to ``(n, n_frames, n_sites)`` pulses."""

    name: str
    n_frames: int
    n_sites: int
    n_samples_fit_: int
    fit_split_: str

    def fit(self, train_features: np.ndarray) -> "PulseEncoder":
        ...

    def transform(self, features: np.ndarray) -> np.ndarray:
        ...


class _PulseEncoderBase:
    name: str
    n_frames: int
    n_sites: int
    n_samples_fit_: int
    fit_split_: str
    pad_order: CrosstalkAwarePadOrder | None

    def __init__(self) -> None:
        self.n_samples_fit_ = 0
        self.fit_split_ = ""
        self.pad_order = None
        self._fitted = False

    def _mark_fitted(self, n_samples: int) -> None:
        self.n_samples_fit_ = int(n_samples)
        self.fit_split_ = "train"
        self._fitted = True

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(f"{self.name} pulse encoder is not fitted")
        _require_train_fit(self, what=f"{self.name} pulse encoder")

    def _apply_pad_order(self, pulses: np.ndarray, *, fit: bool) -> np.ndarray:
        if not getattr(self, "crosstalk_opt", False):
            return pulses
        if fit:
            self.pad_order = fit_crosstalk_aware_pad_order(
                pulses,
                self.stim_pad_indices,
                pad_spread=float(self.pad_spread),
            )
            _require_train_fit(self.pad_order, what="crosstalk_opt pad order")
            if int(self.pad_order.n_samples_fit_) != int(pulses.shape[0]):
                raise RuntimeError("crosstalk_opt pad order was not fit on the training pulses")
        if self.pad_order is None:
            raise RuntimeError("crosstalk_opt pad order is not fitted")
        return self.pad_order.transform(pulses)


class SitePulseEncoder(_PulseEncoderBase):
    """Per-site PCA packaging (``site_pulse_transform`` / ``site_pulse_8x16``)."""

    def __init__(
        self,
        *,
        n_frames: int = 8,
        n_sites: int = 8,
        scale_min: float = 0.0,
        scale_max: float = 1.0,
        seed: int = 0,
        crosstalk_opt: bool = False,
        stim_pad_indices: Sequence[int] = PADS_K64,
        pad_spread: float = 0.18,
    ) -> None:
        super().__init__()
        self.name = "site_pulse"
        self.n_frames = int(n_frames)
        self.n_sites = int(n_sites)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.seed = int(seed)
        self.crosstalk_opt = bool(crosstalk_opt)
        self.stim_pad_indices = tuple(int(p) for p in stim_pad_indices)
        self.pad_spread = float(pad_spread)
        self.transform_: SitePulseTransform | None = None

    def fit(self, train_features: np.ndarray) -> "SitePulseEncoder":
        maps = np.asarray(train_features, dtype=F32)
        if maps.ndim != 4:
            raise ValueError(
                f"site_pulse expects patch maps (n, rows, cols, dim), got {maps.shape}"
            )
        config = {
            "seed": self.seed,
            "stimulus": {"n_sites": self.n_sites, "n_frames": self.n_frames},
            "image_features": {"scale_min": self.scale_min, "scale_max": self.scale_max},
        }
        if maps.shape[1] * maps.shape[2] != self.n_sites:
            from src.round4_packaging import fit_site_pulse_8x16_transform

            fitted = fit_site_pulse_8x16_transform(
                maps,
                n_frames=self.n_frames,
                n_pads=self.n_sites,
                scale_min=self.scale_min,
                scale_max=self.scale_max,
                seed=self.seed,
            )
        else:
            fitted = fit_site_pulse_transform(maps, config)
        if fitted.fit_split_ != "train" or int(fitted.n_samples_fit_) != int(maps.shape[0]):
            raise RuntimeError("site_pulse transform leaked a non-train fit")
        self.transform_ = fitted
        self._mark_fitted(maps.shape[0])
        pulses = np.asarray(fitted.transform(maps), dtype=F32)
        self._apply_pad_order(pulses, fit=True)
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        self._require_fitted()
        assert self.transform_ is not None
        pulses = np.asarray(self.transform_.transform(np.asarray(features, dtype=F32)), dtype=F32)
        return self._apply_pad_order(pulses, fit=False)


class PCAMinMaxPulseEncoder(_PulseEncoderBase):
    """Global PCA + per-slot min-max, reshaped to ``(n_frames, n_sites)``."""

    def __init__(
        self,
        *,
        n_frames: int = 8,
        n_sites: int = 8,
        scale_min: float = 0.0,
        scale_max: float = 1.0,
        seed: int = 0,
        crosstalk_opt: bool = False,
        stim_pad_indices: Sequence[int] = PADS_K64,
        pad_spread: float = 0.18,
    ) -> None:
        super().__init__()
        self.name = "pca_minmax"
        self.n_frames = int(n_frames)
        self.n_sites = int(n_sites)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.seed = int(seed)
        self.crosstalk_opt = bool(crosstalk_opt)
        self.stim_pad_indices = tuple(int(p) for p in stim_pad_indices)
        self.pad_spread = float(pad_spread)
        self.transform_: ImageFeatureTransform | None = None

    @property
    def k(self) -> int:
        return int(self.n_frames * self.n_sites)

    def fit(self, train_features: np.ndarray) -> "PCAMinMaxPulseEncoder":
        train = _as_2d(train_features)
        fitted = fit_image_transform(
            train,
            pca_dim=self.k,
            scale_min=self.scale_min,
            scale_max=self.scale_max,
            seed=self.seed,
        )
        if fitted.fit_split_ != "train" or int(fitted.n_samples_fit_) != int(train.shape[0]):
            raise RuntimeError("pca_minmax transform leaked a non-train fit")
        if fitted.pca.n_samples_ != train.shape[0] or fitted.scaler.n_samples_fit_ != train.shape[0]:
            raise RuntimeError("pca_minmax PCA/scaler was not fit on training rows only")
        self.transform_ = fitted
        self._mark_fitted(train.shape[0])
        pulses = fitted.transform(train).reshape(train.shape[0], self.n_frames, self.n_sites)
        self._apply_pad_order(np.asarray(pulses, dtype=F32), fit=True)
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        self._require_fitted()
        assert self.transform_ is not None
        arr = _as_2d(features)
        pulses = self.transform_.transform(arr).reshape(arr.shape[0], self.n_frames, self.n_sites)
        return self._apply_pad_order(np.asarray(pulses, dtype=F32), fit=False)


class PCASpectrumPulseEncoder(_PulseEncoderBase):
    """Spectrum-shaped global PCA with DCT (or stagger) temporal mixing."""

    def __init__(
        self,
        *,
        n_frames: int = 8,
        n_sites: int = 8,
        mixing: str = "dct",
        spectrum_gamma: float | None = None,
        target_pr: float | None = None,
        seed: int = 0,
        crosstalk_opt: bool = False,
        stim_pad_indices: Sequence[int] = PADS_K64,
        pad_spread: float = 0.18,
    ) -> None:
        super().__init__()
        self.name = "pca_spectrum"
        self.n_frames = int(n_frames)
        self.n_sites = int(n_sites)
        self.mixing = str(mixing)
        self.spectrum_gamma = spectrum_gamma
        self.target_pr = target_pr
        self.seed = int(seed)
        self.crosstalk_opt = bool(crosstalk_opt)
        self.stim_pad_indices = tuple(int(p) for p in stim_pad_indices)
        self.pad_spread = float(pad_spread)
        self.transform_: PCASpectrumTransform | None = None

    def fit(self, train_features: np.ndarray) -> "PCASpectrumPulseEncoder":
        train = _as_2d(train_features)
        fitted = fit_pca_spectrum_transform(
            train,
            n_frames=self.n_frames,
            n_sites=self.n_sites,
            mixing=self.mixing,
            spectrum_gamma=self.spectrum_gamma,
            target_pr=self.target_pr,
            seed=self.seed,
        )
        if fitted.fit_split_ != "train" or int(fitted.n_samples_fit_) != int(train.shape[0]):
            raise RuntimeError("pca_spectrum transform leaked a non-train fit")
        self.transform_ = fitted
        self._mark_fitted(train.shape[0])
        pulses = np.asarray(fitted.transform(train), dtype=F32)
        self._apply_pad_order(pulses, fit=True)
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        self._require_fitted()
        assert self.transform_ is not None
        pulses = np.asarray(self.transform_.transform(_as_2d(features)), dtype=F32)
        return self._apply_pad_order(pulses, fit=False)


def build_pulse_encoder(
    mode: str,
    *,
    n_frames: int = 8,
    n_sites: int = 8,
    crosstalk_opt: bool = False,
    stim_pad_indices: Sequence[int] = PADS_K64,
    pad_spread: float = 0.18,
    seed: int = 0,
    scale_min: float = 0.0,
    scale_max: float = 1.0,
    mixing: str = "dct",
    spectrum_gamma: float | None = None,
    target_pr: float | None = None,
) -> PulseEncoder:
    key = str(mode).strip().lower()
    common = dict(
        n_frames=n_frames,
        n_sites=n_sites,
        seed=seed,
        crosstalk_opt=crosstalk_opt,
        stim_pad_indices=stim_pad_indices,
        pad_spread=pad_spread,
    )
    if key in {"site_pulse", "site_pulse_transform", "site_pulse_8x16"}:
        return SitePulseEncoder(scale_min=scale_min, scale_max=scale_max, **common)
    if key in {"pca_minmax", "pca"}:
        return PCAMinMaxPulseEncoder(scale_min=scale_min, scale_max=scale_max, **common)
    if key in {"pca_spectrum", "pca_spectrum_dct", "pca_spectrum_stagger"}:
        mix = "stagger" if key.endswith("stagger") else mixing
        return PCASpectrumPulseEncoder(
            mixing=mix,
            spectrum_gamma=spectrum_gamma,
            target_pr=target_pr,
            **common,
        )
    raise ValueError(f"Unknown pulse mode {mode!r}; expected one of {PULSE_MODES}")


# ---------------------------------------------------------------------------
# Dish backend
# ---------------------------------------------------------------------------


@dataclass
class DishRunResult:
    spikes: np.ndarray
    firing_rate: float
    continuous: bool
    recurrence_scale: float
    recurrent: bool


@runtime_checkable
class DishBackend(Protocol):
    """Drive a dish with pulse tensors and return binned spikes."""

    recurrence_scale: float
    recurrent: bool

    def reset(self) -> None:
        ...

    def run(
        self,
        pulses: np.ndarray,
        *,
        continuous: bool = False,
        batch_size: int | None = None,
    ) -> DishRunResult:
        ...


def default_dish_mapping(
    *,
    seed: int = 0,
    noise_seed: int | None = 11,
    recurrence_scale: float | str = 1.0,
    pulse_amplitude: float = 36.0,
    pulse_mode: str = "amplitude",
) -> dict[str, Any]:
    """Minimal dish YAML-shaped config used by the pipeline defaults."""
    recurrent, scale = parse_recurrence_scale(recurrence_scale)
    return {
        "seed": int(seed),
        "noise_seed": None if noise_seed is None else int(noise_seed),
        "dish": {
            "grid_rows": 16,
            "grid_cols": 16,
            "n_pads": 64,
            "frac_exc": 0.8,
            "conn_lambda": 0.25,
            "mean_in_degree": 24,
            "w_exc": 1.6,
            "w_inh": 4.0,
            "tau_syn": 5.0,
            "noise_exc": 3.0,
            "noise_inh": 2.0,
            "dt": 1.0,
            "n_steps": 40,
            "warmup_steps": 8,
            "max_rate_hz": 80,
            "pulse_amplitude": float(pulse_amplitude),
            "pad_spread": 0.18,
            "batch_size": 32,
            "recurrent": recurrent,
            "recurrent_scale": scale,
            "membrane_noise": True,
            "pulse_mode": pulse_mode,
            "membrane_noise_scale": 1.0,
            "stagger_steps": 0,
            "response_delay_steps": 0,
            "frame_steps": 4,
            "response_steps": 8,
            "n_bins": 2,
        },
    }


class SimulatedDishBackend:
    """Simulator backend with configurable recurrence and optional carry-over state.

    Independent trials (``continuous=False``) reset membrane / synaptic state
    per batch, matching ``SimulatedDish.transform_spatiotemporal``. Continuous
    mode keeps ``(v, u, i_syn)`` across successive ``run`` calls so a sequence
    of pulse frames can be stepped without a reset.
    """

    def __init__(
        self,
        config: dict[str, Any] | DishConfig | None = None,
        *,
        recurrence_scale: float | str | None = None,
        stim_pad_indices: Sequence[int] = PADS_K64,
        record_mode: str = "response",
        device: str = "cpu",
        batch_size: int | None = None,
    ) -> None:
        if config is None:
            config = default_dish_mapping(recurrence_scale=1.0 if recurrence_scale is None else recurrence_scale)
        if isinstance(config, DishConfig):
            dish_cfg = config
            mapping = None
        else:
            mapping = dict(config)
            mapping["dish"] = dict(mapping["dish"])
            if recurrence_scale is not None:
                recurrent, scale = parse_recurrence_scale(recurrence_scale)
                mapping["dish"]["recurrent"] = recurrent
                mapping["dish"]["recurrent_scale"] = scale
            dish_cfg = dish_config_from_yaml(mapping)
        if recurrence_scale is not None and isinstance(config, DishConfig):
            recurrent, scale = parse_recurrence_scale(recurrence_scale)
            dish_cfg.recurrent = recurrent
            dish_cfg.recurrent_scale = scale
        self.config = dish_cfg
        self.mapping = mapping
        self.stim_pad_indices = np.asarray(list(stim_pad_indices), dtype=np.int64)
        self.record_mode = str(record_mode)
        self.device = str(device)
        self.batch_size = int(
            batch_size
            if batch_size is not None
            else (mapping["dish"].get("batch_size", 32) if mapping is not None else 32)
        )
        dish_block = mapping["dish"] if mapping is not None else {}
        self.warmup_steps = int(dish_block.get("warmup_steps", dish_cfg.warmup_steps))
        self.frame_steps = int(dish_block.get("frame_steps", 4))
        self.response_steps = int(dish_block.get("response_steps", 8))
        self.n_bins = int(dish_block.get("n_bins", 2))
        self.dish = SimulatedDish(dish_cfg)
        self.recurrent = bool(dish_cfg.recurrent)
        self.recurrence_scale = float(dish_cfg.recurrent_scale if dish_cfg.recurrent else 0.0)
        self._state: dict[str, np.ndarray] | None = None

    def reset(self) -> None:
        self._state = None

    def _fresh_state(self, batch: int) -> dict[str, np.ndarray]:
        n = self.config.n_neurons
        v = np.full((batch, n), -65.0, dtype=F32)
        u = (self.dish.b.astype(F32) * v).astype(F32)
        return {
            "v": v,
            "u": u,
            "i_syn": np.zeros((batch, n), dtype=F32),
            "spikes": np.zeros((batch, n), dtype=bool),
        }

    def run(
        self,
        pulses: np.ndarray,
        *,
        continuous: bool = False,
        batch_size: int | None = None,
    ) -> DishRunResult:
        stim = np.clip(np.asarray(pulses, dtype=F32), 0.0, 1.0)
        if stim.ndim != 3:
            raise ValueError(f"Expected pulses (n, frames, sites), got {stim.shape}")
        if stim.shape[2] != int(self.stim_pad_indices.shape[0]):
            raise ValueError(
                f"Pulse sites {stim.shape[2]} != stim pads {self.stim_pad_indices.shape[0]}"
            )
        n = int(stim.shape[0])
        chunk = int(self.batch_size if batch_size is None else batch_size)
        if n == 0:
            empty = np.zeros((0, self.n_bins, self.config.n_neurons), dtype=F32)
            return DishRunResult(
                spikes=empty,
                firing_rate=0.0,
                continuous=bool(continuous),
                recurrence_scale=self.recurrence_scale,
                recurrent=self.recurrent,
            )
        if continuous:
            spikes = self._run_continuous(stim)
        else:
            self.reset()
            pieces: list[np.ndarray] = []
            for start in range(0, n, chunk):
                pieces.append(self._run_independent(stim[start : start + chunk]))
            spikes = np.concatenate(pieces, axis=0)
        firing = float(np.mean(spikes, dtype=np.float64)) if spikes.size else 0.0
        return DishRunResult(
            spikes=np.asarray(spikes, dtype=F32),
            firing_rate=firing,
            continuous=bool(continuous),
            recurrence_scale=self.recurrence_scale,
            recurrent=self.recurrent,
        )

    def _run_independent(self, pulses: np.ndarray) -> np.ndarray:
        device = self.device
        if device == "auto":
            device = resolve_device("auto")
        binned = self.dish.transform_spatiotemporal(
            pulses,
            batch_size=int(pulses.shape[0]),
            stim_pad_indices=self.stim_pad_indices,
            warmup_steps=self.warmup_steps,
            frame_steps=self.frame_steps,
            response_steps=self.response_steps,
            n_bins=self.n_bins,
            record_mode=self.record_mode,
            device=device,
        )
        return np.asarray(binned, dtype=F32)

    def _run_continuous(self, pulses: np.ndarray) -> np.ndarray:
        """Step every sample, carrying membrane state across the batch axis.

        Each sample is one trial in a sequence: sample ``i+1`` starts from the
        membrane / synaptic state left by sample ``i``. Warmup runs only before
        the first sample of a continuous session.
        """
        batch = int(pulses.shape[0])
        n_frames = int(pulses.shape[1])
        n_sites = int(pulses.shape[2])
        n = self.config.n_neurons
        if self.record_mode == "stimulus":
            n_bins_out = n_frames
        elif self.record_mode == "both":
            n_bins_out = n_frames + self.n_bins
        else:
            n_bins_out = self.n_bins
        out = np.zeros((batch, n_bins_out, n), dtype=F32)
        coupling = self.dish.coupling[self.stim_pad_indices]
        a = self.dish.a.astype(F32)
        b = self.dish.b.astype(F32)
        c = self.dish.c.astype(F32)
        d = self.dish.d.astype(F32)
        noise_sd = self.dish.noise_sd.astype(F32)
        syn_decay = F32(np.exp(-self.config.dt / self.config.tau_syn))
        noise_scale = F32(self.config.membrane_noise_scale if self.config.membrane_noise else 0.0)
        pulse_scale = F32(self.config.max_rate_hz * self.config.dt / 1000.0)
        amplitude = F32(self.config.pulse_amplitude)
        delay_steps = 0 if self.record_mode == "stimulus" else int(self.config.response_delay_steps)
        response_bin_width = max(self.response_steps // max(self.n_bins, 1), 1)

        for i in range(batch):
            first = self._state is None
            if first:
                state = self._fresh_state(1)
            else:
                state = self._state
                if state["v"].shape[0] != 1:
                    raise RuntimeError("continuous dish state batch size must stay 1")
            v = state["v"]
            u = state["u"]
            i_syn = state["i_syn"]
            spikes = state["spikes"]
            stim = pulses[i : i + 1]
            stim_steps = n_frames * self.frame_steps
            warmup = self.warmup_steps if first else 0
            total_steps = warmup + stim_steps + (
                0 if self.record_mode == "stimulus" else delay_steps + self.response_steps
            )
            stim_start = warmup
            stim_end = warmup + stim_steps
            record_response_start = stim_end + delay_steps
            binned = np.zeros((1, n_bins_out, n), dtype=F32)
            even_remainder = np.zeros((1, n_sites), dtype=F32)
            even_schedule = np.zeros((1, self.frame_steps, n_sites), dtype=bool)
            last_frame = -1

            for k in range(total_steps):
                i_syn *= syn_decay
                if spikes.any():
                    i_syn += spikes.astype(F32) @ self.dish.W
                if noise_scale > 0:
                    current = i_syn + (noise_sd * noise_scale) * self.dish._rng.standard_normal(
                        (1, n), dtype=F32
                    )
                else:
                    current = i_syn
                in_stim = stim_start <= k < stim_end
                if in_stim:
                    frame = (k - stim_start) // self.frame_steps
                    step_in_frame = (k - stim_start) % self.frame_steps
                    if self.config.pulse_mode == "amplitude":
                        step_pulses = np.zeros((1, n_sites), dtype=F32)
                        fire_at = (np.arange(n_sites) * int(self.config.stagger_steps)) % self.frame_steps
                        step_pulses[:, fire_at == step_in_frame] = stim[:, frame, fire_at == step_in_frame]
                    elif self.config.pulse_mode == "even":
                        if frame != last_frame:
                            expected = stim[:, frame, :] * F32(
                                self.config.max_rate_hz * self.frame_steps * self.config.dt / 1000.0
                            )
                            even_remainder = even_remainder + expected
                            n_fire = np.floor(even_remainder).astype(np.int32)
                            even_remainder = even_remainder - n_fire.astype(F32)
                            even_schedule = np.zeros((1, self.frame_steps, n_sites), dtype=bool)
                            for s in range(n_sites):
                                count = int(n_fire[0, s])
                                if count <= 0:
                                    continue
                                slots = np.linspace(0, self.frame_steps - 1, count)
                                even_schedule[0, np.rint(slots).astype(np.int32), s] = True
                            last_frame = frame
                        step_pulses = even_schedule[:, step_in_frame, :]
                    else:
                        p_pulse = stim[:, frame, :] * pulse_scale
                        step_pulses = self.dish._rng.uniform(size=(1, n_sites)) < p_pulse
                    if np.any(step_pulses):
                        current = current + (step_pulses.astype(F32) @ coupling) * amplitude
                for _ in range(2):
                    v += F32(0.5) * (F32(0.04) * v * v + F32(5.0) * v + F32(140.0) - u + current)
                    np.minimum(v, F32(35.0), out=v)
                    u += a * (b * v - u)
                spikes = v >= 30.0
                if spikes.any():
                    v = np.where(spikes, c, v)
                    u += spikes * d
                if in_stim and self.record_mode in {"stimulus", "both"}:
                    binned[:, frame, :] += spikes
                if k >= record_response_start and self.record_mode in {"response", "both"}:
                    bin_i = (k - record_response_start) // response_bin_width
                    offset = n_frames if self.record_mode == "both" else 0
                    binned[:, offset + bin_i, :] += spikes

            out[i] = binned[0]
            self._state = {"v": v, "u": u, "i_syn": i_syn, "spikes": spikes}
        return out


# ---------------------------------------------------------------------------
# Readouts
# ---------------------------------------------------------------------------


@runtime_checkable
class Readout(Protocol):
    name: str
    n_samples_fit_: int
    fit_split_: str

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> "Readout":
        ...

    def predict(self, features: np.ndarray) -> np.ndarray:
        ...


class RidgeReadout:
    """Multi-output ridge regression, fit on training rows only."""

    def __init__(
        self,
        *,
        alpha: float = 100.0,
        fit_intercept: bool = True,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        self.name = "ridge"
        self.alpha = float(alpha)
        self.fit_intercept = bool(fit_intercept)
        self.seed = int(seed)
        self.device = str(device)
        self.n_samples_fit_ = 0
        self.fit_split_ = ""
        self._fitted: FittedRidge | None = None
        self._fast: PrecomputedRidge | None = None
        self._train_y: np.ndarray | None = None

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> "RidgeReadout":
        x = _flatten_spikes(train_x)
        y = np.asarray(train_y)
        if y.shape[0] != x.shape[0]:
            raise ValueError(f"train_x rows {x.shape[0]} != train_y rows {y.shape[0]}")
        config = {
            "seed": self.seed,
            "ridge": {"alpha": self.alpha, "fit_intercept": self.fit_intercept},
        }
        fitted = fit_ridge(x, y, config)
        if fitted.fit_split_ != "train" or int(fitted.n_samples_fit_) != int(x.shape[0]):
            raise RuntimeError("ridge readout leaked a non-train fit")
        self._fitted = fitted
        self.n_samples_fit_ = int(x.shape[0])
        self.fit_split_ = "train"
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        _require_train_fit(self, what="ridge readout")
        if self._fitted is None:
            raise RuntimeError("ridge readout is not fitted")
        return np.asarray(self._fitted.predict(_flatten_spikes(features)))


def _one_hot(labels: np.ndarray, n_classes: int) -> np.ndarray:
    y = np.asarray(labels, dtype=np.int64)
    out = np.zeros((y.shape[0], int(n_classes)), dtype=np.float64)
    out[np.arange(y.shape[0]), y] = 1.0
    return out


def _ridge_predict_labels(
    train_x: np.ndarray,
    train_y: np.ndarray,
    eval_x: np.ndarray,
    alpha: float,
) -> np.ndarray:
    x_train = np.asarray(train_x, dtype=np.float64)
    x_eval = np.asarray(eval_x, dtype=np.float64)
    y_train = np.asarray(train_y, dtype=np.int64)
    n_classes = int(y_train.max()) + 1
    targets = _one_hot(y_train, n_classes)
    x_mean = x_train.mean(axis=0, keepdims=True)
    xc = x_train - x_mean
    yc = targets - targets.mean(axis=0, keepdims=True)
    n_samples, n_features = xc.shape
    if n_features <= n_samples:
        gram = xc.T @ xc
        gram.flat[:: n_features + 1] += float(alpha)
        weights = np.linalg.solve(gram, xc.T @ yc)
    else:
        gram = xc @ xc.T
        gram.flat[:: n_samples + 1] += float(alpha)
        weights = xc.T @ np.linalg.solve(gram, yc)
    intercept = targets.mean(axis=0) - x_mean.ravel() @ weights
    scores = (x_eval @ weights) + intercept
    return np.argmax(scores, axis=1).astype(np.int64)


class CategoryReadout:
    """Linear ridge classifier over one-hot labels, fit on training rows only."""

    def __init__(self, *, alpha: float = 100.0, seed: int = 0) -> None:
        self.name = "category"
        self.alpha = float(alpha)
        self.seed = int(seed)
        self.n_samples_fit_ = 0
        self.fit_split_ = ""
        self._train_x: np.ndarray | None = None
        self._train_y: np.ndarray | None = None
        self.n_classes_: int = 0

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> "CategoryReadout":
        x = _flatten_spikes(train_x).astype(np.float64)
        y = np.asarray(train_y, dtype=np.int64)
        if y.ndim != 1:
            raise ValueError(f"category labels must be 1D, got {y.shape}")
        if y.shape[0] != x.shape[0]:
            raise ValueError(f"train_x rows {x.shape[0]} != train_y rows {y.shape[0]}")
        self._train_x = x
        self._train_y = y
        self.n_classes_ = int(y.max()) + 1
        self.n_samples_fit_ = int(x.shape[0])
        self.fit_split_ = "train"
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        _require_train_fit(self, what="category readout")
        if self._train_x is None or self._train_y is None:
            raise RuntimeError("category readout is not fitted")
        return _ridge_predict_labels(
            self._train_x,
            self._train_y,
            _flatten_spikes(features),
            self.alpha,
        )


def build_readout(kind: str = "ridge", **kwargs: Any) -> Readout:
    key = str(kind).strip().lower()
    if key in {"ridge", "eeg", "regression"}:
        return RidgeReadout(**kwargs)
    if key in {"category", "classification", "linear_category"}:
        return CategoryReadout(**kwargs)
    raise ValueError(f"Unknown readout {kind!r}; expected one of {READOUT_KINDS}")


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


@dataclass
class PipelineResult:
    features: np.ndarray
    pulses: np.ndarray
    spikes: np.ndarray
    predictions: np.ndarray
    firing_rate: float
    extras: dict[str, Any] = field(default_factory=dict)


class DishPipeline:
    """Fit pulse packaging + readout on training rows, then run held-out features.

    ``fit(train_features, train_targets)`` encodes (or accepts) training
    features, fits the pulse encoder, drives the dish, and fits the readout.
    ``run(features)`` applies the frozen transforms. Held-out rows never enter
    PCA, scalers, pad order, or readout fits.
    """

    def __init__(
        self,
        *,
        visual_encoder: VisualEncoder | None = None,
        pulse_encoder: PulseEncoder | None = None,
        dish: DishBackend | None = None,
        readout: Readout | None = None,
        use_dish: bool = True,
        continuous: bool = False,
    ) -> None:
        self.visual_encoder = visual_encoder or IdentityVisualEncoder()
        self.pulse_encoder = pulse_encoder or PCAMinMaxPulseEncoder()
        self.dish = dish or SimulatedDishBackend()
        self.readout = readout or RidgeReadout()
        self.use_dish = bool(use_dish)
        self.continuous = bool(continuous)
        self.n_samples_fit_ = 0
        self.fit_split_ = ""
        self._fitted = False

    def _encode(self, features: Any) -> np.ndarray:
        return np.asarray(self.visual_encoder.encode(features), dtype=F32)

    def _drive(self, pulses: np.ndarray) -> tuple[np.ndarray, float]:
        if not self.use_dish:
            flat = pulses.reshape(pulses.shape[0], -1).astype(F32)
            return flat, float("nan")
        result = self.dish.run(pulses, continuous=self.continuous)
        return result.spikes, float(result.firing_rate)

    def fit(self, train_features: Any, train_targets: np.ndarray) -> "DishPipeline":
        encoded = self._encode(train_features)
        n_train = int(encoded.shape[0])
        targets = np.asarray(train_targets)
        if targets.shape[0] != n_train:
            raise ValueError(
                f"train_targets rows {targets.shape[0]} != train_features rows {n_train}"
            )
        self.pulse_encoder.fit(encoded)
        _require_train_fit(self.pulse_encoder, what="pulse encoder")
        if int(self.pulse_encoder.n_samples_fit_) != n_train:
            raise RuntimeError(
                "pulse encoder n_samples_fit_ "
                f"{self.pulse_encoder.n_samples_fit_} != training rows {n_train}"
            )
        pulses = np.asarray(self.pulse_encoder.transform(encoded), dtype=F32)
        spikes, _firing = self._drive(pulses)
        self.readout.fit(spikes, targets)
        _require_train_fit(self.readout, what="readout")
        if int(self.readout.n_samples_fit_) != n_train:
            raise RuntimeError(
                f"readout n_samples_fit_ {self.readout.n_samples_fit_} != training rows {n_train}"
            )
        self.n_samples_fit_ = n_train
        self.fit_split_ = "train"
        self._fitted = True
        return self

    def run(self, features: Any) -> PipelineResult:
        if not self._fitted:
            raise RuntimeError("DishPipeline.run() requires a prior fit() on training rows")
        _require_train_fit(self, what="DishPipeline")
        encoded = self._encode(features)
        pulses = np.asarray(self.pulse_encoder.transform(encoded), dtype=F32)
        spikes, firing = self._drive(pulses)
        predictions = np.asarray(self.readout.predict(spikes))
        return PipelineResult(
            features=encoded,
            pulses=pulses,
            spikes=np.asarray(spikes),
            predictions=predictions,
            firing_rate=firing,
            extras={
                "n_samples_fit": int(self.n_samples_fit_),
                "fit_split": self.fit_split_,
                "pulse_mode": getattr(self.pulse_encoder, "name", ""),
                "readout": getattr(self.readout, "name", ""),
                "use_dish": self.use_dish,
                "continuous": self.continuous,
            },
        )


def build_pipeline(
    *,
    visual: str | VisualEncoder = "cached",
    pulse: str | PulseEncoder = "pca_minmax",
    readout: str | Readout = "ridge",
    recurrence_scale: float | str = 1.0,
    n_frames: int = 8,
    n_sites: int = 8,
    crosstalk_opt: bool = False,
    stim_pad_indices: Sequence[int] = PADS_K64,
    dish_config: dict[str, Any] | None = None,
    use_dish: bool = True,
    continuous: bool = False,
    seed: int = 0,
    config: dict[str, Any] | None = None,
) -> DishPipeline:
    """Convenience constructor for the common encoder / pulse / dish / readout stack."""
    visual_encoder = (
        visual
        if not isinstance(visual, str)
        else build_visual_encoder(visual, config)
    )
    pulse_encoder = (
        pulse
        if not isinstance(pulse, str)
        else build_pulse_encoder(
            pulse,
            n_frames=n_frames,
            n_sites=n_sites,
            crosstalk_opt=crosstalk_opt,
            stim_pad_indices=stim_pad_indices,
            seed=seed,
        )
    )
    mapping = dish_config if dish_config is not None else default_dish_mapping(
        seed=seed,
        recurrence_scale=recurrence_scale,
    )
    dish = SimulatedDishBackend(
        mapping,
        recurrence_scale=recurrence_scale,
        stim_pad_indices=stim_pad_indices,
    )
    readout_obj = readout if not isinstance(readout, str) else build_readout(readout, seed=seed)
    return DishPipeline(
        visual_encoder=visual_encoder,
        pulse_encoder=pulse_encoder,
        dish=dish,
        readout=readout_obj,
        use_dish=use_dish,
        continuous=continuous,
    )
