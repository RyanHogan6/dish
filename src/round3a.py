"""Round 3a / Gate 3a: Matched-width dish carry-through across k in [64, 128].

Evaluates Gate 2 finalists dinov3_vits16 (Finalist A, pretrained_transformer) and
dinov3_convnext_tiny (Finalist B, convolutional) through the 256-neuron simulated
dish across:
  1. Matched width k = 64 (8 pads x 8 frames, pulse_amplitude = 36.0)
  2. Matched width k = 128 (16 pads x 8 frames, val-only amplitude calibration for ~2.0 spikes/bin)
  3. Matched score at equal width k = 64 (dinov3_vits16_matched_k64: train/val-only
     isotropic Gaussian pulse noise preserving full rank k = 64, closing Round 1's
     k = 1 dimensionality confound)

All PCA transforms, [0, 1] min-max scalers, k = 128 amplitude calibrations,
matched-score noise sigma calibrations, and Ridge alpha selections are fit
strictly on training / validation concepts only — never on held-out test data.
"""

from __future__ import annotations

import copy
import inspect
import os
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from src.checkpoint import (
    CheckpointCallback,
    CheckpointStore,
    atomic_write_json,
    atomic_write_text,
)
from src.fast_ridge import (
    EEGTargetSet,
    fast_choose_eeg_alpha_with_score,
    resolve_device,
    score_feature_matrix_targets,
)
from src.network import build_network
from src.round1 import paired_win_fraction
from src.spatiotemporal import fit_site_pulse_transform
from src.stimulus import ImageFeatureTransform, fit_image_transform

PADS_K64: tuple[int, ...] = (9, 12, 14, 17, 41, 44, 46, 49)
PADS_K128: tuple[int, ...] = (
    9,
    11,
    12,
    14,
    25,
    27,
    28,
    30,
    33,
    35,
    36,
    38,
    49,
    51,
    52,
    54,
)
DEFAULT_AMP_GRID: tuple[float, ...] = (8.0, 12.0, 16.0, 22.0, 28.0, 36.0, 44.0, 52.0, 64.0)
DEFAULT_TARGET_FIRING: float = 2.0
DEFAULT_SANITY_TARGET: float = 0.325
DEFAULT_SANITY_MIN: float = 0.309355
DEFAULT_SANITY_MAX: float = 0.338311
RECURRENCE_MODES: tuple[tuple[bool, str], ...] = (
    (True, "connections_on"),
    (False, "connections_off"),
)


def _is_arg_count_type_error(exc: TypeError) -> bool:
    msg = str(exc)
    return (
        "positional argument" in msg
        or "takes 0" in msg
        or "takes 1" in msg
        or "unexpected keyword argument" in msg
    )


def _wrap_on_checkpoint(
    callback: Callable[..., Any] | None,
) -> CheckpointCallback | None:
    """Adapt 0-arg (e.g. volume.commit), 1-arg (_make_checkpoint_committer), or 2-arg callbacks.

    Also handles bound wrapper objects (such as Modal's synchronicity-wrapped
    Volume.commit) whose inspect.signature() still exposes an unbound ``(self)``
    parameter while the callable itself accepts zero arguments.
    """
    if callback is None:
        return None
    try:
        sig = inspect.signature(callback)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        has_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
        arity = -1 if has_varargs else len(params)
    except (TypeError, ValueError):
        arity = -2

    def _wrapped(key: str, path: Path) -> None:
        info = {"key": key, "checkpoint_path": str(path)}
        if arity == 0:
            callback()
            return
        if arity == 1:
            try:
                callback(info)
            except TypeError as exc:
                if not _is_arg_count_type_error(exc):
                    raise
                callback()
            return
        if arity >= 2 or arity == -1:
            try:
                callback(key, path)
            except TypeError as exc:
                if not _is_arg_count_type_error(exc):
                    raise
                try:
                    callback(info)
                except TypeError as exc2:
                    if not _is_arg_count_type_error(exc2):
                        raise
                    callback()
            return
        try:
            callback(key, path)
        except TypeError as exc:
            if not _is_arg_count_type_error(exc):
                raise
            try:
                callback(info)
            except TypeError as exc2:
                if not _is_arg_count_type_error(exc2):
                    raise
                callback()

    return _wrapped


_adapt_checkpoint_callback = _wrap_on_checkpoint


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.tmp.{os.getpid()}.npy")
    np.save(tmp_path, array)
    os.replace(tmp_path, path)


def _width_config(r3a_cfg: dict[str, Any], k: int) -> dict[str, Any]:
    width_configs = r3a_cfg.get("width_configs", {})
    if int(k) in width_configs:
        return dict(width_configs[int(k)])
    if str(int(k)) in width_configs:
        return dict(width_configs[str(int(k))])
    if int(k) == 64:
        return {
            "n_sites": 8,
            "n_frames": 8,
            "stim_pad_indices": list(PADS_K64),
            "pulse_amplitude": 36.0,
            "calibrate_amplitude": False,
        }
    if int(k) == 128:
        return {
            "n_sites": 16,
            "n_frames": 8,
            "stim_pad_indices": list(PADS_K128),
            "pulse_amplitude": None,
            "calibrate_amplitude": True,
            "target_firing_rate": DEFAULT_TARGET_FIRING,
            "amplitude_grid": list(DEFAULT_AMP_GRID),
            "calibration_wiring_seed": 0,
            "calibration_noise_seed": 11,
        }
    raise KeyError(f"No Round 3a width_configs entry for k={k}")


def fit_pca_pulse_transform(
    train_features: np.ndarray,
    test_features: np.ndarray,
    *,
    k: int,
    n_frames: int,
    n_sites: int,
    scale_min: float = 0.0,
    scale_max: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, ImageFeatureTransform]:
    """Fit train-only k-dim PCA + [0, 1] min-max scaling and reshape to (n, n_frames, n_sites)."""
    k_int = int(k)
    frames_int = int(n_frames)
    sites_int = int(n_sites)
    if frames_int * sites_int != k_int:
        raise ValueError(
            f"n_frames ({frames_int}) * n_sites ({sites_int}) must equal k ({k_int})"
        )

    train_arr = np.asarray(train_features, dtype=np.float32)
    test_arr = np.asarray(test_features, dtype=np.float32)
    if train_arr.ndim > 2:
        train_arr = train_arr.reshape(train_arr.shape[0], -1)
    if test_arr.ndim > 2:
        test_arr = test_arr.reshape(test_arr.shape[0], -1)
    if train_arr.ndim != 2 or test_arr.ndim != 2:
        raise ValueError(
            f"Expected 2D feature arrays, got {train_arr.shape} and {test_arr.shape}"
        )
    if train_arr.shape[1] != test_arr.shape[1]:
        raise ValueError(
            f"Feature dim mismatch: train={train_arr.shape[1]} vs test={test_arr.shape[1]}"
        )
    max_dim = min(int(train_arr.shape[0]), int(train_arr.shape[1]))
    if k_int > max_dim:
        raise ValueError(
            f"Requested PCA width k={k_int} exceeds available dim {max_dim}"
        )

    transform = fit_image_transform(
        train_arr,
        pca_dim=k_int,
        scale_min=float(scale_min),
        scale_max=float(scale_max),
        seed=int(seed),
    )
    train_scaled = transform.transform(train_arr).reshape(
        train_arr.shape[0], frames_int, sites_int
    ).astype(np.float32)
    test_scaled = transform.transform(test_arr).reshape(
        test_arr.shape[0], frames_int, sites_int
    ).astype(np.float32)
    return train_scaled, test_scaled, transform


def build_finalist_pulses(
    encoder_name: str,
    train_raw: np.ndarray,
    test_raw: np.ndarray,
    *,
    k: int,
    config: dict[str, Any],
    pulse_mode: str,
    n_frames: int,
    n_sites: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build (train_pulses, test_pulses, meta) strictly fit on training photos."""
    k_int = int(k)
    if pulse_mode == "site_pulse_transform":
        if k_int != int(config["stimulus"]["n_frames"]) * int(config["stimulus"]["n_sites"]):
            raise ValueError(
                f"site_pulse_transform requires k={int(config['stimulus']['n_frames']) * int(config['stimulus']['n_sites'])}, got k={k_int}"
            )
        pulse_transform = fit_site_pulse_transform(train_raw, config)
        train_p = pulse_transform.transform(train_raw)
        test_p = pulse_transform.transform(test_raw)
        meta = {
            "encoder": encoder_name,
            "transform_kind": "site_pulse_transform",
            "k": k_int,
            "n_frames": int(pulse_transform.n_frames),
            "n_sites": int(pulse_transform.n_sites),
            "n_samples_fit": int(pulse_transform.n_samples_fit_),
            "fit_split": str(pulse_transform.fit_split_),
        }
        return train_p, test_p, meta

    if pulse_mode == "pca_minmax":
        train_p, test_p, transform = fit_pca_pulse_transform(
            train_raw,
            test_raw,
            k=k_int,
            n_frames=int(n_frames),
            n_sites=int(n_sites),
            scale_min=float(config["image_features"]["scale_min"]),
            scale_max=float(config["image_features"]["scale_max"]),
            seed=int(config["seed"]),
        )
        meta = {
            "encoder": encoder_name,
            "transform_kind": "pca_minmax",
            "k": k_int,
            "n_frames": int(n_frames),
            "n_sites": int(n_sites),
            "n_samples_fit": int(transform.n_samples_fit_),
            "fit_split": str(transform.fit_split_),
        }
        return train_p, test_p, meta

    raise ValueError(f"Unknown pulse_mode {pulse_mode!r} for encoder {encoder_name!r}")


def make_dish_config(
    base_config: dict[str, Any],
    *,
    wiring_seed: int,
    noise_seed: int,
    pulse_amplitude: float,
    recurrent: bool,
) -> dict[str, Any]:
    """Construct a Round 3a dish config matching Round 1's amplitude-mode protocol."""
    cfg = copy.deepcopy(base_config)
    cfg["seed"] = int(wiring_seed)
    cfg["noise_seed"] = int(noise_seed)
    cfg["dish"]["pulse_mode"] = "amplitude"
    cfg["dish"]["pulse_amplitude"] = float(pulse_amplitude)
    cfg["dish"]["stagger_steps"] = 0
    cfg["dish"]["max_rate_hz"] = 80
    cfg["dish"]["recurrent"] = bool(recurrent)
    cfg["dish"]["membrane_noise"] = True
    cfg["dish"]["membrane_noise_scale"] = 1.0
    cfg["dish"]["response_delay_steps"] = 0
    return cfg


def simulate_dish_binned(
    dish_cfg: dict[str, Any],
    pulses: np.ndarray,
    stim_pad_indices: Sequence[int],
    *,
    record_mode: str = "both",
    device: str = "auto",
) -> tuple[np.ndarray, float]:
    """Simulate spatiotemporal dish responses and return (float16 binned spikes, firing_rate)."""
    resolved = resolve_device(device)
    dish = build_network(dish_cfg)
    binned = dish.transform_spatiotemporal(
        pulses,
        batch_size=int(dish_cfg["dish"]["batch_size"]),
        stim_pad_indices=np.asarray(list(stim_pad_indices), dtype=np.int64),
        warmup_steps=int(dish_cfg["dish"]["warmup_steps"]),
        frame_steps=int(dish_cfg["dish"]["frame_steps"]),
        response_steps=int(dish_cfg["dish"]["response_steps"]),
        n_bins=int(dish_cfg["dish"]["n_bins"]),
        record_mode=str(record_mode),
        device=resolved,
    )
    firing_rate = float(binned.mean(dtype=np.float64))
    return binned.astype(np.float16), firing_rate


def calibrate_pulse_amplitude_val_only(
    base_config: dict[str, Any],
    val_pulses: np.ndarray,
    stim_pad_indices: Sequence[int],
    *,
    target_firing: float = DEFAULT_TARGET_FIRING,
    amplitude_grid: Sequence[float] = DEFAULT_AMP_GRID,
    wiring_seed: int = 0,
    noise_seed: int = 11,
    record_mode: str = "both",
    device: str = "auto",
) -> dict[str, Any]:
    """Calibrate pulse_amplitude on val_idx pulses only so firing rate stays near target_firing.

    Matches scripts/run_compress.py's TARGET_FIRING = 2.0 grid search protocol.
    Never touches test photos.
    """
    if len(amplitude_grid) == 0:
        raise ValueError("amplitude_grid must be non-empty")
    val_arr = np.asarray(val_pulses, dtype=np.float32)
    if val_arr.ndim != 3 or val_arr.shape[0] < 1:
        raise ValueError(f"Expected non-empty 3D val_pulses, got {val_arr.shape}")
    pads = [int(p) for p in stim_pad_indices]
    if len(pads) != int(val_arr.shape[2]):
        raise ValueError(
            f"stim_pad_indices length {len(pads)} != n_sites {val_arr.shape[2]}"
        )

    sweep: list[dict[str, float]] = []
    best_amp = float(amplitude_grid[0])
    best_fire = 0.0
    best_gap = float("inf")
    target_f = float(target_firing)

    for raw_amp in amplitude_grid:
        amp = float(raw_amp)
        cfg = make_dish_config(
            base_config,
            wiring_seed=wiring_seed,
            noise_seed=noise_seed,
            pulse_amplitude=amp,
            recurrent=True,
        )
        _, firing = simulate_dish_binned(
            cfg,
            val_arr,
            pads,
            record_mode=record_mode,
            device=device,
        )
        gap = abs(firing - target_f)
        sweep.append(
            {
                "pulse_amplitude": amp,
                "firing_rate": float(firing),
                "abs_gap": float(gap),
            }
        )
        print(
            f"  [k={int(val_arr.shape[1]) * int(val_arr.shape[2])} amp calib] "
            f"amp={amp:.1f} firing={firing:.4f} (target={target_f:.2f}, gap={gap:.4f})",
            flush=True,
        )
        if gap < best_gap - 1e-12 or (abs(gap - best_gap) <= 1e-12 and amp < best_amp):
            best_gap = gap
            best_amp = amp
            best_fire = firing

    return {
        "pulse_amplitude": float(best_amp),
        "tune_firing_rate": float(best_fire),
        "target_firing_rate": target_f,
        "abs_gap": float(best_gap),
        "n_val_samples": int(val_arr.shape[0]),
        "fit_split": "val_only",
        "wiring_seed": int(wiring_seed),
        "noise_seed": int(noise_seed),
        "stim_pad_indices": pads,
        "sweep": sweep,
    }


def apply_isotropic_pulse_noise(
    pulses: np.ndarray,
    unit_noise: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Add deterministic isotropic Gaussian noise scaled by sigma and clip to [0, 1]."""
    base = np.asarray(pulses, dtype=np.float32)
    z = np.asarray(unit_noise, dtype=np.float32)
    if base.shape != z.shape:
        raise ValueError(f"Pulse shape {base.shape} != noise shape {z.shape}")
    sigma_f = float(sigma)
    if sigma_f < 0.0:
        raise ValueError(f"sigma must be non-negative, got {sigma_f}")
    if sigma_f == 0.0:
        return np.clip(base, 0.0, 1.0).astype(np.float32)
    return np.clip(base + np.float32(sigma_f) * z, 0.0, 1.0).astype(np.float32)


def make_deterministic_matched_pulses(
    train_pulses: np.ndarray,
    test_pulses: np.ndarray | None,
    *,
    sigma: float,
    noise_seed: int,
    test_noise_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Deterministically apply calibrated sigma to train (and optional test) pulses."""
    train_seed = int(noise_seed)
    te_seed = int(test_noise_seed) if test_noise_seed is not None else train_seed + 1
    z_train = np.random.default_rng(train_seed).standard_normal(train_pulses.shape).astype(np.float32)
    matched_train = apply_isotropic_pulse_noise(train_pulses, z_train, sigma)
    matched_test: np.ndarray | None = None
    if test_pulses is not None:
        z_test = np.random.default_rng(te_seed).standard_normal(test_pulses.shape).astype(np.float32)
        matched_test = apply_isotropic_pulse_noise(test_pulses, z_test, sigma)
    return matched_train, matched_test


def pulse_rank_stats(pulses: np.ndarray) -> dict[str, Any]:
    """Compute matrix rank and participation-ratio effective rank of flattened pulses."""
    flat = np.asarray(pulses, dtype=np.float64).reshape(pulses.shape[0], -1)
    centered = flat - flat.mean(axis=0, keepdims=True)
    s = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    s2 = s * s
    denom = float(np.sum(s2 * s2))
    eff_rank = float((np.sum(s2) ** 2) / denom) if denom > 0.0 else 0.0
    return {
        "n_dims": int(flat.shape[1]),
        "matrix_rank": int(np.linalg.matrix_rank(centered)),
        "effective_rank": eff_rank,
        "max_singular_value": float(s[0]) if s.size else 0.0,
        "min_singular_value": float(s[-1]) if s.size else 0.0,
    }


def calibrate_matched_score_noise(
    source_train_pulses: np.ndarray,
    target_train_pulses: np.ndarray,
    sub01_train_window: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    alpha_grid: Sequence[float],
    *,
    default_alpha: float = 100.0,
    tolerance: float = 0.01,
    noise_seed: int = 2026,
    initial_sigma: float = 0.02,
    max_sigma: float = 8.0,
    max_bisect_steps: int = 14,
    device: str = "auto",
    source_test_pulses: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Calibrate isotropic Gaussian pulse noise sigma on fit_idx/val_idx only.

    Degrades source_train_pulses (keeping full width k=64, NO k=1 collapse) so its
    sub-01 validation no-dish EEG r matches target_train_pulses's sub-01 validation
    no-dish EEG r within <= tolerance. Never inspects test data.
    """
    fit_arr = np.asarray(fit_idx, dtype=np.int64)
    val_arr = np.asarray(val_idx, dtype=np.int64)
    alphas = [float(a) for a in alpha_grid]
    resolved = resolve_device(device)
    tol = float(tolerance)
    train_seed = int(noise_seed)
    test_seed = train_seed + 1

    fit_y = sub01_train_window[fit_arr]
    val_y = sub01_train_window[val_arr]

    target_flat = np.asarray(target_train_pulses, dtype=np.float32).reshape(
        len(target_train_pulses), -1
    )
    target_alpha, target_val_r = fast_choose_eeg_alpha_with_score(
        target_flat[fit_arr],
        target_flat[val_arr],
        fit_y,
        val_y,
        None,
        alphas,
        default_alpha=default_alpha,
        device=resolved,
    )

    source_arr = np.asarray(source_train_pulses, dtype=np.float32)
    z_train = np.random.default_rng(train_seed).standard_normal(source_arr.shape).astype(np.float32)
    z_fit = z_train[fit_arr]
    z_val = z_train[val_arr]
    src_fit = source_arr[fit_arr]
    src_val = source_arr[val_arr]

    trace: list[dict[str, float]] = []

    def _eval_sigma(sigma_val: float) -> tuple[float, float]:
        noisy_fit = apply_isotropic_pulse_noise(src_fit, z_fit, sigma_val).reshape(len(fit_arr), -1)
        noisy_val = apply_isotropic_pulse_noise(src_val, z_val, sigma_val).reshape(len(val_arr), -1)
        alpha_s, val_r_s = fast_choose_eeg_alpha_with_score(
            noisy_fit,
            noisy_val,
            fit_y,
            val_y,
            None,
            alphas,
            default_alpha=default_alpha,
            device=resolved,
        )
        trace.append(
            {
                "sigma": float(sigma_val),
                "val_eeg_r": float(val_r_s),
                "alpha": float(alpha_s),
                "abs_gap": float(abs(val_r_s - target_val_r)),
            }
        )
        return float(val_r_s), float(alpha_s)

    source_val_r, source_alpha = _eval_sigma(0.0)
    best_sigma = 0.0
    best_val_r = source_val_r
    best_alpha = source_alpha
    best_gap = abs(source_val_r - target_val_r)

    def _maybe_update(sigma_val: float, val_r_val: float, alpha_val: float) -> None:
        nonlocal best_sigma, best_val_r, best_alpha, best_gap
        gap = abs(val_r_val - target_val_r)
        if gap < best_gap - 1e-12:
            best_gap = gap
            best_sigma = float(sigma_val)
            best_val_r = float(val_r_val)
            best_alpha = float(alpha_val)

    if source_val_r > target_val_r:
        lo_sigma = 0.0
        lo_r = source_val_r
        hi_sigma = float(initial_sigma)
        hi_r, hi_alpha = _eval_sigma(hi_sigma)
        _maybe_update(hi_sigma, hi_r, hi_alpha)

        while hi_r > target_val_r and hi_sigma < float(max_sigma):
            lo_sigma = hi_sigma
            lo_r = hi_r
            hi_sigma = min(hi_sigma * 2.0, float(max_sigma))
            hi_r, hi_alpha = _eval_sigma(hi_sigma)
            _maybe_update(hi_sigma, hi_r, hi_alpha)

        stop_gap = min(tol * 0.2, 0.002)
        if lo_r >= target_val_r >= hi_r:
            for _ in range(int(max_bisect_steps)):
                if best_gap <= stop_gap:
                    break
                mid_sigma = 0.5 * (lo_sigma + hi_sigma)
                mid_r, mid_alpha = _eval_sigma(mid_sigma)
                _maybe_update(mid_sigma, mid_r, mid_alpha)
                if mid_r > target_val_r:
                    lo_sigma = mid_sigma
                else:
                    hi_sigma = mid_sigma

    matched_train, matched_test = make_deterministic_matched_pulses(
        source_arr,
        source_test_pulses,
        sigma=best_sigma,
        noise_seed=train_seed,
        test_noise_seed=test_seed,
    )
    rank_info = pulse_rank_stats(matched_train)
    calibration = {
        "sigma": float(best_sigma),
        "source_val_eeg_r": float(source_val_r),
        "source_val_alpha": float(source_alpha),
        "target_val_eeg_r": float(target_val_r),
        "target_val_alpha": float(target_alpha),
        "matched_val_eeg_r": float(best_val_r),
        "matched_val_alpha": float(best_alpha),
        "abs_gap": float(best_gap),
        "tolerance": tol,
        "within_tolerance": bool(best_gap <= tol + 1e-12),
        "noise_seed": train_seed,
        "test_noise_seed": test_seed,
        "fit_split": "train_val_only",
        "n_fit_samples": int(len(fit_arr)),
        "n_val_samples": int(len(val_arr)),
        "k": int(matched_train.shape[1] * matched_train.shape[2]),
        "rank_stats": rank_info,
        "search_trace": trace,
    }
    return matched_train, matched_test, calibration


def evaluate_sanity_check(
    sub01_rows: Sequence[dict[str, Any]],
    *,
    target_dish_r: float = DEFAULT_SANITY_TARGET,
    min_dish_r: float = DEFAULT_SANITY_MIN,
    max_dish_r: float = DEFAULT_SANITY_MAX,
    subject: str = "sub-01",
    condition_key: str = "dinov3_vits16_k64",
    recurrence_mode: str = "connections_on",
) -> dict[str, Any]:
    """Verify sub-01 dinov3_vits16 k=64 connections_on reproduces Round 1 [0.309355, 0.338311]."""
    vals = [float(row["eeg_r"]) for row in sub01_rows]
    if not vals:
        return {
            "passed": False,
            "subject": subject,
            "condition_key": condition_key,
            "recurrence_mode": recurrence_mode,
            "n_runs": 0,
            "mean_eeg_r": None,
            "min_run_eeg_r": None,
            "max_run_eeg_r": None,
            "std_eeg_r": None,
            "target_dish_r": float(target_dish_r),
            "expected_range": [float(min_dish_r), float(max_dish_r)],
            "reason": "No sub-01 connections_on runs were available for sanity check.",
        }

    mean_r = float(np.mean(vals))
    min_r = float(np.min(vals))
    max_r = float(np.max(vals))
    std_r = float(np.std(vals))
    lo = float(min_dish_r)
    hi = float(max_dish_r)
    passed = bool(np.isfinite(mean_r) and lo <= mean_r <= hi)
    reason = (
        f"{condition_key} {recurrence_mode} on {subject} reproduced mean EEG r = {mean_r:.6f} "
        f"(within Round 1 spread [{lo:.6f}, {hi:.6f}], target ~{float(target_dish_r):.3f})."
        if passed
        else (
            f"SANITY CHECK FAILED: {condition_key} {recurrence_mode} on {subject} gave "
            f"mean EEG r = {mean_r:.6f}, outside Round 1 spread [{lo:.6f}, {hi:.6f}] "
            f"(target ~{float(target_dish_r):.3f}). Stopping before other Gate 3a conditions."
        )
    )
    return {
        "passed": passed,
        "subject": subject,
        "condition_key": condition_key,
        "recurrence_mode": recurrence_mode,
        "n_runs": len(vals),
        "mean_eeg_r": mean_r,
        "min_run_eeg_r": min_r,
        "max_run_eeg_r": max_r,
        "std_eeg_r": std_r,
        "target_dish_r": float(target_dish_r),
        "expected_range": [lo, hi],
        "reason": reason,
    }


def resolve_spike_paths(
    condition_key: str,
    recurrence_mode: str,
    wiring_seed: int,
    noise_seed: int,
    *,
    spike_dir: Path,
    round1_spikes_dir: Path | None = None,
    reuse_round1_dino_k64: bool = True,
) -> tuple[Path, Path, str]:
    """Return (train_path, test_path, cache_source) for one dish run."""
    w = int(wiring_seed)
    n = int(noise_seed)
    if (
        condition_key == "dinov3_vits16_k64"
        and reuse_round1_dino_k64
        and round1_spikes_dir is not None
    ):
        r1_stem = f"full_{recurrence_mode}_dino_w{w}_n{n}"
        r1_train = round1_spikes_dir / f"{r1_stem}_train.npy"
        r1_test = round1_spikes_dir / f"{r1_stem}_test.npy"
        if r1_train.is_file() and r1_test.is_file():
            return r1_train, r1_test, "round1_cache"

    stem = f"{condition_key}_{recurrence_mode}_w{w}_n{n}"
    return (
        spike_dir / f"{stem}_train.npy",
        spike_dir / f"{stem}_test.npy",
        "round3a_cache",
    )


def _safe_ratio(num: float, denom: float | None) -> float | None:
    if denom is None or not np.isfinite(denom) or abs(float(denom)) <= 1e-12:
        return None
    return float(num) / float(denom)


def _build_eeg_targets(
    loaded_subjects: Sequence[str],
    train_windows: dict[str, np.ndarray],
    test_windows: dict[str, np.ndarray],
) -> list[EEGTargetSet]:
    targets = [
        EEGTargetSet(name=s, train_window=train_windows[s], test_window=test_windows[s])
        for s in loaded_subjects
    ]
    avg_target = EEGTargetSet(
        name="average",
        train_window=np.ascontiguousarray(
            np.mean([train_windows[s] for s in loaded_subjects], axis=0)
        ),
        test_window=np.ascontiguousarray(
            np.mean([test_windows[s] for s in loaded_subjects], axis=0)
        ),
    )
    targets.append(avg_target)
    return targets


def _summarize_target_entry(
    target_name: str,
    no_dish_scores: dict[str, dict[str, float]],
    on_run_records: Sequence[dict[str, Any]],
    off_run_records: Sequence[dict[str, Any]],
    ceiling: float | None,
) -> dict[str, Any]:
    nd = no_dish_scores[target_name]
    no_dish_r = float(nd["eeg_r"])
    no_dish_alpha = float(nd["alpha"])
    no_dish_val_r = float(nd["val_eeg_r"])

    on_rows = []
    for rec in on_run_records:
        t = rec["targets"][target_name]
        r_val = float(t["eeg_r"])
        on_rows.append(
            {
                "wiring_seed": int(rec["wiring_seed"]),
                "noise_seed": int(rec["noise_seed"]),
                "eeg_r": r_val,
                "alpha": float(t["alpha"]),
                "val_eeg_r": float(t["val_eeg_r"]),
                "kept_fraction": _safe_ratio(r_val, no_dish_r),
                "train_firing_rate": float(rec["train_firing_rate"]),
                "test_firing_rate": float(rec["test_firing_rate"]),
            }
        )

    off_rows = []
    for rec in off_run_records:
        t = rec["targets"][target_name]
        r_val = float(t["eeg_r"])
        off_rows.append(
            {
                "wiring_seed": int(rec["wiring_seed"]),
                "noise_seed": int(rec["noise_seed"]),
                "eeg_r": r_val,
                "alpha": float(t["alpha"]),
                "val_eeg_r": float(t["val_eeg_r"]),
                "kept_fraction": _safe_ratio(r_val, no_dish_r),
                "train_firing_rate": float(rec["train_firing_rate"]),
                "test_firing_rate": float(rec["test_firing_rate"]),
            }
        )

    on_mean = float(np.mean([r["eeg_r"] for r in on_rows])) if on_rows else None
    off_mean = float(np.mean([r["eeg_r"] for r in off_rows])) if off_rows else None
    delta_on_off = (
        float(on_mean - off_mean)
        if on_mean is not None and off_mean is not None
        else None
    )
    on_vs_off_paired = (
        paired_win_fraction(on_rows, off_rows, key="eeg_r")
        if on_rows and off_rows and len(on_rows) == len(off_rows)
        else None
    )

    return {
        "ceiling": ceiling,
        "no_dish_eeg_r": no_dish_r,
        "no_dish_alpha": no_dish_alpha,
        "no_dish_val_eeg_r": no_dish_val_r,
        "no_dish_over_ceiling": _safe_ratio(no_dish_r, ceiling),
        "connections_on_eeg_r": on_mean,
        "connections_on_over_ceiling": (
            None if on_mean is None else _safe_ratio(on_mean, ceiling)
        ),
        "kept_fraction_on": (
            None if on_mean is None else _safe_ratio(on_mean, no_dish_r)
        ),
        "connections_on_rows": on_rows,
        "connections_off_eeg_r": off_mean,
        "connections_off_over_ceiling": (
            None if off_mean is None else _safe_ratio(off_mean, ceiling)
        ),
        "kept_fraction_off": (
            None if off_mean is None else _safe_ratio(off_mean, no_dish_r)
        ),
        "connections_off_rows": off_rows,
        "delta_on_minus_off": delta_on_off,
        "on_vs_off_paired": on_vs_off_paired,
    }


def summarize_condition(
    condition_meta: dict[str, Any],
    no_dish_scores: dict[str, dict[str, float]],
    on_run_records: Sequence[dict[str, Any]],
    off_run_records: Sequence[dict[str, Any]],
    loaded_subjects: Sequence[str],
    ceilings: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build per-subject, subject-average, and 10-subject mean summary for one condition."""
    per_subject: dict[str, dict[str, Any]] = {}
    for subject in loaded_subjects:
        ceil_val = float(ceilings[subject]["ceiling"])
        per_subject[subject] = _summarize_target_entry(
            subject,
            no_dish_scores,
            on_run_records,
            off_run_records,
            ceiling=ceil_val,
        )

    subject_average = _summarize_target_entry(
        "average",
        no_dish_scores,
        on_run_records,
        off_run_records,
        ceiling=None,
    )

    def _mean_non_null(values: Sequence[float | None]) -> float | None:
        valid = [float(v) for v in values if v is not None]
        return float(np.mean(valid)) if valid else None

    def _firing_summary(records: Sequence[dict[str, Any]]) -> dict[str, float | int | None]:
        if not records:
            return {
                "n_runs": 0,
                "train_mean": None,
                "train_min": None,
                "train_max": None,
                "test_mean": None,
            }
        tr = [float(r["train_firing_rate"]) for r in records]
        te = [float(r["test_firing_rate"]) for r in records]
        return {
            "n_runs": len(records),
            "train_mean": float(np.mean(tr)),
            "train_min": float(np.min(tr)),
            "train_max": float(np.max(tr)),
            "test_mean": float(np.mean(te)),
        }

    on_beats_off_count = sum(
        1
        for s in loaded_subjects
        if per_subject[s]["delta_on_minus_off"] is not None
        and float(per_subject[s]["delta_on_minus_off"]) > 0.0
    )

    mean_across_subjects = {
        "n_subjects": len(loaded_subjects),
        "no_dish_eeg_r": _mean_non_null([per_subject[s]["no_dish_eeg_r"] for s in loaded_subjects]),
        "no_dish_over_ceiling": _mean_non_null(
            [per_subject[s]["no_dish_over_ceiling"] for s in loaded_subjects]
        ),
        "connections_on_eeg_r": _mean_non_null(
            [per_subject[s]["connections_on_eeg_r"] for s in loaded_subjects]
        ),
        "connections_on_over_ceiling": _mean_non_null(
            [per_subject[s]["connections_on_over_ceiling"] for s in loaded_subjects]
        ),
        "kept_fraction_on": _mean_non_null(
            [per_subject[s]["kept_fraction_on"] for s in loaded_subjects]
        ),
        "connections_off_eeg_r": _mean_non_null(
            [per_subject[s]["connections_off_eeg_r"] for s in loaded_subjects]
        ),
        "connections_off_over_ceiling": _mean_non_null(
            [per_subject[s]["connections_off_over_ceiling"] for s in loaded_subjects]
        ),
        "kept_fraction_off": _mean_non_null(
            [per_subject[s]["kept_fraction_off"] for s in loaded_subjects]
        ),
        "delta_on_minus_off": _mean_non_null(
            [per_subject[s]["delta_on_minus_off"] for s in loaded_subjects]
        ),
        "n_subjects_on_beats_off": int(on_beats_off_count),
    }

    return {
        "meta": condition_meta,
        "firing_rates": {
            "connections_on": _firing_summary(on_run_records),
            "connections_off": _firing_summary(off_run_records),
        },
        "per_subject": per_subject,
        "subject_average": subject_average,
        "mean_across_subjects": mean_across_subjects,
    }


def _paired_comparison_for_entry(
    entry_a: dict[str, Any],
    entry_b: dict[str, Any],
) -> dict[str, Any]:
    on_a = entry_a["connections_on_rows"]
    on_b = entry_b["connections_on_rows"]
    off_a = entry_a["connections_off_rows"]
    off_b = entry_b["connections_off_rows"]

    on_raw = paired_win_fraction(on_a, on_b, key="eeg_r")
    off_raw = paired_win_fraction(off_a, off_b, key="eeg_r")

    on_kept_valid = all(r["kept_fraction"] is not None for r in on_a) and all(
        r["kept_fraction"] is not None for r in on_b
    )
    off_kept_valid = all(r["kept_fraction"] is not None for r in off_a) and all(
        r["kept_fraction"] is not None for r in off_b
    )
    on_kept = (
        paired_win_fraction(on_a, on_b, key="kept_fraction")
        if on_kept_valid
        else None
    )
    off_kept = (
        paired_win_fraction(off_a, off_b, key="kept_fraction")
        if off_kept_valid
        else None
    )

    return {
        "a_no_dish_eeg_r": float(entry_a["no_dish_eeg_r"]),
        "b_no_dish_eeg_r": float(entry_b["no_dish_eeg_r"]),
        "no_dish_delta": float(entry_a["no_dish_eeg_r"] - entry_b["no_dish_eeg_r"]),
        "a_on_eeg_r": entry_a["connections_on_eeg_r"],
        "b_on_eeg_r": entry_b["connections_on_eeg_r"],
        "a_off_eeg_r": entry_a["connections_off_eeg_r"],
        "b_off_eeg_r": entry_b["connections_off_eeg_r"],
        "a_kept_on": entry_a["kept_fraction_on"],
        "b_kept_on": entry_b["kept_fraction_on"],
        "a_kept_off": entry_a["kept_fraction_off"],
        "b_kept_off": entry_b["kept_fraction_off"],
        "a_delta_on_minus_off": entry_a["delta_on_minus_off"],
        "b_delta_on_minus_off": entry_b["delta_on_minus_off"],
        "connections_on_raw": on_raw,
        "connections_on_kept": on_kept,
        "connections_off_raw": off_raw,
        "connections_off_kept": off_kept,
    }


def build_paired_comparison(
    *,
    name: str,
    label: str,
    condition_a: str,
    condition_b: str,
    conditions: dict[str, dict[str, Any]],
    loaded_subjects: Sequence[str],
) -> dict[str, Any]:
    """Compare condition_a vs condition_b across all subjects + subject average with paired-seed wins."""
    summary_a = conditions[condition_a]
    summary_b = conditions[condition_b]

    per_subject: dict[str, dict[str, Any]] = {}
    for subject in loaded_subjects:
        per_subject[subject] = _paired_comparison_for_entry(
            summary_a["per_subject"][subject],
            summary_b["per_subject"][subject],
        )

    subject_average = _paired_comparison_for_entry(
        summary_a["subject_average"],
        summary_b["subject_average"],
    )

    n_subjects = len(loaded_subjects)
    total_pairs = sum(int(per_subject[s]["connections_on_raw"]["pairs"]) for s in loaded_subjects)
    on_raw_wins_total = sum(int(per_subject[s]["connections_on_raw"]["wins"]) for s in loaded_subjects)
    off_raw_wins_total = sum(int(per_subject[s]["connections_off_raw"]["wins"]) for s in loaded_subjects)

    on_kept_entries = [per_subject[s]["connections_on_kept"] for s in loaded_subjects]
    off_kept_entries = [per_subject[s]["connections_off_kept"] for s in loaded_subjects]
    on_kept_wins_total = (
        sum(int(e["wins"]) for e in on_kept_entries) if all(e is not None for e in on_kept_entries) else None
    )
    off_kept_wins_total = (
        sum(int(e["wins"]) for e in off_kept_entries) if all(e is not None for e in off_kept_entries) else None
    )

    aggregate = {
        "n_subjects": n_subjects,
        "total_seed_pairs": total_pairs,
        "n_subjects_a_beats_b_no_dish": sum(
            1 for s in loaded_subjects if per_subject[s]["no_dish_delta"] > 0.0
        ),
        "n_subjects_a_beats_b_on_raw": sum(
            1 for s in loaded_subjects if per_subject[s]["connections_on_raw"]["majority"]
        ),
        "n_subjects_a_beats_b_on_kept": sum(
            1
            for s in loaded_subjects
            if per_subject[s]["connections_on_kept"] is not None
            and per_subject[s]["connections_on_kept"]["majority"]
        ),
        "n_subjects_a_beats_b_off_raw": sum(
            1 for s in loaded_subjects if per_subject[s]["connections_off_raw"]["majority"]
        ),
        "n_subjects_a_beats_b_off_kept": sum(
            1
            for s in loaded_subjects
            if per_subject[s]["connections_off_kept"] is not None
            and per_subject[s]["connections_off_kept"]["majority"]
        ),
        "total_seed_wins_on_raw": on_raw_wins_total,
        "total_seed_wins_on_kept": on_kept_wins_total,
        "total_seed_wins_off_raw": off_raw_wins_total,
        "total_seed_wins_off_kept": off_kept_wins_total,
        "mean_delta_no_dish": float(
            np.mean([per_subject[s]["no_dish_delta"] for s in loaded_subjects])
        ),
        "mean_delta_on_raw": float(
            np.mean([per_subject[s]["connections_on_raw"]["delta_mean"] for s in loaded_subjects])
        ),
        "mean_delta_on_kept": (
            float(np.mean([e["delta_mean"] for e in on_kept_entries]))
            if all(e is not None for e in on_kept_entries)
            else None
        ),
        "mean_delta_off_raw": float(
            np.mean([per_subject[s]["connections_off_raw"]["delta_mean"] for s in loaded_subjects])
        ),
        "mean_delta_off_kept": (
            float(np.mean([e["delta_mean"] for e in off_kept_entries]))
            if all(e is not None for e in off_kept_entries)
            else None
        ),
    }

    return {
        "name": name,
        "label": label,
        "condition_a": condition_a,
        "condition_b": condition_b,
        "per_subject": per_subject,
        "subject_average": subject_average,
        "aggregate": aggregate,
    }


def _fmt(val: float | None, digits: int = 4) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"{float(val):.{digits}f}"


def _fmt_pct(val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"{100.0 * float(val):.1f}%"


def _fmt_signed(val: float | None, digits: int = 4) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"{float(val):+.{digits}f}"


def _fmt_wins(paired: dict[str, Any] | None) -> str:
    if paired is None:
        return "—"
    return f"{int(paired['wins'])}/{int(paired['pairs'])}"


def render_gate3a_markdown(summary: dict[str, Any]) -> str:
    """Render results/round3/GATE3A.md with sanity check, calibrations, and all 3 comparison tables."""
    sanity = summary["sanity_check"]
    loaded_subjects = list(summary.get("loaded_subjects", []))
    conditions = summary.get("conditions", {})
    comparisons = summary.get("comparisons", {})

    lines = [
        "# Round 3a / Gate 3a: Matched-Width Dish Carry-Through (`k in [64, 128]`)",
        "",
        f"- Status: **{summary.get('status', 'unknown')}**",
        f"- Loaded subjects ({len(loaded_subjects)}): {', '.join(loaded_subjects)}",
        f"- Seed grid: `{len(summary.get('wiring_seeds', []))}` wirings × `{len(summary.get('noise_seeds', []))}` noise seeds = `{len(summary.get('wiring_seeds', [])) * len(summary.get('noise_seeds', []))}` paired runs per recurrence mode",
        f"- EEG scoring window: `{summary.get('window_ms', [70, 200])[0]:.0f}–{summary.get('window_ms', [70, 200])[1]:.0f} ms` (window-only `PrecomputedRidge`)",
        "",
        "## 1. Mandatory `sub-01` `k = 64` Sanity Check",
        "",
        f"- Verdict: **{'PASS' if sanity['passed'] else 'FAIL'}**",
        f"- Condition: `{sanity['condition_key']}` (`{sanity['recurrence_mode']}`) on `{sanity['subject']}`",
        f"- Mean EEG `r` across `{sanity['n_runs']}` runs: `{_fmt(sanity['mean_eeg_r'], 6)}` "
        f"(run range `[{_fmt(sanity['min_run_eeg_r'], 6)}, {_fmt(sanity['max_run_eeg_r'], 6)}]`, "
        f"std `{_fmt(sanity['std_eeg_r'], 6)}`)",
        f"- Expected Round 1 spread: `[{sanity['expected_range'][0]:.6f}, {sanity['expected_range'][1]:.6f}]` "
        f"(target `~{sanity['target_dish_r']:.3f}`)",
        f"- Detail: {sanity['reason']}",
        "",
    ]

    if not sanity["passed"] or not conditions:
        return "\n".join(lines) + "\n"

    # Executive Summary Table
    lines.extend(
        [
            "## 2. Condition Overview (10-Subject Mean & Subject Average)",
            "",
            "| condition | encoder | k | pads | amp | fire (on / off) | no-dish r (r/ceil) | on r (r/ceil) | kept on | off r (r/ceil) | kept off | Δ(on−off) | avg on r (kept) |",
            "| --- | --- | ---: | ---: | ---: | --- | --- | --- | ---: | --- | ---: | ---: | --- |",
        ]
    )
    for cond_key, cond in conditions.items():
        meta = cond["meta"]
        m = cond["mean_across_subjects"]
        avg = cond["subject_average"]
        fr_on = cond["firing_rates"]["connections_on"]["train_mean"]
        fr_off = cond["firing_rates"]["connections_off"]["train_mean"]
        lines.append(
            f"| `{cond_key}` | `{meta['encoder']}` | {int(meta['k'])} | {int(meta['n_sites'])} | "
            f"{float(meta['pulse_amplitude']):.1f} | {_fmt(fr_on, 3)} / {_fmt(fr_off, 3)} | "
            f"{_fmt(m['no_dish_eeg_r'])} ({_fmt(m['no_dish_over_ceiling'])}) | "
            f"{_fmt(m['connections_on_eeg_r'])} ({_fmt(m['connections_on_over_ceiling'])}) | "
            f"{_fmt_pct(m['kept_fraction_on'])} | "
            f"{_fmt(m['connections_off_eeg_r'])} ({_fmt(m['connections_off_over_ceiling'])}) | "
            f"{_fmt_pct(m['kept_fraction_off'])} | "
            f"{_fmt_signed(m['delta_on_minus_off'])} | "
            f"{_fmt(avg['connections_on_eeg_r'])} ({_fmt_pct(avg['kept_fraction_on'])}) |"
        )

    # Calibration & Firing Rate Details
    lines.extend(["", "## 3. Firing Rates & Val-Only Calibrations", ""])
    amp_cals = summary.get("amplitude_calibrations", {})
    if amp_cals:
        lines.extend(
            [
                "### `k = 128` Val-Only Amplitude Calibration (16 Pads × 8 Frames, Target Firing = 2.0 spikes/bin)",
                "",
                "| condition | calibrated amp | val firing | target | abs gap | n_val | pad grid |",
                "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for cond_key, cal in amp_cals.items():
            pads_str = ",".join(str(p) for p in cal["stim_pad_indices"])
            lines.append(
                f"| `{cond_key}` | {float(cal['pulse_amplitude']):.1f} | "
                f"{float(cal['tune_firing_rate']):.4f} | {float(cal['target_firing_rate']):.2f} | "
                f"{float(cal['abs_gap']):.4f} | {int(cal['n_val_samples'])} | `[{pads_str}]` |"
            )
        lines.append("")

    noise_cal = summary.get("matched_score_calibration")
    if noise_cal is not None:
        rk = noise_cal.get("rank_stats", {})
        lines.extend(
            [
                "### Equal-`k = 64` Matched-Score Pulse-Noise Control (`dinov3_vits16_matched_k64`, Train/Val Only)",
                "",
                f"- Calibrated isotropic Gaussian noise `sigma`: `{float(noise_cal['sigma']):.6f}` "
                f"(train seed `{noise_cal['noise_seed']}`, test seed `{noise_cal['test_noise_seed']}`, clipped to `[0, 1]`)",
                f"- `sub-01` validation no-dish EEG `r`: source (`dinov3_vits16_k64`) = `{float(noise_cal['source_val_eeg_r']):.4f}`, "
                f"target (`dinov3_convnext_tiny_k64`) = `{float(noise_cal['target_val_eeg_r']):.4f}`, "
                f"matched (`dinov3_vits16_matched_k64`) = `{float(noise_cal['matched_val_eeg_r']):.4f}` "
                f"(gap `{float(noise_cal['abs_gap']):.4f}`, within `<= {float(noise_cal['tolerance']):.2f}`: `{noise_cal['within_tolerance']}`)",
                f"- Dimensionality check (no `k = 1` collapse): `k = {int(noise_cal['k'])}`, "
                f"matrix rank = `{rk.get('matrix_rank', 'n/a')}`, "
                f"effective rank (participation ratio) = `{_fmt(rk.get('effective_rank'), 2)}`",
                "",
            ]
        )

    lines.extend(
        [
            "### Observed Firing Rates Across All Runs (Mean Spikes / Bin / Neuron)",
            "",
            "| condition | amp | on train mean [min, max] | on test mean | off train mean [min, max] | off test mean |",
            "| --- | ---: | --- | ---: | --- | ---: |",
        ]
    )
    for cond_key, cond in conditions.items():
        fr_on = cond["firing_rates"]["connections_on"]
        fr_off = cond["firing_rates"]["connections_off"]
        lines.append(
            f"| `{cond_key}` | {float(cond['meta']['pulse_amplitude']):.1f} | "
            f"{_fmt(fr_on['train_mean'], 4)} [{_fmt(fr_on['train_min'], 4)}, {_fmt(fr_on['train_max'], 4)}] | "
            f"{_fmt(fr_on['test_mean'], 4)} | "
            f"{_fmt(fr_off['train_mean'], 4)} [{_fmt(fr_off['train_min'], 4)}, {_fmt(fr_off['train_max'], 4)}] | "
            f"{_fmt(fr_off['test_mean'], 4)} |"
        )

    # Three Core Comparisons
    section_num = 4
    for comp_key in ("matched_width_k64", "matched_width_k128", "matched_score_equal_k64"):
        comp = comparisons.get(comp_key)
        if comp is None:
            continue
        cond_a = comp["condition_a"]
        cond_b = comp["condition_b"]
        sa = conditions[cond_a]
        sb = conditions[cond_b]
        agg = comp["aggregate"]
        lines.extend(
            [
                "",
                f"## {section_num}. {comp['label']} (`{cond_a}` vs `{cond_b}`)",
                "",
                f"- Subjects where `{cond_a}` > `{cond_b}` (no-dish raw `r`): "
                f"`{agg['n_subjects_a_beats_b_no_dish']}/{agg['n_subjects']}` (mean Δ `{_fmt_signed(agg['mean_delta_no_dish'])}`)",
                f"- Subjects where `{cond_a}` beats `{cond_b}` on `connections_on` raw `r` (>50% of 15 seeds): "
                f"`{agg['n_subjects_a_beats_b_on_raw']}/{agg['n_subjects']}` "
                f"(paired seed wins `{agg['total_seed_wins_on_raw']}/{agg['total_seed_pairs']}`, mean Δ `{_fmt_signed(agg['mean_delta_on_raw'])}`)",
                f"- Subjects where `{cond_a}` beats `{cond_b}` on `connections_on` kept fraction (>50% of 15 seeds): "
                f"`{agg['n_subjects_a_beats_b_on_kept']}/{agg['n_subjects']}` "
                f"(paired seed wins `{agg['total_seed_wins_on_kept']}/{agg['total_seed_pairs']}`, mean Δ `{_fmt_signed(agg['mean_delta_on_kept'])}`)",
                f"- Subjects where `{cond_a}` beats `{cond_b}` on `connections_off` raw `r` (>50% of 15 seeds): "
                f"`{agg['n_subjects_a_beats_b_off_raw']}/{agg['n_subjects']}` "
                f"(paired seed wins `{agg['total_seed_wins_off_raw']}/{agg['total_seed_pairs']}`, mean Δ `{_fmt_signed(agg['mean_delta_off_raw'])}`)",
                f"- Subjects where `{cond_a}` beats `{cond_b}` on `connections_off` kept fraction (>50% of 15 seeds): "
                f"`{agg['n_subjects_a_beats_b_off_kept']}/{agg['n_subjects']}` "
                f"(paired seed wins `{agg['total_seed_wins_off_kept']}/{agg['total_seed_pairs']}`, mean Δ `{_fmt_signed(agg['mean_delta_off_kept'])}`)",
                "",
                "| subject | A no-dish (r/ceil) | B no-dish (r/ceil) | A on (r/ceil, kept) | B on (r/ceil, kept) | A off (r/ceil, kept) | B off (r/ceil, kept) | A Δ(on−off) | B Δ(on−off) | on raw wins | on kept wins | off raw wins | off kept wins |",
                "| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )

        for subj in loaded_subjects:
            ea = sa["per_subject"][subj]
            eb = sb["per_subject"][subj]
            pc = comp["per_subject"][subj]
            lines.append(
                f"| {subj} | "
                f"{_fmt(ea['no_dish_eeg_r'])} ({_fmt(ea['no_dish_over_ceiling'])}) | "
                f"{_fmt(eb['no_dish_eeg_r'])} ({_fmt(eb['no_dish_over_ceiling'])}) | "
                f"{_fmt(ea['connections_on_eeg_r'])} ({_fmt(ea['connections_on_over_ceiling'])}, {_fmt_pct(ea['kept_fraction_on'])}) | "
                f"{_fmt(eb['connections_on_eeg_r'])} ({_fmt(eb['connections_on_over_ceiling'])}, {_fmt_pct(eb['kept_fraction_on'])}) | "
                f"{_fmt(ea['connections_off_eeg_r'])} ({_fmt(ea['connections_off_over_ceiling'])}, {_fmt_pct(ea['kept_fraction_off'])}) | "
                f"{_fmt(eb['connections_off_eeg_r'])} ({_fmt(eb['connections_off_over_ceiling'])}, {_fmt_pct(eb['kept_fraction_off'])}) | "
                f"{_fmt_signed(ea['delta_on_minus_off'])} | "
                f"{_fmt_signed(eb['delta_on_minus_off'])} | "
                f"{_fmt_wins(pc['connections_on_raw'])} | "
                f"{_fmt_wins(pc['connections_on_kept'])} | "
                f"{_fmt_wins(pc['connections_off_raw'])} | "
                f"{_fmt_wins(pc['connections_off_kept'])} |"
            )

        # Subject-mean row
        ma = sa["mean_across_subjects"]
        mb = sb["mean_across_subjects"]
        lines.append(
            f"| **10-subj mean** | "
            f"{_fmt(ma['no_dish_eeg_r'])} ({_fmt(ma['no_dish_over_ceiling'])}) | "
            f"{_fmt(mb['no_dish_eeg_r'])} ({_fmt(mb['no_dish_over_ceiling'])}) | "
            f"{_fmt(ma['connections_on_eeg_r'])} ({_fmt(ma['connections_on_over_ceiling'])}, {_fmt_pct(ma['kept_fraction_on'])}) | "
            f"{_fmt(mb['connections_on_eeg_r'])} ({_fmt(mb['connections_on_over_ceiling'])}, {_fmt_pct(mb['kept_fraction_on'])}) | "
            f"{_fmt(ma['connections_off_eeg_r'])} ({_fmt(ma['connections_off_over_ceiling'])}, {_fmt_pct(ma['kept_fraction_off'])}) | "
            f"{_fmt(mb['connections_off_eeg_r'])} ({_fmt(mb['connections_off_over_ceiling'])}, {_fmt_pct(mb['kept_fraction_off'])}) | "
            f"{_fmt_signed(ma['delta_on_minus_off'])} | "
            f"{_fmt_signed(mb['delta_on_minus_off'])} | "
            f"{agg['total_seed_wins_on_raw']}/{agg['total_seed_pairs']} | "
            f"{agg['total_seed_wins_on_kept']}/{agg['total_seed_pairs']} | "
            f"{agg['total_seed_wins_off_raw']}/{agg['total_seed_pairs']} | "
            f"{agg['total_seed_wins_off_kept']}/{agg['total_seed_pairs']} |"
        )

        # Subject-average EEG row
        aa = sa["subject_average"]
        ab = sb["subject_average"]
        pa = comp["subject_average"]
        lines.append(
            f"| **subject_average** | "
            f"{_fmt(aa['no_dish_eeg_r'])} (—) | "
            f"{_fmt(ab['no_dish_eeg_r'])} (—) | "
            f"{_fmt(aa['connections_on_eeg_r'])} (—, {_fmt_pct(aa['kept_fraction_on'])}) | "
            f"{_fmt(ab['connections_on_eeg_r'])} (—, {_fmt_pct(ab['kept_fraction_on'])}) | "
            f"{_fmt(aa['connections_off_eeg_r'])} (—, {_fmt_pct(aa['kept_fraction_off'])}) | "
            f"{_fmt(ab['connections_off_eeg_r'])} (—, {_fmt_pct(ab['kept_fraction_off'])}) | "
            f"{_fmt_signed(aa['delta_on_minus_off'])} | "
            f"{_fmt_signed(ab['delta_on_minus_off'])} | "
            f"{_fmt_wins(pa['connections_on_raw'])} | "
            f"{_fmt_wins(pa['connections_on_kept'])} | "
            f"{_fmt_wins(pa['connections_off_raw'])} | "
            f"{_fmt_wins(pa['connections_off_kept'])} |"
        )
        section_num += 1

    # Per-subject noise ceilings
    lines.extend(["", f"## {section_num}. Per-Subject Noise Ceilings", ""])
    lines.append("| subject | ceiling | source |")
    lines.append("| --- | ---: | --- |")
    for subj in loaded_subjects:
        cinfo = summary.get("ceilings", {}).get(subj, {})
        lines.append(
            f"| {subj} | {_fmt(cinfo.get('ceiling'))} | {cinfo.get('source', '')} |"
        )

    return "\n".join(lines) + "\n"


def run_round3a_experiment(
    *,
    config: dict[str, Any],
    feature_loader: Callable[[str], tuple[np.ndarray, np.ndarray]],
    loaded_subjects: list[str],
    excluded_subjects: list[str],
    train_windows: dict[str, np.ndarray],
    test_windows: dict[str, np.ndarray],
    ceilings_resolved: dict[str, dict[str, Any]],
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    results_dir: Path,
    round1_spikes_dir: Path | None = None,
    device: str = "auto",
    on_checkpoint: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Execute checkpointed Gate 3a / Round 3a carry-through experiment."""
    started = time.time()
    resolved_device = resolve_device(device)
    r3a_cfg = config["round3a"]

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    spike_dir = results_dir / "round3a_spikes"
    spike_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = results_dir / "round3a_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    progress_path = results_dir / "round3a_progress.md"
    summary_path = results_dir / "round3a_carry.json"
    gate3a_path = results_dir / "GATE3A.md"

    alpha_grid = [float(a) for a in config["ridge"]["alpha_grid"]]
    default_alpha = float(config["ridge"]["alpha"])
    wiring_seeds = [int(v) for v in r3a_cfg.get("wiring_seeds", config["noise_wiring"]["seeds"])]
    noise_seeds = [int(v) for v in r3a_cfg.get("noise_seeds", config["adapter"]["audit_noise_seeds"])]
    widths = [int(w) for w in r3a_cfg.get("widths", [64, 128])]
    record_mode = str(r3a_cfg.get("record_mode", "both"))
    reuse_r1 = bool(r3a_cfg.get("reuse_round1_dino_k64_spikes", True))
    matched_cfg = dict(r3a_cfg.get("matched_score_control", {}))
    matched_enabled = bool(matched_cfg.get("enabled", True)) and 64 in widths
    sanity_cfg = dict(r3a_cfg.get("sanity_check", {}))
    finalists_cfg = dict(r3a_cfg["finalists"])
    a10_usd_per_sec = float(config.get("adapter", {}).get("a10_usd_per_sec", 0.000275))

    fit_idx_arr = np.asarray(fit_idx, dtype=np.int64)
    val_idx_arr = np.asarray(val_idx, dtype=np.int64)
    all_targets = _build_eeg_targets(loaded_subjects, train_windows, test_windows)

    # Plan ordered condition list (sanity-check condition FIRST).
    planned_keys: list[str] = []
    if 64 in widths:
        for enc_name in finalists_cfg:
            planned_keys.append(f"{enc_name}_k64")
        if matched_enabled:
            planned_keys.append(str(matched_cfg.get("condition_key", "dinov3_vits16_matched_k64")))
    for k in widths:
        if k == 64:
            continue
        for enc_name in finalists_cfg:
            planned_keys.append(f"{enc_name}_k{k}")

    n_seed_pairs = len(wiring_seeds) * len(noise_seeds)
    total_units = len(planned_keys) * (1 + 2 * n_seed_pairs)
    adapted_cb = _wrap_on_checkpoint(on_checkpoint)

    checkpoint_store = CheckpointStore(
        ckpt_dir,
        progress_path=progress_path,
        title="Round 3a / Gate 3a Carry-Through Progress",
        total_units=total_units,
        on_checkpoint=adapted_cb,
        metadata={
            "device": resolved_device,
            "widths": widths,
            "n_subjects": len(loaded_subjects),
            "n_seed_pairs": n_seed_pairs,
            "reuse_round1_dino_k64_spikes": reuse_r1,
        },
    )

    raw_feature_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _get_raw_features(enc_name: str) -> tuple[np.ndarray, np.ndarray]:
        if enc_name not in raw_feature_cache:
            raw_feature_cache[enc_name] = feature_loader(enc_name)
        return raw_feature_cache[enc_name]

    condition_metas: dict[str, dict[str, Any]] = {}
    condition_pulses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    no_dish_store: dict[str, dict[str, dict[str, float]]] = {}
    dish_store: dict[tuple[str, str], list[dict[str, Any]]] = {}
    amplitude_calibrations: dict[str, dict[str, Any]] = {}
    matched_score_calibration: dict[str, Any] | None = None

    def _ensure_condition_pulses(
        condition_key: str,
        enc_name: str,
        k: int,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        if condition_key in condition_pulses:
            tr_p, te_p = condition_pulses[condition_key]
            return tr_p, te_p, condition_metas[condition_key]
        spec = finalists_cfg[enc_name]
        wcfg = _width_config(r3a_cfg, k)
        n_frames = int(wcfg.get("n_frames", r3a_cfg.get("n_frames", 8)))
        n_sites = int(wcfg["n_sites"])
        pads = [int(p) for p in wcfg["stim_pad_indices"]]
        pulse_mode = (
            str(spec.get("k64_pulse_mode", "pca_minmax"))
            if int(k) == 64
            else "pca_minmax"
        )
        tr_raw, te_raw = _get_raw_features(enc_name)
        tr_p, te_p, pmeta = build_finalist_pulses(
            enc_name,
            tr_raw,
            te_raw,
            k=int(k),
            config=config,
            pulse_mode=pulse_mode,
            n_frames=n_frames,
            n_sites=n_sites,
        )
        amp_val = wcfg.get("pulse_amplitude")
        meta = {
            "condition_key": condition_key,
            "encoder": enc_name,
            "family": str(spec["family"]),
            "role": str(spec.get("role", "")),
            "control": False,
            "k": int(k),
            "n_frames": n_frames,
            "n_sites": n_sites,
            "stim_pad_indices": pads,
            "pulse_amplitude": None if amp_val is None else float(amp_val),
            "calibrate_amplitude": bool(wcfg.get("calibrate_amplitude", False)),
            "pulse_transform": pmeta,
        }
        condition_pulses[condition_key] = (tr_p, te_p)
        condition_metas[condition_key] = meta
        return tr_p, te_p, meta

    def _run_no_dish(condition_key: str, train_p: np.ndarray, test_p: np.ndarray) -> dict[str, dict[str, float]]:
        ckpt_key = f"no_dish_{condition_key}"
        cached = checkpoint_store.load(ckpt_key)
        if cached is not None:
            no_dish_store[condition_key] = cached
            if not checkpoint_store.is_recorded(ckpt_key):
                mean_r = float(np.mean([cached[s]["eeg_r"] for s in loaded_subjects]))
                summary_str = f"no_dish mean_r={mean_r:.4f} avg_r={cached['average']['eeg_r']:.4f}"
                checkpoint_store.update_running_score(ckpt_key, summary_str)
                checkpoint_store.mark_resumed(ckpt_key, progress_summary=summary_str)
            return cached

        train_x = train_p.reshape(len(train_p), -1).astype(np.float32)
        test_x = test_p.reshape(len(test_p), -1).astype(np.float32)
        scored = score_feature_matrix_targets(
            train_x,
            test_x,
            all_targets,
            fit_idx_arr,
            val_idx_arr,
            alpha_grid,
            default_alpha=default_alpha,
            device=resolved_device,
        )
        mean_r = float(np.mean([scored[s]["eeg_r"] for s in loaded_subjects]))
        summary_str = f"no_dish mean_r={mean_r:.4f} avg_r={scored['average']['eeg_r']:.4f}"
        checkpoint_store.update_running_score(ckpt_key, summary_str)
        checkpoint_store.save(ckpt_key, scored, progress_summary=summary_str)
        no_dish_store[condition_key] = scored
        return scored

    def _run_dish_mode(
        condition_key: str,
        recurrence_mode: str,
        recurrent: bool,
        train_p: np.ndarray,
        test_p: np.ndarray,
        *,
        stim_pad_indices: Sequence[int],
        pulse_amplitude: float,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for wiring in wiring_seeds:
            for noise_seed in noise_seeds:
                ckpt_key = f"dish_{condition_key}_{recurrence_mode}_w{wiring}_n{noise_seed}"
                cached = checkpoint_store.load(ckpt_key)
                if cached is not None:
                    rows.append(cached)
                    if not checkpoint_store.is_recorded(ckpt_key):
                        mean_r = float(
                            np.mean([cached["targets"][s]["eeg_r"] for s in loaded_subjects])
                        )
                        summary_str = (
                            f"fire={float(cached['train_firing_rate']):.3f} "
                            f"mean_r={mean_r:.4f} avg_r={float(cached['targets']['average']['eeg_r']):.4f}"
                        )
                        checkpoint_store.update_running_score(
                            f"{condition_key}_{recurrence_mode}", summary_str
                        )
                        checkpoint_store.mark_resumed(ckpt_key, progress_summary=summary_str)
                    continue

                train_path, test_path, cache_source = resolve_spike_paths(
                    condition_key,
                    recurrence_mode,
                    wiring,
                    noise_seed,
                    spike_dir=spike_dir,
                    round1_spikes_dir=round1_spikes_dir,
                    reuse_round1_dino_k64=reuse_r1,
                )
                if train_path.is_file() and test_path.is_file():
                    train_binned = np.load(train_path)
                    test_binned = np.load(test_path)
                    train_fire = float(train_binned.mean(dtype=np.float64))
                    test_fire = float(test_binned.mean(dtype=np.float64))
                    reused_spikes = True
                else:
                    dcfg = make_dish_config(
                        config,
                        wiring_seed=wiring,
                        noise_seed=noise_seed,
                        pulse_amplitude=pulse_amplitude,
                        recurrent=recurrent,
                    )
                    train_binned, train_fire = simulate_dish_binned(
                        dcfg,
                        train_p,
                        stim_pad_indices,
                        record_mode=record_mode,
                        device=resolved_device,
                    )
                    test_binned, test_fire = simulate_dish_binned(
                        dcfg,
                        test_p,
                        stim_pad_indices,
                        record_mode=record_mode,
                        device=resolved_device,
                    )
                    _atomic_save_npy(train_path, train_binned)
                    _atomic_save_npy(test_path, test_binned)
                    reused_spikes = False

                train_x = train_binned.reshape(train_binned.shape[0], -1).astype(np.float32)
                test_x = test_binned.reshape(test_binned.shape[0], -1).astype(np.float32)
                del train_binned, test_binned

                scored = score_feature_matrix_targets(
                    train_x,
                    test_x,
                    all_targets,
                    fit_idx_arr,
                    val_idx_arr,
                    alpha_grid,
                    default_alpha=default_alpha,
                    device=resolved_device,
                )
                del train_x, test_x

                record = {
                    "condition_key": condition_key,
                    "recurrence_mode": recurrence_mode,
                    "wiring_seed": int(wiring),
                    "noise_seed": int(noise_seed),
                    "pulse_amplitude": float(pulse_amplitude),
                    "train_firing_rate": float(train_fire),
                    "test_firing_rate": float(test_fire),
                    "reused_spikes": bool(reused_spikes),
                    "cache_source": cache_source,
                    "train_spike_path": str(train_path),
                    "test_spike_path": str(test_path),
                    "targets": scored,
                }
                mean_r = float(np.mean([scored[s]["eeg_r"] for s in loaded_subjects]))
                sub01_part = (
                    f" sub01_r={float(scored['sub-01']['eeg_r']):.4f}"
                    if "sub-01" in scored
                    else ""
                )
                summary_str = (
                    f"fire={train_fire:.3f} mean_r={mean_r:.4f}"
                    f"{sub01_part} avg_r={float(scored['average']['eeg_r']):.4f}"
                )
                checkpoint_store.update_running_score(
                    f"{condition_key}_{recurrence_mode}", summary_str
                )
                checkpoint_store.save(ckpt_key, record, progress_summary=summary_str)
                rows.append(record)

        dish_store[(condition_key, recurrence_mode)] = rows
        return rows

    def _resolve_amplitude(
        condition_key: str,
        meta: dict[str, Any],
        train_p: np.ndarray,
        wcfg: dict[str, Any],
    ) -> float:
        if not meta["calibrate_amplitude"]:
            amp = float(meta["pulse_amplitude"])
            return amp
        calib_key = f"calib_amp_{condition_key}"
        cached_cal = checkpoint_store.load(calib_key)
        if cached_cal is not None:
            amplitude_calibrations[condition_key] = cached_cal
            meta["pulse_amplitude"] = float(cached_cal["pulse_amplitude"])
            meta["amplitude_calibration"] = cached_cal
            if not checkpoint_store.is_recorded(calib_key):
                checkpoint_store.mark_resumed(
                    calib_key,
                    progress_summary=(
                        f"amp={float(cached_cal['pulse_amplitude']):.1f} "
                        f"val_fire={float(cached_cal['tune_firing_rate']):.3f}"
                    ),
                    advance=False,
                )
            return float(cached_cal["pulse_amplitude"])

        print(f"calibrating pulse_amplitude on val_idx only for {condition_key}", flush=True)
        cal = calibrate_pulse_amplitude_val_only(
            config,
            train_p[val_idx_arr],
            meta["stim_pad_indices"],
            target_firing=float(wcfg.get("target_firing_rate", DEFAULT_TARGET_FIRING)),
            amplitude_grid=[float(a) for a in wcfg.get("amplitude_grid", DEFAULT_AMP_GRID)],
            wiring_seed=int(wcfg.get("calibration_wiring_seed", 0)),
            noise_seed=int(wcfg.get("calibration_noise_seed", 11)),
            record_mode=record_mode,
            device=resolved_device,
        )
        amplitude_calibrations[condition_key] = cal
        meta["pulse_amplitude"] = float(cal["pulse_amplitude"])
        meta["amplitude_calibration"] = cal
        checkpoint_store.save(
            calib_key,
            cal,
            progress_summary=(
                f"amp={float(cal['pulse_amplitude']):.1f} "
                f"val_fire={float(cal['tune_firing_rate']):.3f}"
            ),
            advance=False,
        )
        return float(cal["pulse_amplitude"])

    def _build_payload(
        status: str,
        sanity_result: dict[str, Any],
        condition_summaries: dict[str, dict[str, Any]],
        comparisons: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        elapsed = time.time() - started
        return {
            "experiment": "round3a_carry",
            "status": status,
            "device": resolved_device,
            "window_ms": [
                float(config["eeg"]["window_start_ms"]),
                float(config["eeg"]["window_end_ms"]),
            ],
            "widths": widths,
            "wiring_seeds": wiring_seeds,
            "noise_seeds": noise_seeds,
            "record_mode": record_mode,
            "alpha_grid": alpha_grid,
            "loaded_subjects": list(loaded_subjects),
            "excluded_subjects": list(excluded_subjects),
            "ceilings": ceilings_resolved,
            "sanity_check": sanity_result,
            "amplitude_calibrations": amplitude_calibrations,
            "matched_score_calibration": matched_score_calibration,
            "conditions": condition_summaries,
            "comparisons": comparisons,
            "completed_units": len(checkpoint_store._completed_keys),
            "total_units": total_units,
            "seconds": elapsed,
            "gpu_cost_usd": elapsed * a10_usd_per_sec,
        }

    # --- STEP 1: Mandatory Gate 3a sanity check FIRST (dinov3_vits16 k=64 connections_on on sub-01) ---
    sanity_cond_key = str(sanity_cfg.get("condition_key", "dinov3_vits16_k64"))
    sanity_subject = str(sanity_cfg.get("subject", "sub-01"))
    sanity_mode = str(sanity_cfg.get("recurrence_mode", "connections_on"))
    sanity_encoder = sanity_cond_key.rsplit("_k", 1)[0]
    sanity_k = int(sanity_cond_key.rsplit("_k", 1)[1])

    if sanity_subject not in train_windows:
        raise RuntimeError(
            f"Mandatory Gate 3a sanity check subject '{sanity_subject}' is not in loaded_subjects {loaded_subjects}"
        )

    s_tr_p, s_te_p, s_meta = _ensure_condition_pulses(sanity_cond_key, sanity_encoder, sanity_k)
    s_wcfg = _width_config(r3a_cfg, sanity_k)
    s_amp = _resolve_amplitude(sanity_cond_key, s_meta, s_tr_p, s_wcfg)
    _run_no_dish(sanity_cond_key, s_tr_p, s_te_p)
    sanity_on_records = _run_dish_mode(
        sanity_cond_key,
        sanity_mode,
        sanity_mode == "connections_on",
        s_tr_p,
        s_te_p,
        stim_pad_indices=s_meta["stim_pad_indices"],
        pulse_amplitude=s_amp,
    )
    sub01_sanity_rows = [
        {
            "wiring_seed": int(r["wiring_seed"]),
            "noise_seed": int(r["noise_seed"]),
            "eeg_r": float(r["targets"][sanity_subject]["eeg_r"]),
        }
        for r in sanity_on_records
    ]
    sanity_result = evaluate_sanity_check(
        sub01_sanity_rows,
        target_dish_r=float(sanity_cfg.get("target_dish_r", DEFAULT_SANITY_TARGET)),
        min_dish_r=float(sanity_cfg.get("min_dish_r", DEFAULT_SANITY_MIN)),
        max_dish_r=float(sanity_cfg.get("max_dish_r", DEFAULT_SANITY_MAX)),
        subject=sanity_subject,
        condition_key=sanity_cond_key,
        recurrence_mode=sanity_mode,
    )
    print(f"[Gate 3a sanity check] {sanity_result['reason']}", flush=True)
    if not sanity_result["passed"]:
        fail_payload = _build_payload("sanity_check_failed", sanity_result, {}, {})
        atomic_write_json(summary_path, fail_payload)
        atomic_write_text(gate3a_path, render_gate3a_markdown(fail_payload))
        checkpoint_store.write_progress(
            status="failed_sanity_check",
            extra_sections=["## Sanity Check Failure", "", sanity_result["reason"]],
        )
        if adapted_cb is not None:
            adapted_cb("__sanity_check_failed__", summary_path)
        raise RuntimeError(sanity_result["reason"])

    # Finish the complementary recurrence mode for the sanity condition (connections_off).
    for recurrent, mode in RECURRENCE_MODES:
        if (sanity_cond_key, mode) not in dish_store:
            _run_dish_mode(
                sanity_cond_key,
                mode,
                recurrent,
                s_tr_p,
                s_te_p,
                stim_pad_indices=s_meta["stim_pad_indices"],
                pulse_amplitude=s_amp,
            )

    # --- STEP 2: Remaining k=64 finalists ---
    if 64 in widths:
        for enc_name in finalists_cfg:
            cond_key = f"{enc_name}_k64"
            if cond_key == sanity_cond_key:
                continue
            tr_p, te_p, meta = _ensure_condition_pulses(cond_key, enc_name, 64)
            wcfg = _width_config(r3a_cfg, 64)
            amp = _resolve_amplitude(cond_key, meta, tr_p, wcfg)
            _run_no_dish(cond_key, tr_p, te_p)
            for recurrent, mode in RECURRENCE_MODES:
                _run_dish_mode(
                    cond_key,
                    mode,
                    recurrent,
                    tr_p,
                    te_p,
                    stim_pad_indices=meta["stim_pad_indices"],
                    pulse_amplitude=amp,
                )

    # --- STEP 3: Matched-score-at-equal-k=64 Gaussian pulse-noise control ---
    if matched_enabled:
        m_key = str(matched_cfg.get("condition_key", "dinov3_vits16_matched_k64"))
        src_key = str(matched_cfg.get("source_condition", "dinov3_vits16_k64"))
        tgt_key = str(matched_cfg.get("target_condition", "dinov3_convnext_tiny_k64"))
        m_subject = str(matched_cfg.get("subject", "sub-01"))
        src_tr_p, src_te_p = condition_pulses[src_key]
        tgt_tr_p, _ = condition_pulses[tgt_key]
        src_meta = condition_metas[src_key]

        calib_noise_key = f"calib_noise_{m_key}"
        cached_noise_cal = checkpoint_store.load(calib_noise_key)
        if cached_noise_cal is not None:
            matched_score_calibration = cached_noise_cal
            m_tr_p, m_te_p = make_deterministic_matched_pulses(
                src_tr_p,
                src_te_p,
                sigma=float(cached_noise_cal["sigma"]),
                noise_seed=int(cached_noise_cal["noise_seed"]),
                test_noise_seed=int(cached_noise_cal["test_noise_seed"]),
            )
            assert m_te_p is not None
            if not checkpoint_store.is_recorded(calib_noise_key):
                checkpoint_store.mark_resumed(
                    calib_noise_key,
                    progress_summary=(
                        f"sigma={float(cached_noise_cal['sigma']):.4f} "
                        f"val_r={float(cached_noise_cal['matched_val_eeg_r']):.4f} "
                        f"(target={float(cached_noise_cal['target_val_eeg_r']):.4f})"
                    ),
                    advance=False,
                )
        else:
            print(
                f"calibrating equal-k=64 pulse noise for {m_key} on {m_subject} fit/val only",
                flush=True,
            )
            m_tr_p, m_te_p, matched_score_calibration = calibrate_matched_score_noise(
                src_tr_p,
                tgt_tr_p,
                train_windows[m_subject],
                fit_idx_arr,
                val_idx_arr,
                alpha_grid,
                default_alpha=default_alpha,
                tolerance=float(matched_cfg.get("tolerance", 0.01)),
                noise_seed=int(matched_cfg.get("noise_seed", 2026)),
                initial_sigma=float(matched_cfg.get("initial_sigma", 0.02)),
                max_sigma=float(matched_cfg.get("max_sigma", 8.0)),
                max_bisect_steps=int(matched_cfg.get("max_bisect_steps", 14)),
                device=resolved_device,
                source_test_pulses=src_te_p,
            )
            assert m_te_p is not None
            checkpoint_store.save(
                calib_noise_key,
                matched_score_calibration,
                progress_summary=(
                    f"sigma={float(matched_score_calibration['sigma']):.4f} "
                    f"val_r={float(matched_score_calibration['matched_val_eeg_r']):.4f} "
                    f"(target={float(matched_score_calibration['target_val_eeg_r']):.4f})"
                ),
                advance=False,
            )

        m_meta = {
            "condition_key": m_key,
            "encoder": src_meta["encoder"],
            "family": src_meta["family"],
            "role": "matched_score_control",
            "control": True,
            "source_condition": src_key,
            "target_condition": tgt_key,
            "k": 64,
            "n_frames": int(src_meta["n_frames"]),
            "n_sites": int(src_meta["n_sites"]),
            "stim_pad_indices": list(src_meta["stim_pad_indices"]),
            "pulse_amplitude": float(src_meta["pulse_amplitude"]),
            "calibrate_amplitude": False,
            "pulse_transform": {
                "transform_kind": "site_pulse_transform_plus_gaussian_noise",
                "k": 64,
                "sigma": float(matched_score_calibration["sigma"]),
                "rank_stats": matched_score_calibration["rank_stats"],
            },
            "noise_calibration": matched_score_calibration,
        }
        condition_pulses[m_key] = (m_tr_p, m_te_p)
        condition_metas[m_key] = m_meta

        _run_no_dish(m_key, m_tr_p, m_te_p)
        for recurrent, mode in RECURRENCE_MODES:
            _run_dish_mode(
                m_key,
                mode,
                recurrent,
                m_tr_p,
                m_te_p,
                stim_pad_indices=m_meta["stim_pad_indices"],
                pulse_amplitude=float(m_meta["pulse_amplitude"]),
            )

    # --- STEP 4: Remaining widths (e.g. k = 128) ---
    for k in widths:
        if k == 64:
            continue
        wcfg = _width_config(r3a_cfg, k)
        for enc_name in finalists_cfg:
            cond_key = f"{enc_name}_k{k}"
            tr_p, te_p, meta = _ensure_condition_pulses(cond_key, enc_name, k)
            amp = _resolve_amplitude(cond_key, meta, tr_p, wcfg)
            _run_no_dish(cond_key, tr_p, te_p)
            for recurrent, mode in RECURRENCE_MODES:
                _run_dish_mode(
                    cond_key,
                    mode,
                    recurrent,
                    tr_p,
                    te_p,
                    stim_pad_indices=meta["stim_pad_indices"],
                    pulse_amplitude=amp,
                )

    # --- STEP 5: Aggregate summaries & paired-seed comparisons ---
    condition_summaries: dict[str, dict[str, Any]] = {}
    for cond_key in planned_keys:
        condition_summaries[cond_key] = summarize_condition(
            condition_metas[cond_key],
            no_dish_store[cond_key],
            dish_store[(cond_key, "connections_on")],
            dish_store[(cond_key, "connections_off")],
            loaded_subjects,
            ceilings_resolved,
        )

    comparisons: dict[str, dict[str, Any]] = {}
    if "dinov3_vits16_k64" in condition_summaries and "dinov3_convnext_tiny_k64" in condition_summaries:
        comparisons["matched_width_k64"] = build_paired_comparison(
            name="matched_width_k64",
            label="Matched Width `k = 64`",
            condition_a="dinov3_vits16_k64",
            condition_b="dinov3_convnext_tiny_k64",
            conditions=condition_summaries,
            loaded_subjects=loaded_subjects,
        )
    if "dinov3_vits16_k128" in condition_summaries and "dinov3_convnext_tiny_k128" in condition_summaries:
        comparisons["matched_width_k128"] = build_paired_comparison(
            name="matched_width_k128",
            label="Matched Width `k = 128`",
            condition_a="dinov3_vits16_k128",
            condition_b="dinov3_convnext_tiny_k128",
            conditions=condition_summaries,
            loaded_subjects=loaded_subjects,
        )
    if matched_enabled:
        m_key = str(matched_cfg.get("condition_key", "dinov3_vits16_matched_k64"))
        tgt_key = str(matched_cfg.get("target_condition", "dinov3_convnext_tiny_k64"))
        if m_key in condition_summaries and tgt_key in condition_summaries:
            comparisons["matched_score_equal_k64"] = build_paired_comparison(
                name="matched_score_equal_k64",
                label="Matched Score at Equal Width `k = 64`",
                condition_a=m_key,
                condition_b=tgt_key,
                conditions=condition_summaries,
                loaded_subjects=loaded_subjects,
            )

    final_payload = _build_payload("completed", sanity_result, condition_summaries, comparisons)
    atomic_write_json(summary_path, final_payload)
    atomic_write_text(gate3a_path, render_gate3a_markdown(final_payload))
    checkpoint_store.finish(
        extra_sections=[
            "## Gate 3a Final Summary",
            "",
            f"- Sanity check (`sub-01`, `k=64`, `connections_on`): **PASS** (`{_fmt(sanity_result['mean_eeg_r'], 6)}`)",
            f"- Artifacts: `{summary_path}` and `{gate3a_path}`",
        ]
    )
    return final_payload
