"""Fast diagnostic suite explaining Round 3a / Gate 3a's two core findings.

1. k = 64 Mechanism (why dinov3_vits16 kept 63.6% / 65.5% matched vs
   dinov3_convnext_tiny 45.6% through the connected dish):
   - Pre-dish representation & pulse diagnostics: PCA eigenvalue spectrum,
     cumulative variance curve, participation ratio (effective rank),
     pulse-slot marginal distributions & clipping/saturation rates, and
     spatial/temporal autocorrelation across the 8 pads x 8 frames.
   - Programmatic audit of Round 3a's pulse transforms (`site_pulse_transform`
     vs `pca_minmax`) including `SitePulseTransform.transform()`'s axis-order
     mapping and electrode coupling geometry.
   - Two train-only causal ablations passed through the same dish seed grid
     with `connections_on` and `connections_off`:
       * Slot-permutation controls: pad-only (`perm_pad`) and full 64-slot
         (`perm_all64`), preserving marginal spectra & no-dish Ridge r.
       * Spectrum-whitening / variance-equalization control (`whitened`):
         train-only ZCA whitening equalizing variance across all 64 dimensions
         before matched-scale mapping to `[0, 1]` pulses.

2. k = 128 SNR & Electrode-Crowding Diagnostics (why both encoders dropped to
   27-30% kept at k = 128, 16 pads, amp = 12.0):
   - k = 128 via 8 pads x 16 frames at amp = 36.0 (high per-pad drive SNR,
     uncrowded 8-pad layout, identical 128-dim flattened pulse vector).
   - k = 128 via 16 pads x 8 frames amplitude sweep (amp in [12, 20, 28, 36]
     for dinov3_vits16 and [12, 36] for dinov3_convnext_tiny) logging firing
     rates (`on`/`off`) and EEG r / kept fraction (`on`/`off`).
   - k = 64 (8 pads x 8 frames) at amp = 12.0 (isolates low per-pad drive
     amplitude on the uncrowded 8-pad layout).

All PCA transforms, [0, 1] min-max scalers, ZCA whitening matrices, pulse
scalings, and Ridge alpha selections are fit strictly on training / validation
photographs only — never on held-out test data.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.decomposition import PCA

from src.checkpoint import (
    CheckpointStore,
    atomic_write_json,
    atomic_write_text,
)
from src.fast_ridge import resolve_device, score_feature_matrix_targets
from src.network import _grid_positions
from src.round3a import (
    PADS_K64,
    PADS_K128,
    RECURRENCE_MODES,
    _atomic_save_npy,
    _build_eeg_targets,
    _fmt,
    _fmt_pct,
    _fmt_signed,
    _fmt_wins,
    _safe_ratio,
    _wrap_on_checkpoint,
    build_paired_comparison,
    fit_pca_pulse_transform,
    make_dish_config,
    simulate_dish_binned,
    summarize_condition,
)
from src.spatiotemporal import _as_sites, fit_site_pulse_transform


# ---------------------------------------------------------------------------
# Pre-dish representation, geometry, and pulse diagnostics
# ---------------------------------------------------------------------------


def compute_pad_geometry(
    stim_pad_indices: Sequence[int],
    *,
    pad_spread: float = 0.18,
    n_pads_total: int = 64,
) -> dict[str, Any]:
    """Compute physical inter-pad distances and Gaussian coupling overlap on the 8x8 pad grid."""
    pads = [int(p) for p in stim_pad_indices]
    pad_rows = int(round(np.sqrt(n_pads_total)))
    pad_cols = n_pads_total // pad_rows
    positions = _grid_positions(pad_rows, pad_cols)
    selected = positions[np.asarray(pads, dtype=np.int64)]
    diff = selected[:, None, :] - selected[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    coupling = np.exp(-(dist**2) / (2.0 * float(pad_spread) ** 2))

    n = len(pads)
    if n < 2:
        return {
            "n_pads": n,
            "stim_pad_indices": pads,
            "pad_spread": float(pad_spread),
            "min_interpad_distance": None,
            "mean_nearest_neighbor_distance": None,
            "max_pairwise_coupling": None,
            "mean_nearest_neighbor_coupling": None,
            "mean_all_pairs_coupling": None,
            "pairwise_coupling_matrix": coupling.tolist(),
        }

    off_mask = ~np.eye(n, dtype=bool)
    dist_no_diag = np.where(off_mask, dist, np.inf)
    nn_dist = np.min(dist_no_diag, axis=1)
    coupling_no_diag = np.where(off_mask, coupling, -np.inf)
    nn_coupling = np.max(coupling_no_diag, axis=1)
    crosstalk_per_pad = np.sum(np.where(off_mask, coupling, 0.0), axis=1)
    triu = np.triu_indices(n, k=1)

    return {
        "n_pads": n,
        "stim_pad_indices": pads,
        "pad_spread": float(pad_spread),
        "min_interpad_distance": float(np.min(dist[triu])),
        "mean_nearest_neighbor_distance": float(np.mean(nn_dist)),
        "max_pairwise_coupling": float(np.max(coupling[triu])),
        "mean_nearest_neighbor_coupling": float(np.mean(nn_coupling)),
        "mean_all_pairs_coupling": float(np.mean(coupling[triu])),
        "mean_total_crosstalk_per_pad": float(np.mean(crosstalk_per_pad)),
    }


def _participation_ratio(eigvals: np.ndarray) -> float:
    ev = np.maximum(np.asarray(eigvals, dtype=np.float64), 0.0)
    total = float(np.sum(ev))
    denom = float(np.sum(ev * ev))
    if total <= 0.0 or denom <= 0.0:
        return 0.0
    return float((total * total) / denom)


def _dims_for_threshold(cum_ratio: np.ndarray, threshold: float) -> int | None:
    hits = np.where(cum_ratio >= float(threshold) - 1e-12)[0]
    if hits.size == 0:
        return None
    return int(hits[0]) + 1


def _spectrum_stats_from_matrix(matrix_2d: np.ndarray) -> dict[str, Any]:
    """Exact covariance eigenvalue spectrum & participation ratio of a 2D (N, D) matrix."""
    x = np.asarray(matrix_2d, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"Expected 2D matrix with >= 2 rows, got {x.shape}")
    n, d = int(x.shape[0]), int(x.shape[1])
    xc = x - x.mean(axis=0, keepdims=True)
    denom = float(max(n - 1, 1))
    if d <= n:
        gram = (xc.T @ xc) / denom
    else:
        gram = (xc @ xc.T) / denom
    raw_ev = np.linalg.eigvalsh(gram)[::-1]
    ev = np.maximum(raw_ev, 0.0)
    total = float(np.sum(ev))
    evr = (ev / total) if total > 0.0 else np.zeros_like(ev)
    cum = np.cumsum(evr)

    s_max = float(np.sqrt(ev[0])) if ev.size else 0.0
    tol = max(n, d) * np.finfo(np.float64).eps * s_max
    mat_rank = int(np.sum(np.sqrt(ev) > tol))
    s_min = float(np.sqrt(ev[-1])) if ev.size else 0.0
    cond = float(s_max / s_min) if s_min > 1e-15 else float("inf")

    def _share(m: int) -> float:
        if evr.size == 0:
            return 0.0
        return float(cum[min(m, evr.size) - 1])

    return {
        "n_samples": n,
        "n_dims": d,
        "total_variance": total,
        "eigenvalues": [float(v) for v in ev],
        "explained_variance_ratio": [float(v) for v in evr],
        "cumulative_variance_ratio": [float(v) for v in cum],
        "top1_var_share": _share(1),
        "top4_var_share": _share(4),
        "top8_var_share": _share(8),
        "top16_var_share": _share(16),
        "top32_var_share": _share(32),
        "n_dims_for_50pct": _dims_for_threshold(cum, 0.50),
        "n_dims_for_80pct": _dims_for_threshold(cum, 0.80),
        "n_dims_for_90pct": _dims_for_threshold(cum, 0.90),
        "participation_ratio": _participation_ratio(ev),
        "matrix_rank": mat_rank,
        "condition_number": None if not np.isfinite(cond) else cond,
    }


def compute_raw_pca_spectrum(
    train_raw: np.ndarray,
    *,
    max_components: int = 64,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute train-only PCA eigenvalue spectrum, cumulative curve, and PR on raw encoder features."""
    arr = np.asarray(train_raw, dtype=np.float64)
    if arr.ndim > 2:
        flat = arr.reshape(arr.shape[0], -1)
    elif arr.ndim == 2:
        flat = arr
    else:
        raise ValueError(f"Expected >=2D raw features, got {arr.shape}")

    n_train, raw_dim = int(flat.shape[0]), int(flat.shape[1])
    if n_train < 2:
        raise ValueError(f"Need >= 2 training samples, got {n_train}")

    full_stats = _spectrum_stats_from_matrix(flat)
    n_comp = min(int(max_components), n_train - 1, raw_dim)
    pca = PCA(n_components=n_comp, random_state=int(seed))
    pca.fit(flat.astype(np.float32))
    top_ev = np.maximum(np.asarray(pca.explained_variance_, dtype=np.float64), 0.0)
    full_total = max(float(full_stats["total_variance"]), 1e-15)
    evr_full = top_ev / full_total
    cum_full = np.cumsum(evr_full)
    top_total = max(float(np.sum(top_ev)), 1e-15)
    evr_topk = top_ev / top_total
    cum_topk = np.cumsum(evr_topk)

    def _share(cum_arr: np.ndarray, m: int) -> float:
        if cum_arr.size == 0:
            return 0.0
        return float(cum_arr[min(m, cum_arr.size) - 1])

    return {
        "fit_split": "train",
        "n_train": n_train,
        "raw_shape": [int(v) for v in arr.shape],
        "raw_dim": raw_dim,
        "n_components": n_comp,
        "total_raw_variance": float(full_stats["total_variance"]),
        "participation_ratio_full": float(full_stats["participation_ratio"]),
        "participation_ratio_topk": _participation_ratio(top_ev),
        "matrix_rank_full": int(full_stats["matrix_rank"]),
        "eigenvalues": [float(v) for v in top_ev],
        "explained_variance_ratio_of_full": [float(v) for v in evr_full],
        "cumulative_variance_ratio_of_full": [float(v) for v in cum_full],
        "explained_variance_ratio_within_topk": [float(v) for v in evr_topk],
        "cumulative_variance_ratio_within_topk": [float(v) for v in cum_topk],
        "top1_var_share_full": _share(cum_full, 1),
        "top4_var_share_full": _share(cum_full, 4),
        "top8_var_share_full": _share(cum_full, 8),
        "top16_var_share_full": _share(cum_full, 16),
        "top32_var_share_full": _share(cum_full, 32),
        "top64_var_share_full": _share(cum_full, 64),
        "top1_var_share_topk": _share(cum_topk, 1),
        "top4_var_share_topk": _share(cum_topk, 4),
        "top8_var_share_topk": _share(cum_topk, 8),
        "top16_var_share_topk": _share(cum_topk, 16),
        "top32_var_share_topk": _share(cum_topk, 32),
        "n_dims_for_50pct_full": full_stats["n_dims_for_50pct"],
        "n_dims_for_80pct_full": full_stats["n_dims_for_80pct"],
        "n_dims_for_90pct_full": full_stats["n_dims_for_90pct"],
    }


def _safe_corr_matrix(matrix_2d: np.ndarray) -> np.ndarray:
    x = np.asarray(matrix_2d, dtype=np.float64)
    xc = x - x.mean(axis=0, keepdims=True)
    norms = np.sqrt(np.sum(xc * xc, axis=0))
    valid = norms > 1e-12
    z = np.zeros_like(xc)
    z[:, valid] = xc[:, valid] / norms[valid]
    corr = z.T @ z
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def _single_split_pulse_diagnostics(
    pulses: np.ndarray,
    stim_pad_indices: Sequence[int],
    *,
    pad_spread: float = 0.18,
) -> dict[str, Any]:
    arr = np.asarray(pulses, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D pulses (n, frames, sites), got {arr.shape}")
    n, n_frames, n_sites = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
    k = n_frames * n_sites
    flat = arr.reshape(n, k)

    # 1. Spectrum of the k-dim pulse matrix
    spectrum = _spectrum_stats_from_matrix(flat)

    # 2. Marginal distributions & clipping/saturation rates
    slot_means = flat.mean(axis=0)
    slot_stds = flat.std(axis=0)
    slot_vars = flat.var(axis=0).reshape(n_frames, n_sites)
    at_zero = flat <= 1e-6
    at_one = flat >= (1.0 - 1e-6)
    clipped = at_zero | at_one
    below_005 = flat < 0.05
    above_095 = flat > 0.95
    middle_20_80 = (flat >= 0.20) & (flat <= 0.80)
    slot_clip_rates = clipped.mean(axis=0)

    q_vals = np.quantile(flat, [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
    min_slot_std = float(np.min(slot_stds))
    max_slot_std = float(np.max(slot_stds))
    frame_mean_var = [float(v) for v in slot_vars.mean(axis=1)]
    pad_mean_var = [float(v) for v in slot_vars.mean(axis=0)]

    marginals = {
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "min": float(flat.min()),
        "max": float(flat.max()),
        "quantiles": {
            "q01": float(q_vals[0]),
            "q05": float(q_vals[1]),
            "q25": float(q_vals[2]),
            "q50": float(q_vals[3]),
            "q75": float(q_vals[4]),
            "q95": float(q_vals[5]),
            "q99": float(q_vals[6]),
        },
        "slot_mean_min": float(np.min(slot_means)),
        "slot_mean_max": float(np.max(slot_means)),
        "slot_std_min": min_slot_std,
        "slot_std_median": float(np.median(slot_stds)),
        "slot_std_mean": float(np.mean(slot_stds)),
        "slot_std_max": max_slot_std,
        "slot_std_max_over_min": (
            float(max_slot_std / min_slot_std) if min_slot_std > 1e-12 else None
        ),
        "frac_at_zero": float(at_zero.mean()),
        "frac_at_one": float(at_one.mean()),
        "frac_clipped": float(clipped.mean()),
        "frac_below_005": float(below_005.mean()),
        "frac_above_095": float(above_095.mean()),
        "frac_extreme_005": float((below_005 | above_095).mean()),
        "frac_middle_20_80": float(middle_20_80.mean()),
        "mean_slot_clipped_frac": float(slot_clip_rates.mean()),
        "max_slot_clipped_frac": float(slot_clip_rates.max()),
        "frame_mean_var": frame_mean_var,
        "pad_mean_var": pad_mean_var,
        "frame0_over_last_frame_var": (
            float(frame_mean_var[0] / frame_mean_var[-1])
            if frame_mean_var[-1] > 1e-12
            else None
        ),
    }

    # 3. Spatial & temporal autocorrelation across (n_frames, n_sites)
    corr = _safe_corr_matrix(flat)
    corr_4d = corr.reshape(n_frames, n_sites, n_frames, n_sites)

    # Temporal autocorrelation (same pad s, across frames f1 vs f2)
    lag_curve: list[float] = []
    for lag in range(1, n_frames):
        vals = [
            float(corr_4d[f, s, f + lag, s])
            for f in range(n_frames - lag)
            for s in range(n_sites)
        ]
        lag_curve.append(float(np.mean(vals)) if vals else 0.0)

    lag1_vals = [
        float(corr_4d[f, s, f + 1, s])
        for f in range(n_frames - 1)
        for s in range(n_sites)
    ]
    temp_all_vals = [
        float(corr_4d[f1, s, f2, s])
        for s in range(n_sites)
        for f1 in range(n_frames)
        for f2 in range(f1 + 1, n_frames)
    ]
    per_pad_temp = []
    for s in range(n_sites):
        p_vals = [
            float(corr_4d[f1, s, f2, s])
            for f1 in range(n_frames)
            for f2 in range(f1 + 1, n_frames)
        ]
        per_pad_temp.append(float(np.mean(p_vals)) if p_vals else 0.0)

    # Spatial correlation (same frame f, across pads s1 vs s2)
    adj_pad_vals = [
        float(corr_4d[f, s, f, s + 1])
        for f in range(n_frames)
        for s in range(n_sites - 1)
    ]
    spat_all_vals = [
        float(corr_4d[f, s1, f, s2])
        for f in range(n_frames)
        for s1 in range(n_sites)
        for s2 in range(s1 + 1, n_sites)
    ]

    # Physical electrode-coupling weighted spatial correlation
    positions = _grid_positions(8, 8)
    pad_pos = positions[np.asarray(list(stim_pad_indices), dtype=np.int64)]
    pad_dist = np.linalg.norm(pad_pos[:, None, :] - pad_pos[None, :, :], axis=-1)
    pad_coupling = np.exp(-(pad_dist**2) / (2.0 * float(pad_spread) ** 2))
    weighted_num = 0.0
    weighted_den = 0.0
    for f in range(n_frames):
        for s1 in range(n_sites):
            for s2 in range(s1 + 1, n_sites):
                w = float(pad_coupling[s1, s2])
                weighted_num += w * float(corr_4d[f, s1, f, s2])
                weighted_den += w
    coupling_weighted_corr = float(weighted_num / weighted_den) if weighted_den > 0.0 else 0.0

    off_triu = np.triu_indices(k, k=1)
    global_offdiag_abs = float(np.mean(np.abs(corr[off_triu]))) if k > 1 else 0.0

    autocorr = {
        "temporal_lag1_corr": float(np.mean(lag1_vals)) if lag1_vals else 0.0,
        "temporal_lag1_abs_corr": float(np.mean(np.abs(lag1_vals))) if lag1_vals else 0.0,
        "temporal_all_pairs_corr": float(np.mean(temp_all_vals)) if temp_all_vals else 0.0,
        "temporal_all_pairs_abs_corr": (
            float(np.mean(np.abs(temp_all_vals))) if temp_all_vals else 0.0
        ),
        "temporal_lag_curve": lag_curve,
        "per_pad_temporal_corr": per_pad_temp,
        "spatial_adjacent_pad_corr": float(np.mean(adj_pad_vals)) if adj_pad_vals else 0.0,
        "spatial_adjacent_pad_abs_corr": (
            float(np.mean(np.abs(adj_pad_vals))) if adj_pad_vals else 0.0
        ),
        "spatial_all_pairs_corr": float(np.mean(spat_all_vals)) if spat_all_vals else 0.0,
        "spatial_all_pairs_abs_corr": (
            float(np.mean(np.abs(spat_all_vals))) if spat_all_vals else 0.0
        ),
        "spatial_coupling_weighted_corr": coupling_weighted_corr,
        "global_offdiag_mean_abs_corr": global_offdiag_abs,
    }

    return {
        "shape": [n, n_frames, n_sites],
        "k": k,
        "spectrum": spectrum,
        "marginals": marginals,
        "autocorrelation": autocorr,
    }


def compute_pulse_diagnostics(
    train_pulses: np.ndarray,
    test_pulses: np.ndarray,
    stim_pad_indices: Sequence[int],
    *,
    pad_spread: float = 0.18,
) -> dict[str, Any]:
    """Compute spectrum, marginal/clipping, and spatiotemporal autocorrelation diagnostics."""
    return {
        "pad_geometry": compute_pad_geometry(stim_pad_indices, pad_spread=pad_spread),
        "train": _single_split_pulse_diagnostics(
            train_pulses, stim_pad_indices, pad_spread=pad_spread
        ),
        "test": _single_split_pulse_diagnostics(
            test_pulses, stim_pad_indices, pad_spread=pad_spread
        ),
    }


def audit_pulse_transforms(config: dict[str, Any]) -> dict[str, Any]:
    """Programmatic audit of Round 3a's pulse transform & electrode layout mechanics."""
    diag_cfg = config["round3a_diagnostics"]
    finalists = diag_cfg["finalists"]
    pad_spread = float(config["dish"]["pad_spread"])
    pads_8 = [int(p) for p in diag_cfg.get("pads_8", list(PADS_K64))]
    pads_16 = [int(p) for p in diag_cfg.get("pads_16", list(PADS_K128))]

    modes = {
        enc_name: str(spec.get("k64_pulse_mode", "pca_minmax"))
        for enc_name, spec in finalists.items()
    }
    asymmetric_k64_modes = len(set(modes.values())) > 1
    geom_8 = compute_pad_geometry(pads_8, pad_spread=pad_spread)
    geom_16 = compute_pad_geometry(pads_16, pad_spread=pad_spread)

    findings = [
        {
            "id": "asymmetric_k64_pulse_mode",
            "severity": "critical",
            "summary": (
                "Round 3a used different k=64 pulse transforms across finalists: "
                f"{modes}. dinov3_vits16_k64 used `site_pulse_transform` while "
                "dinov3_convnext_tiny_k64 and both k=128 runs used `pca_minmax`."
            ),
        },
        {
            "id": "site_pulse_transform_axis_order",
            "severity": "critical",
            "summary": (
                "In `src/spatiotemporal.py::SitePulseTransform.transform()`, "
                "`framed` has shape `(N, n_sites=8, n_frames=8)` (spatial site x per-site PC), "
                "is flattened in C-order and min-max scaled, then reshaped directly to "
                "`(N, n_frames=8, n_sites=8)` without a transpose. Consequently, "
                "frame index `f` carries spatial patch `s=f` and pad `p` carries shared "
                "PCA component `c=p` across all 8 frames, creating strong temporal "
                "autocorrelation on every pad and high-SNR top-8 PC signal in every frame."
            ),
        },
        {
            "id": "pca_minmax_frame0_concentration_and_orthogonality",
            "severity": "high",
            "summary": (
                "In `src/round3a.py::fit_pca_pulse_transform()` (`pca_minmax`), 64 or 128 "
                "mutually orthogonal global PCs are min-max scaled independently to [0, 1] "
                "and reshaped in C-order to `(N, n_frames, n_sites)`. Thus Frame 0 receives "
                "the highest-variance top PCs (140 ms before the response window), Frame 7 "
                "receives the lowest-SNR tail PCs stretched to [0, 1] by outlier-sensitive "
                "min-max scaling, and cross-frame temporal autocorrelation on each pad is ~0."
            ),
        },
        {
            "id": "k128_16pad_crowding_and_low_drive",
            "severity": "high",
            "summary": (
                f"Moving from 8 pads (mean NN dist {geom_8['mean_nearest_neighbor_distance']:.3f}, "
                f"mean NN overlap {geom_8['mean_nearest_neighbor_coupling']:.3f}, "
                f"mean total crosstalk/pad {geom_8['mean_total_crosstalk_per_pad']:.2f}) to 16 pads "
                f"(mean NN dist {geom_16['mean_nearest_neighbor_distance']:.3f}, "
                f"mean NN overlap {geom_16['mean_nearest_neighbor_coupling']:.3f}, "
                f"mean total crosstalk/pad {geom_16['mean_total_crosstalk_per_pad']:.2f} "
                f"at pad_spread={pad_spread:.2f}) "
                "forced val-calibrated pulse_amplitude down 3x (36.0 -> 12.0) to hold "
                "recurrent firing near 2.0 spikes/bin, cutting connections_off firing in half "
                "(0.195 -> 0.090) and raising recurrent/direct firing ratio from ~10x to ~21x."
            ),
        },
    ]

    return {
        "k64_pulse_modes_by_encoder": modes,
        "asymmetric_k64_modes": asymmetric_k64_modes,
        "pad_geometry_8": geom_8,
        "pad_geometry_16": geom_16,
        "findings": findings,
    }


# ---------------------------------------------------------------------------
# Train-only causal ablation transforms
# ---------------------------------------------------------------------------


@dataclass
class SlotPermutationTransform:
    """Deterministic fixed slot permutation applied identically to train and test pulses."""

    mode: str  # "pad_only" or "all_slots"
    n_frames: int
    n_sites: int
    permutation: np.ndarray
    seed: int
    fit_split_: str = "train"

    def transform(self, pulses: np.ndarray) -> np.ndarray:
        arr = np.asarray(pulses, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[1:] != (self.n_frames, self.n_sites):
            raise ValueError(
                f"Expected pulses shape (n, {self.n_frames}, {self.n_sites}), got {arr.shape}"
            )
        if self.mode == "pad_only":
            return np.ascontiguousarray(arr[:, :, self.permutation]).astype(np.float32)
        if self.mode == "all_slots":
            flat = arr.reshape(arr.shape[0], self.n_frames * self.n_sites)
            permuted = flat[:, self.permutation]
            return np.ascontiguousarray(
                permuted.reshape(arr.shape[0], self.n_frames, self.n_sites)
            ).astype(np.float32)
        raise ValueError(f"Unknown permutation mode {self.mode!r}")


def build_slot_permutation(
    *,
    mode: str,
    n_frames: int,
    n_sites: int,
    seed: int,
) -> SlotPermutationTransform:
    """Construct a guaranteed non-identity deterministic pad-only or all-slot permutation."""
    if mode == "pad_only":
        size = int(n_sites)
    elif mode == "all_slots":
        size = int(n_frames) * int(n_sites)
    else:
        raise ValueError(f"Unknown permutation mode {mode!r}; expected 'pad_only' or 'all_slots'")
    if size < 2:
        raise ValueError(f"Need at least 2 slots to permute, got {size}")
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(size).astype(np.int64)
    if np.array_equal(perm, np.arange(size, dtype=np.int64)):
        perm = np.roll(perm, 1)
    return SlotPermutationTransform(
        mode=mode,
        n_frames=int(n_frames),
        n_sites=int(n_sites),
        permutation=perm,
        seed=int(seed),
        fit_split_="train",
    )


@dataclass
class SpectrumWhiteningTransform:
    """Train-only ZCA whitening + matched-scale [0, 1] pulse mapping.

    Equalizes variance across all k principal directions (Cov(Z_train) ~ I_k,
    destroying top-PC variance concentration) while preserving the exact k-dim
    linear subspace and minimizing rotation relative to the original slots.
    """

    mean_: np.ndarray
    whitening_matrix_: np.ndarray
    eigvals_: np.ndarray
    eps: float
    target_mean: float
    target_std: float
    scale_min: float
    scale_max: float
    n_frames: int
    n_sites: int
    n_samples_fit_: int
    fit_split_: str

    def transform_whitened(self, pre_minmax: np.ndarray) -> np.ndarray:
        x = np.asarray(pre_minmax, dtype=np.float64)
        if x.ndim == 3:
            x = x.reshape(x.shape[0], -1)
        if x.ndim != 2 or x.shape[1] != self.mean_.shape[0]:
            raise ValueError(
                f"Expected (n, {self.mean_.shape[0]}) pre-minmax features, got {x.shape}"
            )
        return (x - self.mean_) @ self.whitening_matrix_

    def transform(self, pre_minmax: np.ndarray) -> np.ndarray:
        z = self.transform_whitened(pre_minmax)
        mapped = self.target_mean + z * self.target_std
        clipped = np.clip(mapped, self.scale_min, self.scale_max)
        return clipped.reshape(z.shape[0], self.n_frames, self.n_sites).astype(np.float32)


def fit_spectrum_whitening(
    train_pre_minmax: np.ndarray,
    baseline_train_pulses: np.ndarray,
    *,
    n_frames: int,
    n_sites: int,
    scale_min: float = 0.0,
    scale_max: float = 1.0,
    eps_rel: float = 1e-6,
    max_sigma_cap: float = 2.5,
) -> SpectrumWhiteningTransform:
    """Fit ZCA variance-equalization transform strictly on training photos."""
    x = np.asarray(train_pre_minmax, dtype=np.float64)
    if x.ndim == 3:
        x = x.reshape(x.shape[0], -1)
    k = int(n_frames) * int(n_sites)
    if x.ndim != 2 or x.shape[1] != k:
        raise ValueError(f"Expected (n_train, {k}) train_pre_minmax, got {x.shape}")
    n_train = int(x.shape[0])
    if n_train <= k:
        raise ValueError(
            f"Need n_train ({n_train}) > k ({k}) for full-rank ZCA whitening"
        )

    mean_ = x.mean(axis=0)
    xc = x - mean_
    cov = (xc.T @ xc) / float(n_train - 1)
    raw_ev, raw_vecs = np.linalg.eigh(cov)
    eigvals = np.maximum(raw_ev[::-1], 0.0)
    eigvecs = raw_vecs[:, ::-1]

    mean_ev = float(np.mean(eigvals))
    eps = max(float(eps_rel) * mean_ev, 1e-12)
    inv_sqrt = 1.0 / np.sqrt(eigvals + eps)
    w_zca = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T

    # Match baseline train pulse mean and slot std (train-only) so dish firing
    # stays in the same operating regime while keeping clipping low.
    base_flat = np.asarray(baseline_train_pulses, dtype=np.float64).reshape(n_train, k)
    raw_mean = float(base_flat.mean())
    target_mean = float(np.clip(raw_mean, scale_min + 0.25, scale_max - 0.25))
    raw_std = float(np.mean(base_flat.std(axis=0)))
    headroom = min(target_mean - float(scale_min), float(scale_max) - target_mean)
    max_std = headroom / max(float(max_sigma_cap), 1.0)
    target_std = float(min(max(raw_std, 1e-3), max_std))

    return SpectrumWhiteningTransform(
        mean_=mean_,
        whitening_matrix_=w_zca,
        eigvals_=eigvals,
        eps=eps,
        target_mean=target_mean,
        target_std=target_std,
        scale_min=float(scale_min),
        scale_max=float(scale_max),
        n_frames=int(n_frames),
        n_sites=int(n_sites),
        n_samples_fit_=n_train,
        fit_split_="train",
    )


def fit_k64_base_representation(
    encoder_name: str,
    train_raw: np.ndarray,
    test_raw: np.ndarray,
    *,
    pulse_mode: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Fit exact Round 3a k=64 pulse transform on train photos and return pulses + pre-minmax."""
    if pulse_mode == "site_pulse_transform":
        st = fit_site_pulse_transform(train_raw, config)
        train_pulses = st.transform(train_raw)
        test_pulses = st.transform(test_raw)

        # Exact pre-minmax 64-dim matrix matching SitePulseTransform.transform()
        tr_sites = _as_sites(train_raw, st.n_sites)
        te_sites = _as_sites(test_raw, st.n_sites)
        tr_pre = st.pca.transform(
            tr_sites.reshape(tr_sites.shape[0] * st.n_sites, -1)
        ).reshape(tr_sites.shape[0], st.n_sites * st.n_frames).astype(np.float32)
        te_pre = st.pca.transform(
            te_sites.reshape(te_sites.shape[0] * st.n_sites, -1)
        ).reshape(te_sites.shape[0], st.n_sites * st.n_frames).astype(np.float32)
        meta = {
            "encoder": encoder_name,
            "transform_kind": "site_pulse_transform",
            "k": 64,
            "n_frames": int(st.n_frames),
            "n_sites": int(st.n_sites),
            "n_samples_fit": int(st.n_samples_fit_),
            "fit_split": str(st.fit_split_),
            "site_pca_explained_variance_ratio": [
                float(v) for v in st.pca.explained_variance_ratio_
            ],
        }
        return {
            "train_pulses": train_pulses,
            "test_pulses": test_pulses,
            "train_pre_minmax": tr_pre,
            "test_pre_minmax": te_pre,
            "meta": meta,
        }

    if pulse_mode == "pca_minmax":
        train_pulses, test_pulses, transform = fit_pca_pulse_transform(
            train_raw,
            test_raw,
            k=64,
            n_frames=8,
            n_sites=8,
            scale_min=float(config["image_features"]["scale_min"]),
            scale_max=float(config["image_features"]["scale_max"]),
            seed=int(config["seed"]),
        )
        tr_flat = np.asarray(train_raw, dtype=np.float32).reshape(train_raw.shape[0], -1)
        te_flat = np.asarray(test_raw, dtype=np.float32).reshape(test_raw.shape[0], -1)
        tr_pre = transform.pca.transform(tr_flat).astype(np.float32)
        te_pre = transform.pca.transform(te_flat).astype(np.float32)
        meta = {
            "encoder": encoder_name,
            "transform_kind": "pca_minmax",
            "k": 64,
            "n_frames": 8,
            "n_sites": 8,
            "n_samples_fit": int(transform.n_samples_fit_),
            "fit_split": str(transform.fit_split_),
            "global_pca_explained_variance_ratio": [
                float(v) for v in transform.pca.explained_variance_ratio_
            ],
        }
        return {
            "train_pulses": train_pulses,
            "test_pulses": test_pulses,
            "train_pre_minmax": tr_pre,
            "test_pre_minmax": te_pre,
            "meta": meta,
        }

    raise ValueError(f"Unknown k=64 pulse_mode {pulse_mode!r} for {encoder_name!r}")


def fit_k128_pulse_layouts(
    encoder_name: str,
    train_raw: np.ndarray,
    test_raw: np.ndarray,
    *,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Fit train-only k=128 PCA + [0, 1] min-max once and return both 16x8 and 8x16 layouts.

    Both layouts share the exact same flattened 128-dim pulse matrix (hence identical
    no-dish EEG r), cleanly isolating 16-pad spatial crowding vs 8-pad x 16-frame
    temporal encoding.
    """
    train_16x8, test_16x8, transform = fit_pca_pulse_transform(
        train_raw,
        test_raw,
        k=128,
        n_frames=8,
        n_sites=16,
        scale_min=float(config["image_features"]["scale_min"]),
        scale_max=float(config["image_features"]["scale_max"]),
        seed=int(config["seed"]),
    )
    train_8x16 = np.ascontiguousarray(train_16x8.reshape(train_16x8.shape[0], 16, 8)).astype(
        np.float32
    )
    test_8x16 = np.ascontiguousarray(test_16x8.reshape(test_16x8.shape[0], 16, 8)).astype(
        np.float32
    )
    return {
        "16x8": (train_16x8, test_16x8),
        "8x16": (train_8x16, test_8x16),
        "meta": {
            "encoder": encoder_name,
            "transform_kind": "pca_minmax",
            "k": 128,
            "n_samples_fit": int(transform.n_samples_fit_),
            "fit_split": str(transform.fit_split_),
        },
    }


# ---------------------------------------------------------------------------
# Spike cache resolution (reuses Round 1 / Round 3a baseline caches when present)
# ---------------------------------------------------------------------------


def resolve_diagnostic_spike_paths(
    condition_key: str,
    recurrence_mode: str,
    wiring_seed: int,
    noise_seed: int,
    *,
    spike_dir: Path,
    round1_spikes_dir: Path | None = None,
    round3a_spikes_dir: Path | None = None,
    reuse_cached_spikes: bool = True,
) -> tuple[Path, Path, str]:
    """Return (train_path, test_path, cache_source) reusing Round 1 / Round 3a spikes if available."""
    w = int(wiring_seed)
    n = int(noise_seed)

    if reuse_cached_spikes:
        if condition_key == "dinov3_vits16_k64_base" and round1_spikes_dir is not None:
            r1_stem = f"full_{recurrence_mode}_dino_w{w}_n{n}"
            r1_tr = round1_spikes_dir / f"{r1_stem}_train.npy"
            r1_te = round1_spikes_dir / f"{r1_stem}_test.npy"
            if r1_tr.is_file() and r1_te.is_file():
                return r1_tr, r1_te, "round1_cache"

        r3a_alias = {
            "dinov3_vits16_k64_base": "dinov3_vits16_k64",
            "dinov3_convnext_tiny_k64_base": "dinov3_convnext_tiny_k64",
            "dinov3_vits16_k128_16x8_amp12": "dinov3_vits16_k128",
            "dinov3_convnext_tiny_k128_16x8_amp12": "dinov3_convnext_tiny_k128",
        }.get(condition_key)
        if r3a_alias is not None and round3a_spikes_dir is not None:
            r3_stem = f"{r3a_alias}_{recurrence_mode}_w{w}_n{n}"
            r3_tr = round3a_spikes_dir / f"{r3_stem}_train.npy"
            r3_te = round3a_spikes_dir / f"{r3_stem}_test.npy"
            if r3_tr.is_file() and r3_te.is_file():
                return r3_tr, r3_te, "round3a_cache"

    stem = f"{condition_key}_{recurrence_mode}_w{w}_n{n}"
    return (
        spike_dir / f"{stem}_train.npy",
        spike_dir / f"{stem}_test.npy",
        "diagnostics_cache",
    )


def _amp_tag(amp: float) -> str:
    val = float(amp)
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return str(val).replace(".", "p")


# ---------------------------------------------------------------------------
# Report renderer (DIAGNOSTICS.md)
# ---------------------------------------------------------------------------


def render_diagnostics_markdown(summary: dict[str, Any]) -> str:
    """Render results/round3/DIAGNOSTICS.md covering pulse audit, Part 1, and Part 2."""
    loaded_subjects = list(summary.get("loaded_subjects", []))
    conditions = summary.get("conditions", {})
    comparisons = summary.get("comparisons", {})
    raw_spectra = summary.get("raw_pca_spectra", {})
    pulse_diags = summary.get("pulse_diagnostics", {})
    audit = summary.get("pulse_transform_audit", {})
    n_wirings = len(summary.get("wiring_seeds", []))
    n_noise = len(summary.get("noise_seeds", []))

    lines = [
        "# Round 3a Fast Diagnostic Suite: `k = 64` Mechanism & `k = 128` SNR / Crowding",
        "",
        f"- Status: **{summary.get('status', 'unknown')}**",
        f"- Loaded subjects ({len(loaded_subjects)}): {', '.join(loaded_subjects)}",
        f"- Seed grid: `{n_wirings}` wirings × `{n_noise}` noise seed(s) = `{n_wirings * n_noise}` paired runs per recurrence mode",
        f"- Dish batch size: `{summary.get('dish_batch_size', 'n/a')}` | Record mode: `{summary.get('record_mode', 'both')}`",
        f"- EEG scoring window: `{summary.get('window_ms', [70, 200])[0]:.0f}–{summary.get('window_ms', [70, 200])[1]:.0f} ms` (window-only `PrecomputedRidge`)",
        f"- Elapsed: `{_fmt(summary.get('seconds'), 1)} s` | Estimated A10 cost: `${_fmt(summary.get('gpu_cost_usd'), 3)}`",
        "",
        "## 1. Pulse-Transform & Electrode-Geometry Audit",
        "",
    ]

    for finding in audit.get("findings", []):
        lines.append(
            f"- **[{finding.get('severity', 'info').upper()}] `{finding['id']}`:** {finding['summary']}"
        )

    geom_8 = audit.get("pad_geometry_8")
    geom_16 = audit.get("pad_geometry_16")
    if geom_8 and geom_16:
        lines.extend(
            [
                "",
                "| layout | pads | min pad dist | mean NN dist | max Gaussian overlap | mean NN overlap | mean total crosstalk/pad |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| 8-pad (`PADS_K64`) | {geom_8['n_pads']} | {_fmt(geom_8['min_interpad_distance'], 3)} | "
                f"{_fmt(geom_8['mean_nearest_neighbor_distance'], 3)} | {_fmt(geom_8['max_pairwise_coupling'], 3)} | "
                f"{_fmt(geom_8['mean_nearest_neighbor_coupling'], 3)} | {_fmt(geom_8['mean_total_crosstalk_per_pad'], 3)} |",
                f"| 16-pad (`PADS_K128`) | {geom_16['n_pads']} | {_fmt(geom_16['min_interpad_distance'], 3)} | "
                f"{_fmt(geom_16['mean_nearest_neighbor_distance'], 3)} | {_fmt(geom_16['max_pairwise_coupling'], 3)} | "
                f"{_fmt(geom_16['mean_nearest_neighbor_coupling'], 3)} | {_fmt(geom_16['mean_total_crosstalk_per_pad'], 3)} |",
            ]
        )

    # Part 1A: Pre-dish spectra & pulse diagnostics
    lines.extend(["", "## 2. Part 1A: Pre-Dish Representation & Pulse Diagnostics (`k = 64`)", ""])
    if raw_spectra:
        lines.extend(
            [
                "### Raw Pooled Spatial-Map PCA Spectrum (Train Only)",
                "",
                "| encoder | raw dim | PR (full) | PR (top-64) | top-1 | top-4 | top-8 | top-16 | top-32 | top-64 | dims 50% / 80% / 90% |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for enc_name, sp in raw_spectra.items():
            d50 = sp.get("n_dims_for_50pct_full")
            d80 = sp.get("n_dims_for_80pct_full")
            d90 = sp.get("n_dims_for_90pct_full")
            lines.append(
                f"| `{enc_name}` | {sp['raw_dim']} | {_fmt(sp['participation_ratio_full'], 2)} | "
                f"{_fmt(sp['participation_ratio_topk'], 2)} | {_fmt_pct(sp['top1_var_share_full'])} | "
                f"{_fmt_pct(sp['top4_var_share_full'])} | {_fmt_pct(sp['top8_var_share_full'])} | "
                f"{_fmt_pct(sp['top16_var_share_full'])} | {_fmt_pct(sp['top32_var_share_full'])} | "
                f"{_fmt_pct(sp['top64_var_share_full'])} | {d50} / {d80} / {d90} |"
            )
        lines.append("")

    part1_keys = [
        k for k, c in conditions.items() if c["meta"].get("group") == "k64_mechanism"
    ]
    if part1_keys:
        lines.extend(
            [
                "### Post-Transform Pulse Diagnostics (`k = 64` Baseline & Causal Ablations)",
                "",
                "| condition | mode | PR (train) | top-8 var | mean / std | slot std max/min | test clip (0/1) | test extreme (<.05/>.95) | temp lag-1 r | temp all-pair r | spat all-pair r | spat coupling-w r | frame0/frame7 var |",
                "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for cond_key in part1_keys:
            pd = pulse_diags.get(cond_key)
            if not pd:
                continue
            tr = pd["train"]
            te = pd["test"]
            sp = tr["spectrum"]
            mg_tr = tr["marginals"]
            mg_te = te["marginals"]
            ac_tr = tr["autocorrelation"]
            mode_str = conditions[cond_key]["meta"]["pulse_transform"]["transform_kind"]
            lines.append(
                f"| `{cond_key}` | `{mode_str}` | {_fmt(sp['participation_ratio'], 2)} | "
                f"{_fmt_pct(sp['top8_var_share'])} | {_fmt(mg_tr['mean'], 3)} / {_fmt(mg_tr['std'], 3)} | "
                f"{_fmt(mg_tr['slot_std_max_over_min'], 2)} | {_fmt_pct(mg_te['frac_clipped'])} | "
                f"{_fmt_pct(mg_te['frac_extreme_005'])} | {_fmt_signed(ac_tr['temporal_lag1_corr'], 3)} | "
                f"{_fmt_signed(ac_tr['temporal_all_pairs_corr'], 3)} | "
                f"{_fmt_signed(ac_tr['spatial_all_pairs_corr'], 3)} | "
                f"{_fmt_signed(ac_tr['spatial_coupling_weighted_corr'], 3)} | "
                f"{_fmt(mg_tr['frame0_over_last_frame_var'], 2)} |"
            )
        lines.append("")

    # Part 1B: k=64 Causal Mechanism Ablations
    lines.extend(["## 3. Part 1B: `k = 64` Causal Mechanism Ablations (10-Subject Mean & Subject Average)", ""])
    if part1_keys:
        lines.extend(
            [
                "| condition | encoder | ablation | fire (on / off) | no-dish r (r/ceil) | on r (r/ceil) | kept on | off r (r/ceil) | kept off | Δ(on−off) | avg on r (kept) |",
                "| --- | --- | --- | --- | --- | --- | ---: | --- | ---: | ---: | --- |",
            ]
        )
        for cond_key in part1_keys:
            cond = conditions[cond_key]
            meta = cond["meta"]
            m = cond["mean_across_subjects"]
            avg = cond["subject_average"]
            fr_on = cond["firing_rates"]["connections_on"]["train_mean"]
            fr_off = cond["firing_rates"]["connections_off"]["train_mean"]
            lines.append(
                f"| `{cond_key}` | `{meta['encoder']}` | `{meta['ablation']}` | "
                f"{_fmt(fr_on, 3)} / {_fmt(fr_off, 3)} | "
                f"{_fmt(m['no_dish_eeg_r'])} ({_fmt(m['no_dish_over_ceiling'])}) | "
                f"{_fmt(m['connections_on_eeg_r'])} ({_fmt(m['connections_on_over_ceiling'])}) | "
                f"{_fmt_pct(m['kept_fraction_on'])} | "
                f"{_fmt(m['connections_off_eeg_r'])} ({_fmt(m['connections_off_over_ceiling'])}) | "
                f"{_fmt_pct(m['kept_fraction_off'])} | "
                f"{_fmt_signed(m['delta_on_minus_off'])} | "
                f"{_fmt(avg['connections_on_eeg_r'])} ({_fmt_pct(avg['kept_fraction_on'])}) |"
            )

        ablation_comps = [
            (k, c)
            for k, c in comparisons.items()
            if k.startswith("k64_ablation_")
        ]
        if ablation_comps:
            lines.extend(
                [
                    "",
                    "### Paired-Seed Ablation Deltas (`ablation − base`)",
                    "",
                    "| comparison | Δ no-dish r | Δ on r | Δ kept on | Δ off r | Δ kept off | on raw wins (A>B) | on kept wins (A>B) |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for _ckey, comp in ablation_comps:
                agg = comp["aggregate"]
                lines.append(
                    f"| `{comp['condition_a']}` vs `{comp['condition_b']}` | "
                    f"{_fmt_signed(agg['mean_delta_no_dish'])} | "
                    f"{_fmt_signed(agg['mean_delta_on_raw'])} | "
                    f"{_fmt_signed(agg['mean_delta_on_kept'])} | "
                    f"{_fmt_signed(agg['mean_delta_off_raw'])} | "
                    f"{_fmt_signed(agg['mean_delta_off_kept'])} | "
                    f"{agg['total_seed_wins_on_raw']}/{agg['total_seed_pairs']} | "
                    f"{agg['total_seed_wins_on_kept']}/{agg['total_seed_pairs']} |"
                )

    # Part 2: k=128 SNR & Electrode-Crowding Diagnostics
    part2_keys = [
        k for k, c in conditions.items() if c["meta"].get("group") == "k128_crowding"
    ]
    lines.extend(["", "## 4. Part 2: `k = 128` SNR & Electrode-Crowding Diagnostics", ""])
    if part2_keys:
        # Include k64_base rows as reference at the top of the table for direct comparison
        ref_and_p2 = [
            k for k in ("dinov3_vits16_k64_base", "dinov3_convnext_tiny_k64_base") if k in conditions
        ] + part2_keys
        lines.extend(
            [
                "| condition | encoder | k | layout (pads×frames) | amp | fire on / off (ratio) | no-dish r | on r | kept on | off r | kept off | Δ(on−off) | avg on r (kept) |",
                "| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for cond_key in ref_and_p2:
            cond = conditions[cond_key]
            meta = cond["meta"]
            m = cond["mean_across_subjects"]
            avg = cond["subject_average"]
            fr_on = cond["firing_rates"]["connections_on"]["train_mean"]
            fr_off = cond["firing_rates"]["connections_off"]["train_mean"]
            ratio = _safe_ratio(fr_on, fr_off) if fr_on is not None else None
            ratio_str = f"{ratio:.1f}x" if ratio is not None else "—"
            layout_str = f"{int(meta['n_sites'])}×{int(meta['n_frames'])}"
            lines.append(
                f"| `{cond_key}` | `{meta['encoder']}` | {int(meta['k'])} | `{layout_str}` | "
                f"{float(meta['pulse_amplitude']):.1f} | "
                f"{_fmt(fr_on, 3)} / {_fmt(fr_off, 3)} ({ratio_str}) | "
                f"{_fmt(m['no_dish_eeg_r'])} | {_fmt(m['connections_on_eeg_r'])} | "
                f"{_fmt_pct(m['kept_fraction_on'])} | {_fmt(m['connections_off_eeg_r'])} | "
                f"{_fmt_pct(m['kept_fraction_off'])} | {_fmt_signed(m['delta_on_minus_off'])} | "
                f"{_fmt(avg['connections_on_eeg_r'])} ({_fmt_pct(avg['kept_fraction_on'])}) |"
            )

        crowding_comps = [
            (k, c)
            for k, c in comparisons.items()
            if k.startswith("k128_") or k.startswith("k64_low_amp_")
        ]
        if crowding_comps:
            lines.extend(
                [
                    "",
                    "### Key `k = 128` SNR vs Crowding Causal Contrasts",
                    "",
                    "| contrast | A vs B | Δ no-dish r | Δ on r | Δ kept on | Δ off r | Δ kept off | on raw wins | on kept wins |",
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for _ckey, comp in crowding_comps:
                agg = comp["aggregate"]
                lines.append(
                    f"| {comp['label']} | `{comp['condition_a']}` vs `{comp['condition_b']}` | "
                    f"{_fmt_signed(agg['mean_delta_no_dish'])} | "
                    f"{_fmt_signed(agg['mean_delta_on_raw'])} | "
                    f"{_fmt_signed(agg['mean_delta_on_kept'])} | "
                    f"{_fmt_signed(agg['mean_delta_off_raw'])} | "
                    f"{_fmt_signed(agg['mean_delta_off_kept'])} | "
                    f"{agg['total_seed_wins_on_raw']}/{agg['total_seed_pairs']} | "
                    f"{agg['total_seed_wins_on_kept']}/{agg['total_seed_pairs']} |"
                )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main checkpointed experiment runner
# ---------------------------------------------------------------------------


def plan_diagnostic_conditions(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the ordered list of diagnostic condition specifications from config."""
    diag_cfg = config["round3a_diagnostics"]
    finalists = diag_cfg["finalists"]
    pads_8 = [int(p) for p in diag_cfg.get("pads_8", list(PADS_K64))]
    pads_16 = [int(p) for p in diag_cfg.get("pads_16", list(PADS_K128))]

    k64_cfg = diag_cfg["k64_mechanism"]
    k64_amp = float(k64_cfg.get("pulse_amplitude", 36.0))
    k64_encoders = [str(e) for e in k64_cfg.get("encoders", list(finalists.keys()))]

    k128_cfg = diag_cfg["k128_crowding"]
    vits_sweep = [float(a) for a in k128_cfg.get("vits_amp_sweep", [12.0, 20.0, 28.0, 36.0])]
    conv_sweep = [float(a) for a in k128_cfg.get("convnext_amp_sweep", [12.0, 36.0])]
    t8x16_amp = float(k128_cfg.get("temporal_8x16_amplitude", 36.0))
    low_amp_k64 = float(k128_cfg.get("low_amp_k64_amplitude", 12.0))
    t8x16_encoders = [
        str(e) for e in k128_cfg.get("temporal_8x16_encoders", list(finalists.keys()))
    ]
    low_amp_encoders = [
        str(e) for e in k128_cfg.get("low_amp_k64_encoders", list(finalists.keys()))
    ]

    specs: list[dict[str, Any]] = []

    # Part 1: k=64 mechanism ablations
    for enc_name in k64_encoders:
        fspec = finalists[enc_name]
        base_mode = str(fspec.get("k64_pulse_mode", "pca_minmax"))
        for ablation in ("base", "perm_pad", "perm_all64", "whitened"):
            specs.append(
                {
                    "condition_key": f"{enc_name}_k64_{ablation}",
                    "group": "k64_mechanism",
                    "encoder": enc_name,
                    "family": str(fspec["family"]),
                    "role": str(fspec.get("role", "")),
                    "ablation": ablation,
                    "base_pulse_mode": base_mode,
                    "k": 64,
                    "n_frames": 8,
                    "n_sites": 8,
                    "stim_pad_indices": list(pads_8),
                    "pulse_amplitude": k64_amp,
                }
            )

    # Part 2: k=128 SNR & electrode-crowding diagnostics
    for enc_name in t8x16_encoders:
        fspec = finalists[enc_name]
        specs.append(
            {
                "condition_key": f"{enc_name}_k128_8x16_amp{_amp_tag(t8x16_amp)}",
                "group": "k128_crowding",
                "encoder": enc_name,
                "family": str(fspec["family"]),
                "role": str(fspec.get("role", "")),
                "ablation": "k128_8x16_temporal",
                "base_pulse_mode": "pca_minmax",
                "k": 128,
                "n_frames": 16,
                "n_sites": 8,
                "stim_pad_indices": list(pads_8),
                "pulse_amplitude": t8x16_amp,
            }
        )

    amp_sweeps_by_enc: list[tuple[str, list[float]]] = []
    if "dinov3_vits16" in finalists:
        amp_sweeps_by_enc.append(("dinov3_vits16", vits_sweep))
    if "dinov3_convnext_tiny" in finalists:
        amp_sweeps_by_enc.append(("dinov3_convnext_tiny", conv_sweep))
    for enc_name, sweep in amp_sweeps_by_enc:
        fspec = finalists[enc_name]
        for amp in sweep:
            specs.append(
                {
                    "condition_key": f"{enc_name}_k128_16x8_amp{_amp_tag(amp)}",
                    "group": "k128_crowding",
                    "encoder": enc_name,
                    "family": str(fspec["family"]),
                    "role": str(fspec.get("role", "")),
                    "ablation": f"k128_16x8_amp{_amp_tag(amp)}",
                    "base_pulse_mode": "pca_minmax",
                    "k": 128,
                    "n_frames": 8,
                    "n_sites": 16,
                    "stim_pad_indices": list(pads_16),
                    "pulse_amplitude": float(amp),
                }
            )

    for enc_name in low_amp_encoders:
        fspec = finalists[enc_name]
        base_mode = str(fspec.get("k64_pulse_mode", "pca_minmax"))
        specs.append(
            {
                "condition_key": f"{enc_name}_k64_8x8_amp{_amp_tag(low_amp_k64)}",
                "group": "k128_crowding",
                "encoder": enc_name,
                "family": str(fspec["family"]),
                "role": str(fspec.get("role", "")),
                "ablation": f"k64_low_amp{_amp_tag(low_amp_k64)}",
                "base_pulse_mode": base_mode,
                "k": 64,
                "n_frames": 8,
                "n_sites": 8,
                "stim_pad_indices": list(pads_8),
                "pulse_amplitude": low_amp_k64,
            }
        )

    return specs


def run_round3a_diagnostics_experiment(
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
    round3a_spikes_dir: Path | None = None,
    device: str = "auto",
    on_checkpoint: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Execute checkpointed Round 3a diagnostic suite (Part 1 + Part 2)."""
    started = time.time()
    resolved_device = resolve_device(device)
    diag_cfg = config["round3a_diagnostics"]

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    spike_dir = results_dir / "round3a_diagnostics_spikes"
    ckpt_dir = results_dir / "round3a_diagnostics_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    progress_path = results_dir / "diagnostics_progress.md"
    summary_path = results_dir / "round3a_diagnostics.json"
    report_path = results_dir / "DIAGNOSTICS.md"

    alpha_grid = [float(a) for a in config["ridge"]["alpha_grid"]]
    default_alpha = float(config["ridge"]["alpha"])
    wiring_seeds = [int(v) for v in diag_cfg.get("wiring_seeds", [0, 1, 2])]
    noise_seeds = [int(v) for v in diag_cfg.get("noise_seeds", [11])]
    record_mode = str(diag_cfg.get("record_mode", "both"))
    reuse_cached = bool(diag_cfg.get("reuse_cached_spikes", True))
    save_new_spikes = bool(diag_cfg.get("save_new_spikes", False))
    if save_new_spikes:
        spike_dir.mkdir(parents=True, exist_ok=True)

    k64_cfg = diag_cfg["k64_mechanism"]
    pad_perm_seed = int(k64_cfg.get("pad_permutation_seed", 3101))
    all_perm_seed = int(k64_cfg.get("all_slot_permutation_seed", 3102))
    white_eps_rel = float(k64_cfg.get("whitening_eps_rel", 1e-6))
    white_sigma_cap = float(k64_cfg.get("whitening_max_sigma_cap", 2.5))
    pad_spread = float(config["dish"]["pad_spread"])
    a10_usd_per_sec = float(config.get("adapter", {}).get("a10_usd_per_sec", 0.000275))

    fit_idx_arr = np.asarray(fit_idx, dtype=np.int64)
    val_idx_arr = np.asarray(val_idx, dtype=np.int64)
    all_targets = _build_eeg_targets(loaded_subjects, train_windows, test_windows)

    planned_specs = plan_diagnostic_conditions(config)
    n_seed_pairs = len(wiring_seeds) * len(noise_seeds)
    # 1 pre-dish diagnostics unit + per condition (1 no_dish + 2 modes * n_seed_pairs)
    total_units = 1 + len(planned_specs) * (1 + 2 * n_seed_pairs)
    adapted_cb = _wrap_on_checkpoint(on_checkpoint)

    checkpoint_store = CheckpointStore(
        ckpt_dir,
        progress_path=progress_path,
        title="Round 3a Diagnostic Suite Progress",
        total_units=total_units,
        on_checkpoint=adapted_cb,
        metadata={
            "device": resolved_device,
            "n_conditions": len(planned_specs),
            "n_subjects": len(loaded_subjects),
            "n_seed_pairs": n_seed_pairs,
            "dish_batch_size": int(config["dish"]["batch_size"]),
            "reuse_cached_spikes": reuse_cached,
            "save_new_spikes": save_new_spikes,
        },
    )

    # Load raw cached spatial patch maps once per encoder
    raw_features: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    needed_encoders = sorted({str(spec["encoder"]) for spec in planned_specs})
    for enc_name in needed_encoders:
        raw_features[enc_name] = feature_loader(enc_name)

    # Build train-only k=64 and k=128 base representations + causal ablation pulses
    k64_bases: dict[str, dict[str, Any]] = {}
    k128_layouts: dict[str, dict[str, Any]] = {}
    pad_perm_tf = build_slot_permutation(
        mode="pad_only", n_frames=8, n_sites=8, seed=pad_perm_seed
    )
    all_perm_tf = build_slot_permutation(
        mode="all_slots", n_frames=8, n_sites=8, seed=all_perm_seed
    )
    whitening_transforms: dict[str, SpectrumWhiteningTransform] = {}

    for enc_name in needed_encoders:
        tr_raw, te_raw = raw_features[enc_name]
        fspec = diag_cfg["finalists"][enc_name]
        base_mode = str(fspec.get("k64_pulse_mode", "pca_minmax"))
        k64_bases[enc_name] = fit_k64_base_representation(
            enc_name,
            tr_raw,
            te_raw,
            pulse_mode=base_mode,
            config=config,
        )
        if any(s["encoder"] == enc_name and s["ablation"] == "whitened" for s in planned_specs):
            whitening_transforms[enc_name] = fit_spectrum_whitening(
                k64_bases[enc_name]["train_pre_minmax"],
                k64_bases[enc_name]["train_pulses"],
                n_frames=8,
                n_sites=8,
                scale_min=float(config["image_features"]["scale_min"]),
                scale_max=float(config["image_features"]["scale_max"]),
                eps_rel=white_eps_rel,
                max_sigma_cap=white_sigma_cap,
            )
        if any(s["encoder"] == enc_name and int(s["k"]) == 128 for s in planned_specs):
            k128_layouts[enc_name] = fit_k128_pulse_layouts(
                enc_name, tr_raw, te_raw, config=config
            )

    condition_pulses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    condition_metas: dict[str, dict[str, Any]] = {}

    for spec in planned_specs:
        ckey = str(spec["condition_key"])
        enc_name = str(spec["encoder"])
        ablation = str(spec["ablation"])
        k_val = int(spec["k"])
        n_frames = int(spec["n_frames"])
        n_sites = int(spec["n_sites"])

        if k_val == 64:
            base = k64_bases[enc_name]
            base_tr, base_te = base["train_pulses"], base["test_pulses"]
            if ablation == "base" or ablation.startswith("k64_low_amp"):
                tr_p, te_p = base_tr, base_te
                pmeta = dict(base["meta"])
            elif ablation == "perm_pad":
                tr_p = pad_perm_tf.transform(base_tr)
                te_p = pad_perm_tf.transform(base_te)
                pmeta = {
                    **base["meta"],
                    "transform_kind": f"{base['meta']['transform_kind']}+perm_pad",
                    "permutation_mode": "pad_only",
                    "permutation_seed": pad_perm_tf.seed,
                    "permutation": pad_perm_tf.permutation.tolist(),
                }
            elif ablation == "perm_all64":
                tr_p = all_perm_tf.transform(base_tr)
                te_p = all_perm_tf.transform(base_te)
                pmeta = {
                    **base["meta"],
                    "transform_kind": f"{base['meta']['transform_kind']}+perm_all64",
                    "permutation_mode": "all_slots",
                    "permutation_seed": all_perm_tf.seed,
                    "permutation": all_perm_tf.permutation.tolist(),
                }
            elif ablation == "whitened":
                wt = whitening_transforms[enc_name]
                tr_p = wt.transform(base["train_pre_minmax"])
                te_p = wt.transform(base["test_pre_minmax"])
                pmeta = {
                    **base["meta"],
                    "transform_kind": f"{base['meta']['transform_kind']}+zca_whitened",
                    "whitening_fit_split": wt.fit_split_,
                    "whitening_n_samples_fit": int(wt.n_samples_fit_),
                    "whitening_eps": float(wt.eps),
                    "whitening_target_mean": float(wt.target_mean),
                    "whitening_target_std": float(wt.target_std),
                }
            else:
                raise ValueError(f"Unknown k=64 ablation {ablation!r}")
        elif k_val == 128:
            layout_key = "8x16" if (n_frames == 16 and n_sites == 8) else "16x8"
            tr_p, te_p = k128_layouts[enc_name][layout_key]
            pmeta = {
                **k128_layouts[enc_name]["meta"],
                "n_frames": n_frames,
                "n_sites": n_sites,
                "layout": layout_key,
            }
        else:
            raise ValueError(f"Unsupported width k={k_val}")

        condition_pulses[ckey] = (tr_p, te_p)
        condition_metas[ckey] = {
            "condition_key": ckey,
            "group": str(spec["group"]),
            "encoder": enc_name,
            "family": str(spec["family"]),
            "role": str(spec["role"]),
            "ablation": ablation,
            "k": k_val,
            "n_frames": n_frames,
            "n_sites": n_sites,
            "stim_pad_indices": [int(p) for p in spec["stim_pad_indices"]],
            "pulse_amplitude": float(spec["pulse_amplitude"]),
            "pulse_transform": pmeta,
        }

    # --- STEP 1: Pre-dish representation & pulse diagnostics + pulse-transform audit ---
    predish_ckpt_key = "predish_diagnostics"
    cached_predish = checkpoint_store.load(predish_ckpt_key)
    if cached_predish is not None:
        raw_pca_spectra = cached_predish["raw_pca_spectra"]
        pulse_diagnostics = cached_predish["pulse_diagnostics"]
        pulse_audit = cached_predish["pulse_transform_audit"]
        if not checkpoint_store.is_recorded(predish_ckpt_key):
            checkpoint_store.mark_resumed(
                predish_ckpt_key,
                progress_summary=f"encoders={len(raw_pca_spectra)} conditions={len(pulse_diagnostics)}",
            )
    else:
        pulse_audit = audit_pulse_transforms(config)
        raw_pca_spectra = {
            enc_name: compute_raw_pca_spectrum(
                raw_features[enc_name][0],
                max_components=64,
                seed=int(config["seed"]),
            )
            for enc_name in needed_encoders
        }
        pulse_diagnostics = {}
        for spec in planned_specs:
            ckey = str(spec["condition_key"])
            tr_p, te_p = condition_pulses[ckey]
            pulse_diagnostics[ckey] = compute_pulse_diagnostics(
                tr_p,
                te_p,
                spec["stim_pad_indices"],
                pad_spread=pad_spread,
            )
        predish_payload = {
            "pulse_transform_audit": pulse_audit,
            "raw_pca_spectra": raw_pca_spectra,
            "pulse_diagnostics": pulse_diagnostics,
        }
        pr_summary_parts = []
        for enc_name in needed_encoders:
            base_key = f"{enc_name}_k64_base"
            if base_key in pulse_diagnostics:
                pr_val = pulse_diagnostics[base_key]["train"]["spectrum"]["participation_ratio"]
                t_r = pulse_diagnostics[base_key]["train"]["autocorrelation"]["temporal_lag1_corr"]
                pr_summary_parts.append(f"{enc_name}(PR={pr_val:.1f},lag1={t_r:+.2f})")
        checkpoint_store.save(
            predish_ckpt_key,
            predish_payload,
            progress_summary=" ".join(pr_summary_parts) or "predish_complete",
        )

    # Free raw 4D spatial patch maps now that pulses and spectra are computed
    raw_features.clear()

    # --- STEP 2: No-dish & dish simulation / scoring per condition ---
    no_dish_store: dict[str, dict[str, dict[str, float]]] = {}
    dish_store: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for spec in planned_specs:
        ckey = str(spec["condition_key"])
        tr_p, te_p = condition_pulses[ckey]
        meta = condition_metas[ckey]
        pads = meta["stim_pad_indices"]
        amp = float(meta["pulse_amplitude"])

        # 2a. No-dish Ridge score
        nd_ckpt_key = f"no_dish_{ckey}"
        cached_nd = checkpoint_store.load(nd_ckpt_key)
        if cached_nd is not None:
            no_dish_store[ckey] = cached_nd
            if not checkpoint_store.is_recorded(nd_ckpt_key):
                mean_r = float(np.mean([cached_nd[s]["eeg_r"] for s in loaded_subjects]))
                s_str = f"no_dish mean_r={mean_r:.4f} avg_r={cached_nd['average']['eeg_r']:.4f}"
                checkpoint_store.update_running_score(nd_ckpt_key, s_str)
                checkpoint_store.mark_resumed(nd_ckpt_key, progress_summary=s_str)
        else:
            tr_x = tr_p.reshape(len(tr_p), -1).astype(np.float32)
            te_x = te_p.reshape(len(te_p), -1).astype(np.float32)
            scored_nd = score_feature_matrix_targets(
                tr_x,
                te_x,
                all_targets,
                fit_idx_arr,
                val_idx_arr,
                alpha_grid,
                default_alpha=default_alpha,
                device=resolved_device,
            )
            mean_r = float(np.mean([scored_nd[s]["eeg_r"] for s in loaded_subjects]))
            s_str = f"no_dish mean_r={mean_r:.4f} avg_r={scored_nd['average']['eeg_r']:.4f}"
            checkpoint_store.update_running_score(nd_ckpt_key, s_str)
            checkpoint_store.save(nd_ckpt_key, scored_nd, progress_summary=s_str)
            no_dish_store[ckey] = scored_nd

        # 2b. Dish simulations (connections_on and connections_off)
        for recurrent, mode in RECURRENCE_MODES:
            rows: list[dict[str, Any]] = []
            for wiring in wiring_seeds:
                for noise_seed in noise_seeds:
                    ckpt_key = f"dish_{ckey}_{mode}_w{wiring}_n{noise_seed}"
                    cached = checkpoint_store.load(ckpt_key)
                    if cached is not None:
                        rows.append(cached)
                        if not checkpoint_store.is_recorded(ckpt_key):
                            mean_r = float(
                                np.mean([cached["targets"][s]["eeg_r"] for s in loaded_subjects])
                            )
                            s_str = (
                                f"fire={float(cached['train_firing_rate']):.3f} "
                                f"mean_r={mean_r:.4f} "
                                f"avg_r={float(cached['targets']['average']['eeg_r']):.4f}"
                            )
                            checkpoint_store.update_running_score(f"{ckey}_{mode}", s_str)
                            checkpoint_store.mark_resumed(ckpt_key, progress_summary=s_str)
                        continue

                    train_path, test_path, cache_source = resolve_diagnostic_spike_paths(
                        ckey,
                        mode,
                        wiring,
                        noise_seed,
                        spike_dir=spike_dir,
                        round1_spikes_dir=round1_spikes_dir,
                        round3a_spikes_dir=round3a_spikes_dir,
                        reuse_cached_spikes=reuse_cached,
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
                            pulse_amplitude=amp,
                            recurrent=recurrent,
                        )
                        train_binned, train_fire = simulate_dish_binned(
                            dcfg,
                            tr_p,
                            pads,
                            record_mode=record_mode,
                            device=resolved_device,
                        )
                        test_binned, test_fire = simulate_dish_binned(
                            dcfg,
                            te_p,
                            pads,
                            record_mode=record_mode,
                            device=resolved_device,
                        )
                        if save_new_spikes:
                            _atomic_save_npy(train_path, train_binned)
                            _atomic_save_npy(test_path, test_binned)
                        reused_spikes = False

                    tr_x = train_binned.reshape(train_binned.shape[0], -1).astype(np.float32)
                    te_x = test_binned.reshape(test_binned.shape[0], -1).astype(np.float32)
                    del train_binned, test_binned

                    scored = score_feature_matrix_targets(
                        tr_x,
                        te_x,
                        all_targets,
                        fit_idx_arr,
                        val_idx_arr,
                        alpha_grid,
                        default_alpha=default_alpha,
                        device=resolved_device,
                    )
                    del tr_x, te_x

                    record = {
                        "condition_key": ckey,
                        "recurrence_mode": mode,
                        "wiring_seed": int(wiring),
                        "noise_seed": int(noise_seed),
                        "pulse_amplitude": amp,
                        "train_firing_rate": float(train_fire),
                        "test_firing_rate": float(test_fire),
                        "reused_spikes": bool(reused_spikes),
                        "cache_source": cache_source if reused_spikes else (
                            "diagnostics_cache" if save_new_spikes else "in_memory"
                        ),
                        "targets": scored,
                    }
                    mean_r = float(np.mean([scored[s]["eeg_r"] for s in loaded_subjects]))
                    s_str = (
                        f"fire={train_fire:.3f} mean_r={mean_r:.4f} "
                        f"avg_r={float(scored['average']['eeg_r']):.4f}"
                    )
                    checkpoint_store.update_running_score(f"{ckey}_{mode}", s_str)
                    checkpoint_store.save(ckpt_key, record, progress_summary=s_str)
                    rows.append(record)

            dish_store[(ckey, mode)] = rows

    # --- STEP 3: Condition summaries & paired causal contrasts ---
    condition_summaries: dict[str, dict[str, Any]] = {}
    for spec in planned_specs:
        ckey = str(spec["condition_key"])
        condition_summaries[ckey] = summarize_condition(
            condition_metas[ckey],
            no_dish_store[ckey],
            dish_store[(ckey, "connections_on")],
            dish_store[(ckey, "connections_off")],
            loaded_subjects,
            ceilings_resolved,
        )

    comparisons: dict[str, dict[str, Any]] = {}

    # Part 1 ablation contrasts (ablation vs base)
    for enc_name in needed_encoders:
        base_key = f"{enc_name}_k64_base"
        if base_key not in condition_summaries:
            continue
        for ablation, label in (
            ("perm_pad", f"{enc_name} Pad-Only Perm vs Base"),
            ("perm_all64", f"{enc_name} Full 64-Slot Perm vs Base"),
            ("whitened", f"{enc_name} ZCA Whitened vs Base"),
        ):
            abl_key = f"{enc_name}_k64_{ablation}"
            if abl_key in condition_summaries:
                cname = f"k64_ablation_{enc_name}_{ablation}_vs_base"
                comparisons[cname] = build_paired_comparison(
                    name=cname,
                    label=label,
                    condition_a=abl_key,
                    condition_b=base_key,
                    conditions=condition_summaries,
                    loaded_subjects=loaded_subjects,
                )

    # Part 2 SNR & crowding contrasts
    for enc_name in needed_encoders:
        k128_8x16 = f"{enc_name}_k128_8x16_amp36"
        k128_16x8_12 = f"{enc_name}_k128_16x8_amp12"
        k128_16x8_36 = f"{enc_name}_k128_16x8_amp36"
        k64_base = f"{enc_name}_k64_base"
        k64_12 = f"{enc_name}_k64_8x8_amp12"

        if k128_8x16 in condition_summaries and k128_16x8_12 in condition_summaries:
            cname = f"k128_8x16_amp36_vs_16x8_amp12_{enc_name}"
            comparisons[cname] = build_paired_comparison(
                name=cname,
                label=f"{enc_name}: 8×16 @ 36 vs 16×8 @ 12 (SNR + Uncrowded)",
                condition_a=k128_8x16,
                condition_b=k128_16x8_12,
                conditions=condition_summaries,
                loaded_subjects=loaded_subjects,
            )
        if k128_8x16 in condition_summaries and k128_16x8_36 in condition_summaries:
            cname = f"k128_8x16_amp36_vs_16x8_amp36_{enc_name}"
            comparisons[cname] = build_paired_comparison(
                name=cname,
                label=f"{enc_name}: 8×16 @ 36 vs 16×8 @ 36 (Pure Spatial Crowding)",
                condition_a=k128_8x16,
                condition_b=k128_16x8_36,
                conditions=condition_summaries,
                loaded_subjects=loaded_subjects,
            )
        if k128_16x8_36 in condition_summaries and k128_16x8_12 in condition_summaries:
            cname = f"k128_16x8_amp36_vs_amp12_{enc_name}"
            comparisons[cname] = build_paired_comparison(
                name=cname,
                label=f"{enc_name}: 16×8 @ 36 vs 16×8 @ 12 (Pure Amplitude on 16 Pads)",
                condition_a=k128_16x8_36,
                condition_b=k128_16x8_12,
                conditions=condition_summaries,
                loaded_subjects=loaded_subjects,
            )
        if k64_12 in condition_summaries and k64_base in condition_summaries:
            cname = f"k64_low_amp12_vs_amp36_{enc_name}"
            comparisons[cname] = build_paired_comparison(
                name=cname,
                label=f"{enc_name}: k=64 (8×8) @ 12 vs @ 36 (Pure Low-Amp Drive)",
                condition_a=k64_12,
                condition_b=k64_base,
                conditions=condition_summaries,
                loaded_subjects=loaded_subjects,
            )

    elapsed = time.time() - started
    final_payload = {
        "experiment": "round3a_diagnostics",
        "status": "completed",
        "device": resolved_device,
        "window_ms": [
            float(config["eeg"]["window_start_ms"]),
            float(config["eeg"]["window_end_ms"]),
        ],
        "wiring_seeds": wiring_seeds,
        "noise_seeds": noise_seeds,
        "dish_batch_size": int(config["dish"]["batch_size"]),
        "record_mode": record_mode,
        "alpha_grid": alpha_grid,
        "loaded_subjects": list(loaded_subjects),
        "excluded_subjects": list(excluded_subjects),
        "ceilings": ceilings_resolved,
        "pulse_transform_audit": pulse_audit,
        "raw_pca_spectra": raw_pca_spectra,
        "pulse_diagnostics": pulse_diagnostics,
        "conditions": condition_summaries,
        "comparisons": comparisons,
        "completed_units": len(checkpoint_store._completed_keys),
        "total_units": total_units,
        "seconds": elapsed,
        "gpu_cost_usd": elapsed * a10_usd_per_sec,
    }
    atomic_write_json(summary_path, final_payload)
    atomic_write_text(report_path, render_diagnostics_markdown(final_payload))
    checkpoint_store.finish(
        extra_sections=[
            "## Round 3a Diagnostics Final Summary",
            "",
            f"- Conditions evaluated: `{len(condition_summaries)}`",
            f"- Artifacts: `{summary_path}` and `{report_path}`",
        ]
    )
    return final_payload
