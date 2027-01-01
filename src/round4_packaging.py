"""Round 4: Concentrated pulse packaging, crosstalk-aware pad assignment, and uncrowded 8x16 (k=128).

Builds directly on Round 3a 2x2 packaging control and Round 3a fast diagnostics:
  1. Crosstalk-aware / max-separation pad assignment (`CrosstalkAwarePadOrder`):
     Explains and improves upon the random `perm_pad` jump (ViT 0.2945 -> 0.3296, 30/30 wins)
     by computing the exact physical 256-neuron Gaussian receptive-field coupling cosine matrix
     on `PADS_8` and minimizing variance-weighted pairwise crosstalk over pad permutations
     (exact search over all S! permutations for S <= 8, deterministic greedy + 2-opt for S > 8).
  2. Concentrated 8x16 (k=128, 16 frames x 8 pads, amp=36) spatial packaging (`SitePulse8x16Transform`):
     Generalizes `SitePulseTransform` to 16 frames x 8 pads directly on existing cached 2x4
     (8 spatial sites) patch maps via 2 stacked 8-PC bands (16 shared per-site PCs total),
     while also supporting 4x4 (16 spatial sites x 8 PCs) maps if provided.
  3. Architecture-agnostic spectrum-shaped PCA packaging (`PCASpectrumTransform`) for both
     8x8 (k=64) and 8x16 (k=128):
     Fits train-only global PCA, preserves or shapes the singular-value spectrum (train-only
     exponent gamma, global scalar amplitude normalization with zero per-PC tail inflation),
     and spreads top PCs evenly across all frames via either orthonormal DCT-II temporal basis
     mixing (`mixing="dct"`, maximizing [0, 1] slot SNR & temporal coherence at exact PR) or
     cyclic frame staggering (`mixing="stagger"`, 1-PC-per-slot ablation).

All PCA fits, spectrum exponents, global scalers, min-max scalers, pad-ordering weights,
pulse diagnostics, and Ridge alpha selections are fit strictly on training / validation
photographs only — never on held-out test data.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy.fft import dct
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
    RECURRENCE_MODES,
    _atomic_save_npy,
    _build_eeg_targets,
    _fmt,
    _fmt_pct,
    _fmt_signed,
    _wrap_on_checkpoint,
    build_paired_comparison,
    fit_pca_pulse_transform,
    make_dish_config,
    simulate_dish_binned,
    summarize_condition,
)
from src.spatiotemporal import _as_sites, fit_site_pulse_transform
from src.stimulus import TrainOnlyMinMax, fit_minmax_on_training

PADS_8: tuple[int, ...] = PADS_K64
DIAGNOSTIC_PERM_PAD_SEED: int = 3101


# ---------------------------------------------------------------------------
# Physical pad geometry & crosstalk-aware max-separation pad assignment
# ---------------------------------------------------------------------------


def compute_pad_crosstalk_matrices(
    stim_pad_indices: Sequence[int],
    *,
    pad_spread: float = 0.18,
    grid_rows: int = 16,
    grid_cols: int = 16,
    n_pads_total: int = 64,
) -> dict[str, Any]:
    """Compute pad-center Gaussian overlap and exact 256-neuron receptive-field cosine overlap."""
    pads = [int(p) for p in stim_pad_indices]
    n = len(pads)
    if n < 2:
        raise ValueError(f"Need at least 2 stimulation pads, got {n}")
    pad_rows = int(round(np.sqrt(n_pads_total)))
    pad_cols = n_pads_total // pad_rows
    if pad_rows * pad_cols != int(n_pads_total):
        raise ValueError(f"n_pads_total={n_pads_total} must form a square pad grid")

    pad_positions_all = _grid_positions(pad_rows, pad_cols)
    if any(p < 0 or p >= int(n_pads_total) for p in pads):
        raise ValueError(f"stim_pad_indices must be in [0, {n_pads_total - 1}], got {pads}")
    pad_pos = pad_positions_all[np.asarray(pads, dtype=np.int64)]
    neuron_pos = _grid_positions(int(grid_rows), int(grid_cols))

    pad_dist = np.linalg.norm(pad_pos[:, None, :] - pad_pos[None, :, :], axis=-1)
    pad_overlap = np.exp(-(pad_dist**2) / (2.0 * float(pad_spread) ** 2))

    neuron_dist = np.linalg.norm(pad_pos[:, None, :] - neuron_pos[None, :, :], axis=-1)
    coupling = np.exp(-(neuron_dist**2) / (2.0 * float(pad_spread) ** 2))
    norms = np.linalg.norm(coupling, axis=1, keepdims=True)
    neuron_cos = (coupling @ coupling.T) / np.maximum(norms @ norms.T, 1e-12)
    neuron_cos = np.clip(neuron_cos, 0.0, 1.0)

    pad_overlap_off = pad_overlap.copy()
    neuron_cos_off = neuron_cos.copy()
    np.fill_diagonal(pad_overlap_off, 0.0)
    np.fill_diagonal(neuron_cos_off, 0.0)

    return {
        "stim_pad_indices": pads,
        "pad_spread": float(pad_spread),
        "pad_positions": pad_pos,
        "pad_dist": pad_dist,
        "pad_overlap": pad_overlap,
        "pad_overlap_off": pad_overlap_off,
        "neuron_coupling": coupling,
        "neuron_cos": neuron_cos,
        "neuron_cos_off": neuron_cos_off,
    }


def compute_pad_channel_weights(train_pulses: np.ndarray) -> np.ndarray:
    """Compute train-only normalized coherent energy weights per pad channel.

    For each pad channel p, forms its (n_frames, n_frames) sample covariance matrix
    Sigma_p on training pulses and uses its Frobenius norm ||Sigma_p||_F.
    This captures both marginal variance (for uncorrelated frames) and cross-frame
    temporal coherence (for correlated frames like site_pulse_transform / DCT).
    """
    arr = np.asarray(train_pulses, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D train_pulses (n, frames, sites), got {arr.shape}")
    n_samples, _n_frames, n_sites = arr.shape
    if n_samples < 2:
        raise ValueError(f"Expected at least 2 training samples, got {n_samples}")

    denom = float(max(n_samples - 1, 1))
    raw_weights = np.zeros(n_sites, dtype=np.float64)
    for p in range(n_sites):
        xp = arr[:, :, p]
        xc = xp - xp.mean(axis=0, keepdims=True)
        cov = (xc.T @ xc) / denom
        raw_weights[p] = float(np.linalg.norm(cov, ord="fro"))

    total = float(np.sum(raw_weights))
    if total <= 1e-15:
        return np.full(n_sites, 1.0 / float(n_sites), dtype=np.float64)
    return raw_weights / total


def evaluate_pad_permutation_crosstalk(
    permutation: Sequence[int],
    channel_weights: np.ndarray,
    crosstalk_info: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate weighted crosstalk and top-4 separation for a pad permutation.

    Convention: pad slot j receives original channel `permutation[j]`, i.e.
    `transformed = pulses[:, :, permutation]`.
    """
    perm = np.asarray(list(permutation), dtype=np.int64)
    w = np.asarray(channel_weights, dtype=np.float64)
    n_sites = len(perm)
    if w.shape != (n_sites,):
        raise ValueError(f"channel_weights shape {w.shape} != ({n_sites},)")
    w_sum = float(np.sum(w))
    w_norm = (w / w_sum) if w_sum > 1e-15 else np.full(n_sites, 1.0 / n_sites, dtype=np.float64)

    tri_i, tri_j = np.triu_indices(n_sites, k=1)
    pair_w = w_norm[perm[tri_i]] * w_norm[perm[tri_j]]
    neuron_cost = float(pair_w @ crosstalk_info["neuron_cos_off"][tri_i, tri_j])
    pad_cost = float(pair_w @ crosstalk_info["pad_overlap_off"][tri_i, tri_j])

    # Top-k channel separation diagnostics (ranked by descending channel weight, ties by index)
    ranked_channels = sorted(range(n_sites), key=lambda c: (-float(w_norm[c]), c))
    inv_perm = np.argsort(perm)
    k_top = min(4, n_sites)
    top_ch = ranked_channels[:k_top]
    top_slots = [int(inv_perm[c]) for c in top_ch]
    pads = crosstalk_info["stim_pad_indices"]
    top_pads = [int(pads[s]) for s in top_slots]

    top_pad_ovs = [
        float(crosstalk_info["pad_overlap_off"][top_slots[a], top_slots[b]])
        for a in range(k_top)
        for b in range(a + 1, k_top)
    ]
    top_neuron_cos = [
        float(crosstalk_info["neuron_cos_off"][top_slots[a], top_slots[b]])
        for a in range(k_top)
        for b in range(a + 1, k_top)
    ]

    return {
        "permutation": [int(v) for v in perm],
        "weighted_neuron_crosstalk": neuron_cost,
        "weighted_pad_overlap": pad_cost,
        "top_channels_ranked": [int(c) for c in top_ch],
        "top_channel_pad_slots": top_slots,
        "top_channel_pad_indices": top_pads,
        "top4_max_pad_overlap": max(top_pad_ovs) if top_pad_ovs else 0.0,
        "top4_sum_pad_overlap": float(sum(top_pad_ovs)),
        "top4_max_neuron_cos": max(top_neuron_cos) if top_neuron_cos else 0.0,
        "top4_sum_neuron_cos": float(sum(top_neuron_cos)),
    }


def _solve_crosstalk_permutation(
    channel_weights: np.ndarray,
    cost_matrix: np.ndarray,
) -> np.ndarray:
    """Find deterministic permutation `perm` (pad j <- channel perm[j]) minimizing pairwise crosstalk."""
    w = np.asarray(channel_weights, dtype=np.float64)
    m = np.asarray(cost_matrix, dtype=np.float64)
    n_sites = int(w.shape[0])
    if m.shape != (n_sites, n_sites):
        raise ValueError(f"cost_matrix shape {m.shape} != ({n_sites}, {n_sites})")
    m_off = m.copy()
    np.fill_diagonal(m_off, 0.0)

    tri_i, tri_j = np.triu_indices(n_sites, k=1)
    pair_m = m_off[tri_i, tri_j]

    if n_sites <= 8:
        perms = np.fromiter(
            itertools.chain.from_iterable(itertools.permutations(range(n_sites))),
            dtype=np.int64,
            count=math.factorial(n_sites) * n_sites,
        ).reshape(-1, n_sites)
        pair_w = w[perms[:, tri_i]] * w[perms[:, tri_j]]
        costs = pair_w @ pair_m
        # Deterministic lexicographic tie-breaking with 1e-12 tolerance:
        min_cost = float(np.min(costs))
        best_idx = int(np.flatnonzero(costs <= min_cost + 1e-12)[0])
        return perms[best_idx].copy()

    # Deterministic greedy max-separation + 2-opt refinement for n_sites > 8.
    ranked_channels = sorted(range(n_sites), key=lambda c: (-float(w[c]), c))
    row_sums = m_off.sum(axis=1)
    assigned_pad_to_ch = np.full(n_sites, -1, dtype=np.int64)
    used_pads: list[int] = []
    remaining_pads = list(range(n_sites))

    for ch in ranked_channels:
        if not used_pads:
            best_pad = min(remaining_pads, key=lambda p: (float(row_sums[p]), p))
        else:
            best_pad = min(
                remaining_pads,
                key=lambda p: (
                    float(sum(w[assigned_pad_to_ch[q]] * m_off[p, q] for q in used_pads)),
                    float(row_sums[p]),
                    p,
                ),
            )
        assigned_pad_to_ch[best_pad] = int(ch)
        used_pads.append(best_pad)
        remaining_pads.remove(best_pad)

    perm = assigned_pad_to_ch.copy()

    def _perm_cost(p_arr: np.ndarray) -> float:
        return float((w[p_arr[tri_i]] * w[p_arr[tri_j]]) @ pair_m)

    current_cost = _perm_cost(perm)
    improved = True
    while improved:
        improved = False
        best_swap: tuple[int, int] | None = None
        best_cost = current_cost
        for a in range(n_sites):
            for b in range(a + 1, n_sites):
                cand = perm.copy()
                cand[a], cand[b] = cand[b], cand[a]
                c_val = _perm_cost(cand)
                if c_val < best_cost - 1e-12:
                    best_cost = c_val
                    best_swap = (a, b)
        if best_swap is not None:
            a, b = best_swap
            perm[a], perm[b] = perm[b], perm[a]
            current_cost = best_cost
            improved = True

    return perm


@dataclass
class CrosstalkAwarePadOrder:
    """Deterministic train-only pad permutation minimizing physical neuron-coupling crosstalk."""

    stim_pad_indices: tuple[int, ...]
    permutation: np.ndarray  # pad slot j receives channel permutation[j]
    channel_weights: np.ndarray
    cost_metric: str
    default_metrics: dict[str, Any]
    optimized_metrics: dict[str, Any]
    n_samples_fit_: int
    fit_split_: str = "train"

    @property
    def n_sites(self) -> int:
        return int(self.permutation.shape[0])

    def transform(self, pulses: np.ndarray) -> np.ndarray:
        arr = np.asarray(pulses, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != self.n_sites:
            raise ValueError(
                f"Expected 3D pulses (n, frames, {self.n_sites}), got {arr.shape}"
            )
        return np.ascontiguousarray(arr[:, :, self.permutation]).astype(np.float32)

    def to_metadata(self) -> dict[str, Any]:
        def_cost = float(self.default_metrics["weighted_neuron_crosstalk"])
        opt_cost = float(self.optimized_metrics["weighted_neuron_crosstalk"])
        reduction = ((def_cost - opt_cost) / def_cost) if def_cost > 1e-15 else 0.0
        return {
            "fit_split": self.fit_split_,
            "n_samples_fit": int(self.n_samples_fit_),
            "cost_metric": self.cost_metric,
            "stim_pad_indices": list(self.stim_pad_indices),
            "permutation": [int(v) for v in self.permutation],
            "channel_weights": [float(v) for v in self.channel_weights],
            "default_weighted_neuron_crosstalk": def_cost,
            "optimized_weighted_neuron_crosstalk": opt_cost,
            "neuron_crosstalk_reduction_frac": float(reduction),
            "default_top4_max_pad_overlap": float(
                self.default_metrics["top4_max_pad_overlap"]
            ),
            "optimized_top4_max_pad_overlap": float(
                self.optimized_metrics["top4_max_pad_overlap"]
            ),
            "default_top4_sum_pad_overlap": float(
                self.default_metrics["top4_sum_pad_overlap"]
            ),
            "optimized_top4_sum_pad_overlap": float(
                self.optimized_metrics["top4_sum_pad_overlap"]
            ),
            "optimized_top4_pad_indices": list(
                self.optimized_metrics["top_channel_pad_indices"]
            ),
        }


def fit_crosstalk_aware_pad_order(
    train_pulses: np.ndarray,
    stim_pad_indices: Sequence[int],
    *,
    channel_weights: np.ndarray | None = None,
    pad_spread: float = 0.18,
    grid_rows: int = 16,
    grid_cols: int = 16,
    n_pads_total: int = 64,
    cost_metric: str = "neuron_cos",
) -> CrosstalkAwarePadOrder:
    """Fit a deterministic max-separation pad assignment strictly on training pulses."""
    arr = np.asarray(train_pulses, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D train_pulses (n, frames, sites), got {arr.shape}")
    pads = tuple(int(p) for p in stim_pad_indices)
    if len(pads) != int(arr.shape[2]):
        raise ValueError(
            f"stim_pad_indices length {len(pads)} != n_sites {arr.shape[2]}"
        )

    crosstalk_info = compute_pad_crosstalk_matrices(
        pads,
        pad_spread=pad_spread,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        n_pads_total=n_pads_total,
    )
    if channel_weights is None:
        w = compute_pad_channel_weights(arr)
    else:
        w_in = np.asarray(channel_weights, dtype=np.float64)
        if w_in.shape != (len(pads),):
            raise ValueError(f"channel_weights shape {w_in.shape} != ({len(pads)},)")
        if np.any(w_in < 0.0):
            raise ValueError("channel_weights must be non-negative")
        total = float(np.sum(w_in))
        w = (w_in / total) if total > 1e-15 else np.full(len(pads), 1.0 / len(pads))

    if cost_metric == "neuron_cos":
        cost_mat = crosstalk_info["neuron_cos_off"]
    elif cost_metric == "pad_overlap":
        cost_mat = crosstalk_info["pad_overlap_off"]
    else:
        raise ValueError(
            f"Unknown cost_metric {cost_metric!r}; expected 'neuron_cos' or 'pad_overlap'"
        )

    opt_perm = _solve_crosstalk_permutation(w, cost_mat)
    default_perm = np.arange(len(pads), dtype=np.int64)
    default_metrics = evaluate_pad_permutation_crosstalk(default_perm, w, crosstalk_info)
    opt_metrics = evaluate_pad_permutation_crosstalk(opt_perm, w, crosstalk_info)

    return CrosstalkAwarePadOrder(
        stim_pad_indices=pads,
        permutation=opt_perm,
        channel_weights=w,
        cost_metric=cost_metric,
        default_metrics=default_metrics,
        optimized_metrics=opt_metrics,
        n_samples_fit_=int(arr.shape[0]),
        fit_split_="train",
    )


def audit_pads8_perm_pad_mechanism(
    stim_pad_indices: Sequence[int] = PADS_8,
    *,
    pad_spread: float = 0.18,
    perm_pad_seed: int = DIAGNOSTIC_PERM_PAD_SEED,
) -> dict[str, Any]:
    """Programmatically document why Round 3a's `perm_pad` (seed 3101) jumped ViT +0.0352 (30/30 wins)."""
    pads = [int(p) for p in stim_pad_indices]
    info = compute_pad_crosstalk_matrices(pads, pad_spread=pad_spread)
    # Canonical decaying top-8 PC weight profile (1 / (k + 1)) for geometry comparison
    canonical_w = np.array([1.0 / float(i + 1) for i in range(len(pads))], dtype=np.float64)
    canonical_w /= canonical_w.sum()

    default_perm = np.arange(len(pads), dtype=np.int64)
    rng = np.random.default_rng(int(perm_pad_seed))
    seed_perm = rng.permutation(len(pads)).astype(np.int64)
    if np.array_equal(seed_perm, default_perm):
        seed_perm = np.roll(seed_perm, 1)
    opt_perm = _solve_crosstalk_permutation(canonical_w, info["neuron_cos_off"])

    m_def = evaluate_pad_permutation_crosstalk(default_perm, canonical_w, info)
    m_seed = evaluate_pad_permutation_crosstalk(seed_perm, canonical_w, info)
    m_opt = evaluate_pad_permutation_crosstalk(opt_perm, canonical_w, info)

    high_overlap_pairs = []
    n = len(pads)
    for i in range(n):
        for j in range(i + 1, n):
            ov = float(info["pad_overlap_off"][i, j])
            nc = float(info["neuron_cos_off"][i, j])
            if ov >= 0.20:
                high_overlap_pairs.append(
                    {
                        "slot_a": i,
                        "slot_b": j,
                        "pad_a": pads[i],
                        "pad_b": pads[j],
                        "distance": float(info["pad_dist"][i, j]),
                        "pad_overlap": ov,
                        "neuron_cos": nc,
                    }
                )

    return {
        "stim_pad_indices": pads,
        "pad_spread": float(pad_spread),
        "perm_pad_seed": int(perm_pad_seed),
        "high_overlap_pad_pairs": high_overlap_pairs,
        "default": m_def,
        "perm_pad_seed_3101": m_seed,
        "crosstalk_opt": m_opt,
        "summary": (
            f"On PADS_8={pads}, default order places all top-4 PCs in the top half "
            f"(pads {m_def['top_channel_pad_indices']}), pairing PC0 & PC3 on directly adjacent pads "
            f"(9, 17; overlap={m_def['top4_max_pad_overlap']:.3f}, neuron_cos={m_def['top4_max_neuron_cos']:.3f}) "
            f"and PC1 & PC2 on near-adjacent pads (12, 14; overlap=0.284). "
            f"Round 3a's random perm_pad (seed={perm_pad_seed}) reduced top-4 max overlap to "
            f"{m_seed['top4_max_pad_overlap']:.3f} (sum {m_def['top4_sum_pad_overlap']:.3f} -> {m_seed['top4_sum_pad_overlap']:.3f}). "
            f"Deterministic crosstalk_opt places the top-4 channels on the 4 maximally separated outer "
            f"corners {m_opt['top_channel_pad_indices']} with max overlap {m_opt['top4_max_pad_overlap']:.4f} "
            f"(sum {m_opt['top4_sum_pad_overlap']:.4f})."
        ),
    }


# ---------------------------------------------------------------------------
# Concentrated 8x16 (k=128) spatial packaging: SitePulse8x16Transform
# ---------------------------------------------------------------------------


@dataclass
class SitePulse8x16Transform:
    """Generalization of SitePulseTransform to (n_frames, n_pads) with stacked per-site PC bands.

    Supports both:
      - Cached 2x4 (8 spatial sites) maps -> 16 frames x 8 pads via 2 bands of 8 PCs (16 shared per-site PCs)
      - 4x4 (16 spatial sites) maps -> 16 frames x 8 pads via 1 band of 8 PCs
      - 2x4 (8 spatial sites) maps -> 8 frames x 8 pads via 1 band of 8 PCs (identical to SitePulseTransform)
    """

    pca: PCA
    scaler: TrainOnlyMinMax
    n_spatial_sites: int
    n_frames: int
    n_pads: int
    n_bands: int
    n_pcs: int
    n_samples_fit_: int
    fit_split_: str = "train"

    def transform(self, maps: np.ndarray) -> np.ndarray:
        sites = _as_sites(maps, self.n_spatial_sites)
        n_images = int(sites.shape[0])
        reduced = self.pca.transform(
            sites.reshape(n_images * self.n_spatial_sites, -1)
        )
        # (N, n_spatial_sites, n_bands, n_pads) -> (N, n_bands, n_spatial_sites, n_pads) -> (N, n_frames, n_pads)
        banded = (
            reduced.reshape(n_images, self.n_spatial_sites, self.n_bands, self.n_pads)
            .transpose(0, 2, 1, 3)
            .reshape(n_images, self.n_frames, self.n_pads)
        )
        flat = banded.reshape(n_images, self.n_frames * self.n_pads)
        scaled = self.scaler.transform(flat)
        return scaled.reshape(n_images, self.n_frames, self.n_pads).astype(np.float32)


def fit_site_pulse_8x16_transform(
    train_maps: np.ndarray,
    *,
    n_frames: int = 16,
    n_pads: int = 8,
    scale_min: float = 0.0,
    scale_max: float = 1.0,
    seed: int = 0,
) -> SitePulse8x16Transform:
    """Fit train-only concentrated spatial pulse packaging for (n_frames, n_pads)."""
    arr = np.asarray(train_maps, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(
            f"Expected 4D patch maps (n, rows, cols, dim), got {arr.shape}"
        )
    n_images, rows, cols, dim = (int(v) for v in arr.shape)
    n_spatial_sites = rows * cols
    frames_int = int(n_frames)
    pads_int = int(n_pads)
    if frames_int <= 0 or pads_int <= 0:
        raise ValueError(f"n_frames and n_pads must be positive, got ({frames_int}, {pads_int})")
    if frames_int % n_spatial_sites != 0:
        raise ValueError(
            f"n_frames ({frames_int}) must be a multiple of spatial sites ({n_spatial_sites} from {rows}x{cols})"
        )
    n_bands = frames_int // n_spatial_sites
    n_pcs = n_bands * pads_int
    max_pcs = min(n_images * n_spatial_sites, dim)
    if n_pcs > max_pcs:
        raise ValueError(f"Requested {n_pcs} per-site PCs exceeds available dim {max_pcs}")

    sites = arr.reshape(n_images, n_spatial_sites, dim)
    pca = PCA(n_components=n_pcs, random_state=int(seed))
    reduced = pca.fit_transform(sites.reshape(n_images * n_spatial_sites, dim))
    banded = (
        reduced.reshape(n_images, n_spatial_sites, n_bands, pads_int)
        .transpose(0, 2, 1, 3)
        .reshape(n_images, frames_int, pads_int)
    )
    scaler = fit_minmax_on_training(
        banded.reshape(n_images, frames_int * pads_int),
        float(scale_min),
        float(scale_max),
    )
    return SitePulse8x16Transform(
        pca=pca,
        scaler=scaler,
        n_spatial_sites=n_spatial_sites,
        n_frames=frames_int,
        n_pads=pads_int,
        n_bands=n_bands,
        n_pcs=n_pcs,
        n_samples_fit_=n_images,
        fit_split_="train",
    )


# ---------------------------------------------------------------------------
# Architecture-agnostic spectrum-shaped PCA packaging: PCASpectrumTransform
# ---------------------------------------------------------------------------


def _participation_ratio(eigvals: np.ndarray) -> float:
    ev = np.maximum(np.asarray(eigvals, dtype=np.float64), 0.0)
    total = float(np.sum(ev))
    denom = float(np.sum(ev * ev))
    if total <= 0.0 or denom <= 0.0:
        return 0.0
    return float((total * total) / denom)


def solve_spectrum_gamma_for_target_pr(
    explained_variance: np.ndarray,
    target_pr: float,
    *,
    max_gamma: float = 1.0,
    min_gamma: float = 0.0,
    n_bisect: int = 48,
) -> float:
    """Deterministically solve gamma in [min_gamma, max_gamma] so PR(eig^gamma) ~= target_pr.

    Because PR(eig^gamma) is monotonically non-increasing in gamma for non-negative eigenvalues:
      - If raw PR at max_gamma is ALREADY >= target_pr (e.g., ViT raw PR ~= 15.1 >= 15.0),
        returns max_gamma (1.0) to preserve the exact natural singular-value spectrum.
      - If raw PR at max_gamma < target_pr (e.g., ConvNeXt raw PR ~= 3.5 < 15.0),
        smoothly reduces gamma < 1.0 so top PCs remain concentrated without starving PCs 8..k-1.
    """
    ev = np.maximum(np.asarray(explained_variance, dtype=np.float64), 1e-15)
    if ev.size < 2:
        return float(max_gamma)
    tgt = float(target_pr)
    hi = float(max_gamma)
    lo = float(min_gamma)
    pr_hi = _participation_ratio(ev**hi)
    if pr_hi >= tgt:
        return hi
    pr_lo = _participation_ratio(ev**lo)
    if pr_lo <= tgt:
        return lo
    for _ in range(int(n_bisect)):
        mid = 0.5 * (lo + hi)
        if _participation_ratio(ev**mid) > tgt:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def _orthonormal_dct_basis(n_frames: int) -> np.ndarray:
    """Return orthonormal (n_frames, n_frames) DCT-II basis whose row 0 is constant 1/sqrt(n_frames)."""
    basis = dct(np.eye(int(n_frames), dtype=np.float64), type=2, norm="ortho", axis=0)
    return np.ascontiguousarray(basis, dtype=np.float64)


@dataclass
class PCASpectrumTransform:
    """Architecture-agnostic spectrum-shaped global PCA pulse packaging (strictly train-only).

    Preserves or shapes the natural PCA singular-value spectrum with a single global
    amplitude scalar (zero per-PC inflation of noisy tail PCs), and spreads top PCs evenly
    across all frames via either:
      - `mixing="dct"`: orthonormal DCT-II temporal basis per pad (exact orthogonal rotation
        preserving k-dim linear subspace, PR, and no-dish Ridge r while maximizing [0, 1] slot
        SNR and cross-frame temporal autocorrelation on top PCs).
      - `mixing="stagger"`: 1-PC-per-slot cyclic frame staggering (one top PC per frame, no
        temporal mixing; clean mechanism ablation).
    """

    pca: PCA
    pc_stds_: np.ndarray
    spectrum_weights_: np.ndarray
    gamma_: float
    raw_pr_: float
    shaped_pr_: float
    global_scale_: float
    center_: float
    scale_min: float
    scale_max: float
    n_frames: int
    n_sites: int
    mixing: str
    clip_quantile: float
    half_range: float
    n_samples_fit_: int
    fit_split_: str = "train"
    dct_basis_: np.ndarray | None = None

    @property
    def k(self) -> int:
        return int(self.n_frames * self.n_sites)

    def _pack_shaped(self, z_shaped: np.ndarray) -> np.ndarray:
        n = int(z_shaped.shape[0])
        if self.mixing == "dct":
            assert self.dct_basis_ is not None
            # Band b = r // n_sites, pad p = r % n_sites -> bands shape (N, n_frames, n_sites)
            bands = z_shaped.reshape(n, self.n_frames, self.n_sites)
            return np.einsum("nbs,bf->nfs", bands, self.dct_basis_)
        if self.mixing == "stagger":
            grid = np.empty((n, self.n_frames, self.n_sites), dtype=np.float64)
            step = max(1, self.n_frames // self.n_sites)
            for r in range(self.k):
                band = r // self.n_sites
                pad = r % self.n_sites
                frame = (pad * step + band) % self.n_frames
                grid[:, frame, pad] = z_shaped[:, r]
            return grid
        raise ValueError(f"Unknown mixing mode {self.mixing!r}")

    def transform(self, features: np.ndarray) -> np.ndarray:
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1)
        if arr.ndim != 2:
            raise ValueError(f"Expected >=2D feature array, got {features.shape}")
        z = self.pca.transform(arr).astype(np.float64)
        z_shaped = (z / self.pc_stds_) * self.spectrum_weights_
        grid = self._pack_shaped(z_shaped)
        scaled = self.center_ + self.global_scale_ * grid
        return np.clip(scaled, self.scale_min, self.scale_max).astype(np.float32)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "transform_kind": f"pca_spectrum_{self.mixing}",
            "mixing": self.mixing,
            "k": self.k,
            "n_frames": int(self.n_frames),
            "n_sites": int(self.n_sites),
            "gamma": float(self.gamma_),
            "raw_pr": float(self.raw_pr_),
            "shaped_pr": float(self.shaped_pr_),
            "global_scale": float(self.global_scale_),
            "clip_quantile": float(self.clip_quantile),
            "half_range": float(self.half_range),
            "n_samples_fit": int(self.n_samples_fit_),
            "fit_split": self.fit_split_,
        }


def fit_pca_spectrum_transform(
    train_features: np.ndarray,
    *,
    n_frames: int,
    n_sites: int,
    mixing: str = "dct",
    spectrum_gamma: float | None = None,
    target_pr: float | None = None,
    clip_quantile: float = 0.995,
    half_range: float = 0.45,
    scale_min: float = 0.0,
    scale_max: float = 1.0,
    seed: int = 0,
) -> PCASpectrumTransform:
    """Fit train-only spectrum-shaped global PCA pulse packaging."""
    frames_int = int(n_frames)
    sites_int = int(n_sites)
    k = frames_int * sites_int
    if mixing not in {"dct", "stagger"}:
        raise ValueError(f"Unknown mixing {mixing!r}; expected 'dct' or 'stagger'")

    arr = np.asarray(train_features, dtype=np.float32)
    if arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected >=2D train_features, got {train_features.shape}")
    max_dim = min(int(arr.shape[0]), int(arr.shape[1]))
    if k > max_dim:
        raise ValueError(f"Requested PCA width k={k} exceeds available dim {max_dim}")

    pca = PCA(n_components=k, random_state=int(seed))
    z_train = pca.fit_transform(arr).astype(np.float64)
    ev = np.maximum(np.asarray(pca.explained_variance_, dtype=np.float64), 1e-15)
    raw_pr = _participation_ratio(ev)

    if spectrum_gamma is not None:
        gamma = float(spectrum_gamma)
        if gamma < 0.0:
            raise ValueError(f"spectrum_gamma must be non-negative, got {gamma}")
    elif target_pr is not None:
        gamma = solve_spectrum_gamma_for_target_pr(ev, float(target_pr), max_gamma=1.0)
    else:
        gamma = 1.0

    pc_stds = np.maximum(z_train.std(axis=0, ddof=0), 1e-8)
    spectrum_weights = (pc_stds / pc_stds[0]) ** gamma
    shaped_ev = (spectrum_weights**2)
    shaped_pr = _participation_ratio(shaped_ev)

    dct_basis = _orthonormal_dct_basis(frames_int) if mixing == "dct" else None
    center = 0.5 * (float(scale_min) + float(scale_max))
    span_half = 0.5 * (float(scale_max) - float(scale_min))
    eff_half_range = min(float(half_range), span_half)

    # Compute train grid to fit the single global amplitude scalar (strictly train-only).
    z_shaped = (z_train / pc_stds) * spectrum_weights
    temp_obj = PCASpectrumTransform(
        pca=pca,
        pc_stds_=pc_stds,
        spectrum_weights_=spectrum_weights,
        gamma_=gamma,
        raw_pr_=raw_pr,
        shaped_pr_=shaped_pr,
        global_scale_=1.0,
        center_=center,
        scale_min=float(scale_min),
        scale_max=float(scale_max),
        n_frames=frames_int,
        n_sites=sites_int,
        mixing=mixing,
        clip_quantile=float(clip_quantile),
        half_range=eff_half_range,
        n_samples_fit_=int(arr.shape[0]),
        fit_split_="train",
        dct_basis_=dct_basis,
    )
    train_grid = temp_obj._pack_shaped(z_shaped)
    max_slot_q = float(np.quantile(np.abs(train_grid), float(clip_quantile), axis=0).max())
    temp_obj.global_scale_ = float(eff_half_range / max(max_slot_q, 1e-8))
    return temp_obj


# ---------------------------------------------------------------------------
# Pre-dish pulse diagnostics (PR, top-8 var, lag-1 autocorr, clipping, crosstalk)
# ---------------------------------------------------------------------------


def _safe_corr_matrix(matrix_2d: np.ndarray) -> np.ndarray:
    x = np.asarray(matrix_2d, dtype=np.float64)
    xc = x - x.mean(axis=0, keepdims=True)
    norms = np.sqrt(np.sum(xc * xc, axis=0))
    valid = norms > 1e-12
    z = np.zeros_like(xc)
    z[:, valid] = xc[:, valid] / norms[valid]
    corr = np.clip(z.T @ z, -1.0, 1.0)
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

    # 1. Exact covariance eigenvalue spectrum & participation ratio
    xc = flat - flat.mean(axis=0, keepdims=True)
    denom = float(max(n - 1, 1))
    gram = (xc.T @ xc) / denom if k <= n else (xc @ xc.T) / denom
    ev = np.maximum(np.linalg.eigvalsh(gram)[::-1], 0.0)
    total_var = float(np.sum(ev))
    evr = (ev / total_var) if total_var > 0.0 else np.zeros_like(ev)
    cum = np.cumsum(evr)
    s_max = float(np.sqrt(ev[0])) if ev.size else 0.0
    tol = max(n, k) * np.finfo(np.float64).eps * s_max
    mat_rank = int(np.sum(np.sqrt(ev) > tol))

    def _share(m: int) -> float:
        return float(cum[min(m, cum.size) - 1]) if cum.size else 0.0

    # 2. Marginal & clipping stats
    slot_stds = flat.std(axis=0)
    slot_vars = flat.var(axis=0).reshape(n_frames, n_sites)
    at_zero = flat <= 1e-6
    at_one = flat >= (1.0 - 1e-6)
    clipped = at_zero | at_one
    extreme = (flat < 0.05) | (flat > 0.95)
    min_slot_std = float(np.min(slot_stds))
    max_slot_std = float(np.max(slot_stds))
    frame_mean_var = [float(v) for v in slot_vars.mean(axis=1)]
    pad_mean_var = [float(v) for v in slot_vars.mean(axis=0)]

    # 3. Temporal & physical-coupling-weighted spatial autocorrelation
    corr = _safe_corr_matrix(flat)
    corr_4d = corr.reshape(n_frames, n_sites, n_frames, n_sites)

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
    spat_all_vals = [
        float(corr_4d[f, s1, f, s2])
        for f in range(n_frames)
        for s1 in range(n_sites)
        for s2 in range(s1 + 1, n_sites)
    ]

    xtalk_info = compute_pad_crosstalk_matrices(stim_pad_indices, pad_spread=pad_spread)
    pad_coupling = xtalk_info["pad_overlap"]
    w_num = 0.0
    w_den = 0.0
    for f in range(n_frames):
        for s1 in range(n_sites):
            for s2 in range(s1 + 1, n_sites):
                w_val = float(pad_coupling[s1, s2])
                w_num += w_val * float(corr_4d[f, s1, f, s2])
                w_den += w_val
    coupling_weighted_corr = float(w_num / w_den) if w_den > 0.0 else 0.0

    # 4. Physical pad crosstalk of the delivered pulse layout
    ch_weights = compute_pad_channel_weights(arr)
    xtalk_metrics = evaluate_pad_permutation_crosstalk(
        np.arange(n_sites, dtype=np.int64), ch_weights, xtalk_info
    )

    return {
        "shape": [n, n_frames, n_sites],
        "k": k,
        "participation_ratio": _participation_ratio(ev),
        "matrix_rank": mat_rank,
        "top1_var_share": _share(1),
        "top4_var_share": _share(4),
        "top8_var_share": _share(8),
        "top16_var_share": _share(16),
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "slot_std_min": min_slot_std,
        "slot_std_max": max_slot_std,
        "slot_std_max_over_min": (
            float(max_slot_std / min_slot_std) if min_slot_std > 1e-12 else None
        ),
        "frac_at_zero": float(at_zero.mean()),
        "frac_at_one": float(at_one.mean()),
        "frac_clipped": float(clipped.mean()),
        "frac_extreme_005": float(extreme.mean()),
        "temporal_lag1_corr": float(np.mean(lag1_vals)) if lag1_vals else 0.0,
        "temporal_all_pairs_corr": float(np.mean(temp_all_vals)) if temp_all_vals else 0.0,
        "spatial_all_pairs_corr": float(np.mean(spat_all_vals)) if spat_all_vals else 0.0,
        "spatial_coupling_weighted_corr": coupling_weighted_corr,
        "frame_mean_var": frame_mean_var,
        "pad_mean_var": pad_mean_var,
        "frame0_over_last_frame_var": (
            float(frame_mean_var[0] / frame_mean_var[-1])
            if frame_mean_var[-1] > 1e-12
            else None
        ),
        "weighted_neuron_crosstalk": float(xtalk_metrics["weighted_neuron_crosstalk"]),
        "weighted_pad_overlap": float(xtalk_metrics["weighted_pad_overlap"]),
        "top4_max_pad_overlap": float(xtalk_metrics["top4_max_pad_overlap"]),
        "top4_pad_indices": list(xtalk_metrics["top_channel_pad_indices"]),
    }


def compute_round4_pulse_diagnostics(
    train_pulses: np.ndarray,
    test_pulses: np.ndarray,
    stim_pad_indices: Sequence[int],
    *,
    pad_spread: float = 0.18,
) -> dict[str, Any]:
    """Compute pre-dish pulse diagnostics (PR, top-8 var, lag-1 autocorr, clipping, crosstalk)."""
    return {
        "train": _single_split_pulse_diagnostics(
            train_pulses, stim_pad_indices, pad_spread=pad_spread
        ),
        "test": _single_split_pulse_diagnostics(
            test_pulses, stim_pad_indices, pad_spread=pad_spread
        ),
    }


# ---------------------------------------------------------------------------
# Unified Round 4 condition pulse builder (strictly train-only)
# ---------------------------------------------------------------------------


def build_round4_condition_pulses(
    spec: dict[str, Any],
    train_raw: np.ndarray,
    test_raw: np.ndarray,
    *,
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build (train_pulses, test_pulses, transform_meta) strictly fit on training photos."""
    packaging = str(spec["packaging"])
    n_frames = int(spec["n_frames"])
    n_sites = int(spec["n_sites"])
    k = n_frames * n_sites
    pad_order = str(spec.get("pad_order", "default"))
    stim_pads = [int(p) for p in spec["stim_pad_indices"]]
    scale_min = float(config["image_features"]["scale_min"])
    scale_max = float(config["image_features"]["scale_max"])
    seed = int(config["seed"])
    pad_spread = float(config["dish"]["pad_spread"])
    grid_rows = int(config["dish"]["grid_rows"])
    grid_cols = int(config["dish"]["grid_cols"])
    n_pads_total = int(config["dish"]["n_pads"])

    if packaging == "site_pulse_transform":
        if n_frames == int(config["stimulus"]["n_frames"]) and n_sites == int(
            config["stimulus"]["n_sites"]
        ):
            tfm = fit_site_pulse_transform(train_raw, config)
            train_p = tfm.transform(train_raw)
            test_p = tfm.transform(test_raw)
            tmeta: dict[str, Any] = {
                "transform_kind": "site_pulse_transform",
                "k": k,
                "n_frames": int(tfm.n_frames),
                "n_sites": int(tfm.n_sites),
                "n_samples_fit": int(tfm.n_samples_fit_),
                "fit_split": str(tfm.fit_split_),
            }
        else:
            tfm = fit_site_pulse_8x16_transform(
                train_raw,
                n_frames=n_frames,
                n_pads=n_sites,
                scale_min=scale_min,
                scale_max=scale_max,
                seed=seed,
            )
            train_p = tfm.transform(train_raw)
            test_p = tfm.transform(test_raw)
            tmeta = {
                "transform_kind": "site_pulse_8x16",
                "k": k,
                "n_frames": int(tfm.n_frames),
                "n_sites": int(tfm.n_pads),
                "n_spatial_sites": int(tfm.n_spatial_sites),
                "n_bands": int(tfm.n_bands),
                "n_pcs": int(tfm.n_pcs),
                "n_samples_fit": int(tfm.n_samples_fit_),
                "fit_split": str(tfm.fit_split_),
            }
    elif packaging == "site_pulse_8x16":
        tfm = fit_site_pulse_8x16_transform(
            train_raw,
            n_frames=n_frames,
            n_pads=n_sites,
            scale_min=scale_min,
            scale_max=scale_max,
            seed=seed,
        )
        train_p = tfm.transform(train_raw)
        test_p = tfm.transform(test_raw)
        tmeta = {
            "transform_kind": "site_pulse_8x16",
            "k": k,
            "n_frames": int(tfm.n_frames),
            "n_sites": int(tfm.n_pads),
            "n_spatial_sites": int(tfm.n_spatial_sites),
            "n_bands": int(tfm.n_bands),
            "n_pcs": int(tfm.n_pcs),
            "n_samples_fit": int(tfm.n_samples_fit_),
            "fit_split": str(tfm.fit_split_),
        }
    elif packaging == "pca_minmax":
        train_p, test_p, tfm = fit_pca_pulse_transform(
            train_raw,
            test_raw,
            k=k,
            n_frames=n_frames,
            n_sites=n_sites,
            scale_min=scale_min,
            scale_max=scale_max,
            seed=seed,
        )
        tmeta = {
            "transform_kind": "pca_minmax",
            "k": k,
            "n_frames": n_frames,
            "n_sites": n_sites,
            "n_samples_fit": int(tfm.n_samples_fit_),
            "fit_split": str(tfm.fit_split_),
        }
    elif packaging in {"pca_spectrum", "pca_spectrum_dct", "pca_spectrum_stagger"}:
        default_mixing = "stagger" if packaging == "pca_spectrum_stagger" else "dct"
        mixing = str(spec.get("mixing", default_mixing))
        raw_gamma = spec.get("spectrum_gamma")
        raw_target_pr = spec.get("target_pr")
        tfm = fit_pca_spectrum_transform(
            train_raw,
            n_frames=n_frames,
            n_sites=n_sites,
            mixing=mixing,
            spectrum_gamma=None if raw_gamma is None else float(raw_gamma),
            target_pr=None if raw_target_pr is None else float(raw_target_pr),
            clip_quantile=float(spec.get("clip_quantile", 0.995)),
            half_range=float(spec.get("half_range", 0.45)),
            scale_min=scale_min,
            scale_max=scale_max,
            seed=seed,
        )
        train_p = tfm.transform(train_raw)
        test_p = tfm.transform(test_raw)
        tmeta = tfm.to_metadata()
    else:
        raise ValueError(f"Unknown Round 4 packaging mode {packaging!r}")

    if pad_order == "default":
        tmeta["pad_order"] = "default"
        tmeta["pad_assignment"] = None
    elif pad_order == "crosstalk_opt":
        cost_metric = str(spec.get("pad_cost_metric", "neuron_cos"))
        pad_tfm = fit_crosstalk_aware_pad_order(
            train_p,
            stim_pads,
            pad_spread=pad_spread,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            n_pads_total=n_pads_total,
            cost_metric=cost_metric,
        )
        train_p = pad_tfm.transform(train_p)
        test_p = pad_tfm.transform(test_p)
        tmeta["pad_order"] = "crosstalk_opt"
        tmeta["pad_assignment"] = pad_tfm.to_metadata()
    else:
        raise ValueError(
            f"Unknown pad_order {pad_order!r}; expected 'default' or 'crosstalk_opt'"
        )

    return train_p, test_p, tmeta


# ---------------------------------------------------------------------------
# Condition planning & cached-spike lookup
# ---------------------------------------------------------------------------


def build_round4_condition_specs(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the ordered list of Round 4 condition specifications from config."""
    r4_cfg = config["round4_packaging"]
    pads_8 = [int(p) for p in r4_cfg.get("pads_8", list(PADS_8))]
    default_amp = float(r4_cfg.get("pulse_amplitude", 36.0))
    target_pr_64 = float(r4_cfg.get("pca_spectrum_target_pr_k64", 15.0))
    target_pr_128 = float(r4_cfg.get("pca_spectrum_target_pr_k128", 20.0))
    clip_q = float(r4_cfg.get("pca_spectrum_clip_quantile", 0.995))
    half_range = float(r4_cfg.get("pca_spectrum_half_range", 0.45))
    pad_cost_metric = str(r4_cfg.get("pad_cost_metric", "neuron_cos"))

    explicit = r4_cfg.get("conditions")
    if isinstance(explicit, list) and explicit:
        specs: list[dict[str, Any]] = []
        for raw in explicit:
            entry = dict(raw)
            n_frames = int(entry["n_frames"])
            n_sites = int(entry.get("n_sites", len(pads_8)))
            entry["n_frames"] = n_frames
            entry["n_sites"] = n_sites
            entry["k"] = n_frames * n_sites
            entry.setdefault("stim_pad_indices", list(pads_8))
            entry.setdefault("pulse_amplitude", default_amp)
            entry.setdefault("pad_order", "default")
            entry.setdefault("pad_cost_metric", pad_cost_metric)
            if str(entry["packaging"]).startswith("pca_spectrum"):
                entry.setdefault(
                    "target_pr", target_pr_64 if entry["k"] == 64 else target_pr_128
                )
                entry.setdefault("clip_quantile", clip_q)
                entry.setdefault("half_range", half_range)
            specs.append(entry)
        return specs

    # Default 18-condition symmetric matrix + 2 targeted ViT mechanism ablations
    specs = []
    for enc in ("dinov3_vits16", "dinov3_convnext_tiny"):
        specs.extend(
            [
                {
                    "condition_key": f"{enc}_site_8x8",
                    "encoder": enc,
                    "packaging": "site_pulse_transform",
                    "n_frames": 8,
                    "n_sites": 8,
                    "k": 64,
                    "stim_pad_indices": list(pads_8),
                    "pulse_amplitude": default_amp,
                    "pad_order": "default",
                    "pad_cost_metric": pad_cost_metric,
                    "reusable_baseline": True,
                },
                {
                    "condition_key": f"{enc}_site_8x8_xpad",
                    "encoder": enc,
                    "packaging": "site_pulse_transform",
                    "n_frames": 8,
                    "n_sites": 8,
                    "k": 64,
                    "stim_pad_indices": list(pads_8),
                    "pulse_amplitude": default_amp,
                    "pad_order": "crosstalk_opt",
                    "pad_cost_metric": pad_cost_metric,
                },
                {
                    "condition_key": f"{enc}_pca_minmax_8x8",
                    "encoder": enc,
                    "packaging": "pca_minmax",
                    "n_frames": 8,
                    "n_sites": 8,
                    "k": 64,
                    "stim_pad_indices": list(pads_8),
                    "pulse_amplitude": default_amp,
                    "pad_order": "default",
                    "pad_cost_metric": pad_cost_metric,
                    "reusable_baseline": True,
                },
                {
                    "condition_key": f"{enc}_pca_spectrum_8x8",
                    "encoder": enc,
                    "packaging": "pca_spectrum",
                    "mixing": "dct",
                    "target_pr": target_pr_64,
                    "clip_quantile": clip_q,
                    "half_range": half_range,
                    "n_frames": 8,
                    "n_sites": 8,
                    "k": 64,
                    "stim_pad_indices": list(pads_8),
                    "pulse_amplitude": default_amp,
                    "pad_order": "default",
                    "pad_cost_metric": pad_cost_metric,
                },
                {
                    "condition_key": f"{enc}_pca_spectrum_8x8_xpad",
                    "encoder": enc,
                    "packaging": "pca_spectrum",
                    "mixing": "dct",
                    "target_pr": target_pr_64,
                    "clip_quantile": clip_q,
                    "half_range": half_range,
                    "n_frames": 8,
                    "n_sites": 8,
                    "k": 64,
                    "stim_pad_indices": list(pads_8),
                    "pulse_amplitude": default_amp,
                    "pad_order": "crosstalk_opt",
                    "pad_cost_metric": pad_cost_metric,
                },
                {
                    "condition_key": f"{enc}_pca_minmax_8x16",
                    "encoder": enc,
                    "packaging": "pca_minmax",
                    "n_frames": 16,
                    "n_sites": 8,
                    "k": 128,
                    "stim_pad_indices": list(pads_8),
                    "pulse_amplitude": default_amp,
                    "pad_order": "default",
                    "pad_cost_metric": pad_cost_metric,
                },
                {
                    "condition_key": f"{enc}_site_8x16_xpad",
                    "encoder": enc,
                    "packaging": "site_pulse_8x16",
                    "n_frames": 16,
                    "n_sites": 8,
                    "k": 128,
                    "stim_pad_indices": list(pads_8),
                    "pulse_amplitude": default_amp,
                    "pad_order": "crosstalk_opt",
                    "pad_cost_metric": pad_cost_metric,
                },
                {
                    "condition_key": f"{enc}_pca_spectrum_8x16_xpad",
                    "encoder": enc,
                    "packaging": "pca_spectrum",
                    "mixing": "dct",
                    "target_pr": target_pr_128,
                    "clip_quantile": clip_q,
                    "half_range": half_range,
                    "n_frames": 16,
                    "n_sites": 8,
                    "k": 128,
                    "stim_pad_indices": list(pads_8),
                    "pulse_amplitude": default_amp,
                    "pad_order": "crosstalk_opt",
                    "pad_cost_metric": pad_cost_metric,
                },
            ]
        )

    specs.extend(
        [
            {
                "condition_key": "dinov3_vits16_pca_spectrum_8x16",
                "encoder": "dinov3_vits16",
                "packaging": "pca_spectrum",
                "mixing": "dct",
                "target_pr": target_pr_128,
                "clip_quantile": clip_q,
                "half_range": half_range,
                "n_frames": 16,
                "n_sites": 8,
                "k": 128,
                "stim_pad_indices": list(pads_8),
                "pulse_amplitude": default_amp,
                "pad_order": "default",
                "pad_cost_metric": pad_cost_metric,
            },
            {
                "condition_key": "dinov3_vits16_pca_spectrum_stagger_8x8_xpad",
                "encoder": "dinov3_vits16",
                "packaging": "pca_spectrum_stagger",
                "mixing": "stagger",
                "target_pr": target_pr_64,
                "clip_quantile": clip_q,
                "half_range": half_range,
                "n_frames": 8,
                "n_sites": 8,
                "k": 64,
                "stim_pad_indices": list(pads_8),
                "pulse_amplitude": default_amp,
                "pad_order": "crosstalk_opt",
                "pad_cost_metric": pad_cost_metric,
            },
        ]
    )
    return specs


def resolve_round4_cached_spike_paths(
    condition_key: str,
    recurrence_mode: str,
    wiring_seed: int,
    noise_seed: int,
    *,
    spike_dir: Path,
    round1_spikes_dir: Path | None = None,
    round3a_spikes_dir: Path | None = None,
    round3a_2x2_spikes_dir: Path | None = None,
    reuse_cached_spikes: bool = True,
) -> tuple[Path, Path, str]:
    """Resolve reusable cached spikes from Round 1 / Round 3a / Round 3a 2x2 or Round 4 spike_dir."""
    w = int(wiring_seed)
    n = int(noise_seed)
    if reuse_cached_spikes:
        if condition_key == "dinov3_vits16_site_8x8":
            if round1_spikes_dir is not None:
                stem = f"full_{recurrence_mode}_dino_w{w}_n{n}"
                tr = round1_spikes_dir / f"{stem}_train.npy"
                te = round1_spikes_dir / f"{stem}_test.npy"
                if tr.is_file() and te.is_file():
                    return tr, te, "round1_cache"
            if round3a_spikes_dir is not None:
                stem = f"dinov3_vits16_k64_{recurrence_mode}_w{w}_n{n}"
                tr = round3a_spikes_dir / f"{stem}_train.npy"
                te = round3a_spikes_dir / f"{stem}_test.npy"
                if tr.is_file() and te.is_file():
                    return tr, te, "round3a_cache"

        if condition_key == "dinov3_convnext_tiny_pca_minmax_8x8":
            if round3a_spikes_dir is not None:
                stem = f"dinov3_convnext_tiny_k64_{recurrence_mode}_w{w}_n{n}"
                tr = round3a_spikes_dir / f"{stem}_train.npy"
                te = round3a_spikes_dir / f"{stem}_test.npy"
                if tr.is_file() and te.is_file():
                    return tr, te, "round3a_cache"

        if condition_key == "dinov3_vits16_pca_minmax_8x8" and round3a_2x2_spikes_dir is not None:
            stem = f"dinov3_vits16_pca_k64_{recurrence_mode}_w{w}_n{n}"
            tr = round3a_2x2_spikes_dir / f"{stem}_train.npy"
            te = round3a_2x2_spikes_dir / f"{stem}_test.npy"
            if tr.is_file() and te.is_file():
                return tr, te, "round3a_2x2_cache"

        if condition_key == "dinov3_convnext_tiny_site_8x8" and round3a_2x2_spikes_dir is not None:
            stem = f"dinov3_convnext_tiny_site_k64_{recurrence_mode}_w{w}_n{n}"
            tr = round3a_2x2_spikes_dir / f"{stem}_train.npy"
            te = round3a_2x2_spikes_dir / f"{stem}_test.npy"
            if tr.is_file() and te.is_file():
                return tr, te, "round3a_2x2_cache"

    stem = f"{condition_key}_{recurrence_mode}_w{w}_n{n}"
    return (
        spike_dir / f"{stem}_train.npy",
        spike_dir / f"{stem}_test.npy",
        "round4_cache",
    )


def _build_round4_comparisons(
    conditions: dict[str, dict[str, Any]],
    loaded_subjects: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Build factor-isolated paired-seed comparisons across all 4 scientific axes."""
    planned: list[tuple[str, str, str, str, str]] = [
        # (group, name, label, cond_a, cond_b)
        # Group A: Spectrum concentration vs flat pca_minmax
        (
            "spectrum_vs_flat",
            "vits_spectrum_8x8_vs_flat",
            "ViT 8×8: `pca_spectrum` vs `pca_minmax` (default pads)",
            "dinov3_vits16_pca_spectrum_8x8",
            "dinov3_vits16_pca_minmax_8x8",
        ),
        (
            "spectrum_vs_flat",
            "vits_spectrum_8x8_xpad_vs_flat",
            "ViT 8×8: `pca_spectrum+xpad` vs `pca_minmax`",
            "dinov3_vits16_pca_spectrum_8x8_xpad",
            "dinov3_vits16_pca_minmax_8x8",
        ),
        (
            "spectrum_vs_flat",
            "vits_spectrum_8x16_xpad_vs_flat",
            "ViT 8×16 (`k=128`): `pca_spectrum+xpad` vs `pca_minmax`",
            "dinov3_vits16_pca_spectrum_8x16_xpad",
            "dinov3_vits16_pca_minmax_8x16",
        ),
        (
            "spectrum_vs_flat",
            "vits_site_8x16_xpad_vs_flat",
            "ViT 8×16 (`k=128`): `site_pulse_8x16+xpad` vs `pca_minmax`",
            "dinov3_vits16_site_8x16_xpad",
            "dinov3_vits16_pca_minmax_8x16",
        ),
        (
            "spectrum_vs_flat",
            "convnext_spectrum_8x8_vs_flat",
            "ConvNeXt 8×8: `pca_spectrum` vs `pca_minmax` (default pads)",
            "dinov3_convnext_tiny_pca_spectrum_8x8",
            "dinov3_convnext_tiny_pca_minmax_8x8",
        ),
        (
            "spectrum_vs_flat",
            "convnext_spectrum_8x8_xpad_vs_flat",
            "ConvNeXt 8×8: `pca_spectrum+xpad` vs `pca_minmax`",
            "dinov3_convnext_tiny_pca_spectrum_8x8_xpad",
            "dinov3_convnext_tiny_pca_minmax_8x8",
        ),
        (
            "spectrum_vs_flat",
            "convnext_spectrum_8x16_xpad_vs_flat",
            "ConvNeXt 8×16 (`k=128`): `pca_spectrum+xpad` vs `pca_minmax`",
            "dinov3_convnext_tiny_pca_spectrum_8x16_xpad",
            "dinov3_convnext_tiny_pca_minmax_8x16",
        ),
        (
            "spectrum_vs_flat",
            "convnext_site_8x16_xpad_vs_flat",
            "ConvNeXt 8×16 (`k=128`): `site_pulse_8x16+xpad` vs `pca_minmax`",
            "dinov3_convnext_tiny_site_8x16_xpad",
            "dinov3_convnext_tiny_pca_minmax_8x16",
        ),
        # Group B: 8x16 (k=128) vs 8x8 (k=64)
        (
            "k128_vs_k64",
            "vits_site_8x16_vs_8x8",
            "ViT `site_pulse+xpad`: 8×16 (`k=128`) vs 8×8 (`k=64`)",
            "dinov3_vits16_site_8x16_xpad",
            "dinov3_vits16_site_8x8_xpad",
        ),
        (
            "k128_vs_k64",
            "vits_spectrum_8x16_vs_8x8_default",
            "ViT `pca_spectrum` (default pads): 8×16 (`k=128`) vs 8×8 (`k=64`)",
            "dinov3_vits16_pca_spectrum_8x16",
            "dinov3_vits16_pca_spectrum_8x8",
        ),
        (
            "k128_vs_k64",
            "vits_spectrum_8x16_vs_8x8_xpad",
            "ViT `pca_spectrum+xpad`: 8×16 (`k=128`) vs 8×8 (`k=64`)",
            "dinov3_vits16_pca_spectrum_8x16_xpad",
            "dinov3_vits16_pca_spectrum_8x8_xpad",
        ),
        (
            "k128_vs_k64",
            "convnext_site_8x16_vs_8x8",
            "ConvNeXt `site_pulse+xpad`: 8×16 (`k=128`) vs 8×8 (`k=64`)",
            "dinov3_convnext_tiny_site_8x16_xpad",
            "dinov3_convnext_tiny_site_8x8_xpad",
        ),
        (
            "k128_vs_k64",
            "convnext_spectrum_8x16_vs_8x8_xpad",
            "ConvNeXt `pca_spectrum+xpad`: 8×16 (`k=128`) vs 8×8 (`k=64`)",
            "dinov3_convnext_tiny_pca_spectrum_8x16_xpad",
            "dinov3_convnext_tiny_pca_spectrum_8x8_xpad",
        ),
        # Group C: Crosstalk-aware pad placement vs default pad order
        (
            "xpad_vs_default",
            "vits_site_8x8_xpad_vs_default",
            "ViT `site_pulse` 8×8: `crosstalk_opt` vs default pads",
            "dinov3_vits16_site_8x8_xpad",
            "dinov3_vits16_site_8x8",
        ),
        (
            "xpad_vs_default",
            "convnext_site_8x8_xpad_vs_default",
            "ConvNeXt `site_pulse` 8×8: `crosstalk_opt` vs default pads",
            "dinov3_convnext_tiny_site_8x8_xpad",
            "dinov3_convnext_tiny_site_8x8",
        ),
        (
            "xpad_vs_default",
            "vits_spectrum_8x8_xpad_vs_default",
            "ViT `pca_spectrum` 8×8: `crosstalk_opt` vs default pads",
            "dinov3_vits16_pca_spectrum_8x8_xpad",
            "dinov3_vits16_pca_spectrum_8x8",
        ),
        (
            "xpad_vs_default",
            "convnext_spectrum_8x8_xpad_vs_default",
            "ConvNeXt `pca_spectrum` 8×8: `crosstalk_opt` vs default pads",
            "dinov3_convnext_tiny_pca_spectrum_8x8_xpad",
            "dinov3_convnext_tiny_pca_spectrum_8x8",
        ),
        (
            "xpad_vs_default",
            "vits_spectrum_8x16_xpad_vs_default",
            "ViT `pca_spectrum` 8×16 (`k=128`): `crosstalk_opt` vs default pads",
            "dinov3_vits16_pca_spectrum_8x16_xpad",
            "dinov3_vits16_pca_spectrum_8x16",
        ),
        # Group D: Packaging family comparison & DCT vs stagger mechanism ablation
        (
            "packaging_and_mechanism",
            "vits_spectrum_vs_site_8x8_xpad",
            "ViT 8×8 (`xpad`): `pca_spectrum` vs `site_pulse_transform`",
            "dinov3_vits16_pca_spectrum_8x8_xpad",
            "dinov3_vits16_site_8x8_xpad",
        ),
        (
            "packaging_and_mechanism",
            "vits_spectrum_vs_site_8x16_xpad",
            "ViT 8×16 (`xpad`): `pca_spectrum` vs `site_pulse_8x16`",
            "dinov3_vits16_pca_spectrum_8x16_xpad",
            "dinov3_vits16_site_8x16_xpad",
        ),
        (
            "packaging_and_mechanism",
            "convnext_spectrum_vs_site_8x8_xpad",
            "ConvNeXt 8×8 (`xpad`): `pca_spectrum` vs `site_pulse_transform`",
            "dinov3_convnext_tiny_pca_spectrum_8x8_xpad",
            "dinov3_convnext_tiny_site_8x8_xpad",
        ),
        (
            "packaging_and_mechanism",
            "convnext_spectrum_vs_site_8x16_xpad",
            "ConvNeXt 8×16 (`xpad`): `pca_spectrum` vs `site_pulse_8x16`",
            "dinov3_convnext_tiny_pca_spectrum_8x16_xpad",
            "dinov3_convnext_tiny_site_8x16_xpad",
        ),
        (
            "packaging_and_mechanism",
            "vits_dct_vs_stagger_8x8_xpad",
            "ViT 8×8 (`xpad`): `pca_spectrum` (DCT) vs `pca_spectrum_stagger` (1-PC/slot)",
            "dinov3_vits16_pca_spectrum_8x8_xpad",
            "dinov3_vits16_pca_spectrum_stagger_8x8_xpad",
        ),
        (
            "packaging_and_mechanism",
            "vits_stagger_vs_flat_8x8",
            "ViT 8×8: `pca_spectrum_stagger+xpad` vs flat `pca_minmax`",
            "dinov3_vits16_pca_spectrum_stagger_8x8_xpad",
            "dinov3_vits16_pca_minmax_8x8",
        ),
    ]

    comparisons: dict[str, dict[str, Any]] = {}
    for group, name, label, cond_a, cond_b in planned:
        if cond_a in conditions and cond_b in conditions:
            comp = build_paired_comparison(
                name=name,
                label=label,
                condition_a=cond_a,
                condition_b=cond_b,
                conditions=conditions,
                loaded_subjects=loaded_subjects,
            )
            comp["group"] = group
            comparisons[name] = comp
    return comparisons


# ---------------------------------------------------------------------------
# Markdown summary renderer
# ---------------------------------------------------------------------------


def _fmt_pp(val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"{100.0 * float(val):+.1f} pp"


def render_round4_markdown(summary: dict[str, Any]) -> str:
    """Render results/round4/ROUND4_PACKAGING.md."""
    loaded_subjects = list(summary.get("loaded_subjects", []))
    conditions = summary.get("conditions", {})
    comparisons = summary.get("comparisons", {})
    pulse_diags = summary.get("pulse_diagnostics", {})
    pad_audit = summary.get("pad_crosstalk_audit", {})
    wiring_seeds = summary.get("wiring_seeds", [])
    noise_seeds = summary.get("noise_seeds", [])
    n_pairs = len(wiring_seeds) * len(noise_seeds)
    total_pairs = n_pairs * len(loaded_subjects)

    lines = [
        "# Round 4: Concentrated Pulse Packaging, Crosstalk-Aware Pads & Uncrowded `8×16` (`k = 128`)",
        "",
        f"- Status: **{summary.get('status', 'unknown')}**",
        f"- Loaded subjects ({len(loaded_subjects)}): {', '.join(loaded_subjects)}",
        f"- Seed grid: `{len(wiring_seeds)}` wirings × `{len(noise_seeds)}` noise seed(s) = `{n_pairs}` paired runs per recurrence mode (`/{total_pairs}` across `{len(loaded_subjects)}` subjects)",
        f"- Dish settings: `PADS_8 = {summary.get('pads_8', list(PADS_8))}`, `pulse_amplitude = {float(summary.get('pulse_amplitude', 36.0)):.1f}`, `batch_size = {int(summary.get('dish_batch_size', 512))}`, `record_mode = {summary.get('record_mode', 'both')}`",
        f"- EEG scoring window: `{summary.get('window_ms', [70, 200])[0]:.0f}–{summary.get('window_ms', [70, 200])[1]:.0f} ms` (window-only `PrecomputedRidge`)",
        f"- Units: `{summary.get('completed_units', 0)}/{summary.get('total_units', 0)}` | Elapsed: `{float(summary.get('seconds', 0.0)):.1f} s` | Estimated A10 cost: `${float(summary.get('gpu_cost_usd', 0.0)):.3f}`",
        "",
    ]

    # Headline best-condition summary
    if conditions:
        ranked_on = sorted(
            conditions.items(),
            key=lambda kv: float(
                kv[1]["mean_across_subjects"].get("connections_on_eeg_r") or -1e9
            ),
            reverse=True,
        )
        best_key, best_c = ranked_on[0]
        bm = best_c["mean_across_subjects"]
        lines.extend(
            [
                f"- **Top `connections_on` 10-subject mean EEG `r`:** `{best_key}` = **`{_fmt(bm['connections_on_eeg_r'])}`** "
                f"(kept `{_fmt_pct(bm['kept_fraction_on'])}`, no-dish `{_fmt(bm['no_dish_eeg_r'])}`, "
                f"off `{_fmt(bm['connections_off_eeg_r'])}` / `{_fmt_pct(bm['kept_fraction_off'])}`)",
                "",
            ]
        )

    # Section 1: Pad Crosstalk Audit
    lines.extend(
        [
            "## 1. `PADS_8` Electrode-Geometry Audit & Crosstalk-Aware Pad Placement",
            "",
            pad_audit.get("summary", ""),
            "",
            "| strategy | permutation (`pad_slot <- ch`) | top-4 pads | top-4 max pad overlap | top-4 sum pad overlap | weighted neuron crosstalk | weighted pad overlap |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, key in (
        ("Default order", "default"),
        (f"Round 3a `perm_pad` (seed {pad_audit.get('perm_pad_seed', DIAGNOSTIC_PERM_PAD_SEED)})", "perm_pad_seed_3101"),
        ("Deterministic `crosstalk_opt`", "crosstalk_opt"),
    ):
        entry = pad_audit.get(key)
        if not entry:
            continue
        lines.append(
            f"| {label} | `{entry['permutation']}` | `{entry['top_channel_pad_indices']}` | "
            f"{float(entry['top4_max_pad_overlap']):.4f} | {float(entry['top4_sum_pad_overlap']):.4f} | "
            f"{float(entry['weighted_neuron_crosstalk']):.5f} | {float(entry['weighted_pad_overlap']):.5f} |"
        )

    # Section 2: Pre-Dish Pulse Diagnostics
    lines.extend(
        [
            "",
            "## 2. Pre-Dish Pulse Diagnostics (Train & Test)",
            "",
            "| condition | packaging | layout | pad order | gamma | PR (train) | top-8 var | mean / std | slot std max/min | test clip | temp lag-1 r | spat coupling-w r | frame0/last var | neuron xtalk (top-4 max ov) |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for cond_key, cond in conditions.items():
        meta = cond["meta"]
        diag = pulse_diags.get(cond_key) or meta.get("pulse_diagnostics") or {}
        tr_d = diag.get("train", {})
        te_d = diag.get("test", {})
        pt = meta.get("pulse_transform") or {}
        gamma_val = pt.get("gamma")
        gamma_str = f"{float(gamma_val):.2f}" if gamma_val is not None else "—"
        layout_str = f"`{int(meta['n_sites'])}×{int(meta['n_frames'])}`"
        lines.append(
            f"| `{cond_key}` | `{pt.get('transform_kind', meta.get('packaging', ''))}` | {layout_str} | "
            f"`{meta.get('pad_order', 'default')}` | {gamma_str} | "
            f"{_fmt(tr_d.get('participation_ratio'), 2)} | {_fmt_pct(tr_d.get('top8_var_share'))} | "
            f"{_fmt(tr_d.get('mean'), 3)} / {_fmt(tr_d.get('std'), 3)} | "
            f"{_fmt(tr_d.get('slot_std_max_over_min'), 2)} | {_fmt_pct(te_d.get('frac_clipped'))} | "
            f"{_fmt_signed(tr_d.get('temporal_lag1_corr'), 3)} | "
            f"{_fmt_signed(tr_d.get('spatial_coupling_weighted_corr'), 3)} | "
            f"{_fmt(tr_d.get('frame0_over_last_frame_var'), 2)} | "
            f"{_fmt(tr_d.get('weighted_neuron_crosstalk'), 4)} ({_fmt(tr_d.get('top4_max_pad_overlap'), 3)}) |"
        )

    # Section 3: Full Condition Results Table
    lines.extend(
        [
            "",
            "## 3. Full Condition Results (10-Subject Mean & Subject Average)",
            "",
            "| condition | encoder | k | layout | packaging | pad order | fire (on / off) | no-dish r (r/ceil) | on r (r/ceil) | kept on | off r (r/ceil) | kept off | Δ(on−off) | avg on r (kept) |",
            "| --- | --- | ---: | --- | --- | --- | --- | --- | --- | ---: | --- | ---: | ---: | --- |",
        ]
    )
    for cond_key, cond in conditions.items():
        meta = cond["meta"]
        m = cond["mean_across_subjects"]
        avg = cond["subject_average"]
        fr_on = cond["firing_rates"]["connections_on"]["train_mean"]
        fr_off = cond["firing_rates"]["connections_off"]["train_mean"]
        pt = meta.get("pulse_transform") or {}
        lines.append(
            f"| `{cond_key}` | `{meta['encoder']}` | {int(meta['k'])} | "
            f"`{int(meta['n_sites'])}×{int(meta['n_frames'])}` | "
            f"`{pt.get('transform_kind', meta.get('packaging', ''))}` | `{meta.get('pad_order', 'default')}` | "
            f"{_fmt(fr_on, 3)} / {_fmt(fr_off, 3)} | "
            f"{_fmt(m['no_dish_eeg_r'])} ({_fmt(m['no_dish_over_ceiling'])}) | "
            f"{_fmt(m['connections_on_eeg_r'])} ({_fmt(m['connections_on_over_ceiling'])}) | "
            f"{_fmt_pct(m['kept_fraction_on'])} | "
            f"{_fmt(m['connections_off_eeg_r'])} ({_fmt(m['connections_off_over_ceiling'])}) | "
            f"{_fmt_pct(m['kept_fraction_off'])} | "
            f"{_fmt_signed(m['delta_on_minus_off'])} | "
            f"{_fmt(avg['connections_on_eeg_r'])} ({_fmt_pct(avg['kept_fraction_on'])}) |"
        )

    # Section 4: Factor-Isolated Paired-Seed Contrasts
    lines.extend(["", "## 4. Factor-Isolated Paired-Seed Contrasts", ""])
    group_specs = (
        ("spectrum_vs_flat", "### 4A. Spectrum Concentration vs Flat `pca_minmax`"),
        ("k128_vs_k64", "### 4B. Uncrowded `8×16` (`k = 128`) vs `8×8` (`k = 64`)"),
        ("xpad_vs_default", "### 4C. Crosstalk-Aware Pad Placement (`crosstalk_opt`) vs Default Pad Order"),
        ("packaging_and_mechanism", "### 4D. Packaging Family (`pca_spectrum` vs `site_pulse`) & Temporal Mixing (`DCT` vs `stagger`)"),
    )
    for group_key, heading in group_specs:
        group_comps = [c for c in comparisons.values() if c.get("group") == group_key]
        if not group_comps:
            continue
        lines.extend(
            [
                heading,
                "",
                "| contrast | A vs B | Δ no-dish r | Δ on r (wins) | Δ on kept (wins) | Δ off r (wins) | Δ off kept (wins) | subj majority (on r / kept) |",
                "| --- | --- | ---: | --- | --- | --- | --- | --- |",
            ]
        )
        for comp in group_comps:
            agg = comp["aggregate"]
            tp = int(agg["total_seed_pairs"])
            lines.append(
                f"| {comp['label']} | `{comp['condition_a']}` vs `{comp['condition_b']}` | "
                f"{_fmt_signed(agg['mean_delta_no_dish'])} | "
                f"{_fmt_signed(agg['mean_delta_on_raw'])} ({agg['total_seed_wins_on_raw']}/{tp}) | "
                f"{_fmt_pp(agg['mean_delta_on_kept'])} ({agg['total_seed_wins_on_kept']}/{tp}) | "
                f"{_fmt_signed(agg['mean_delta_off_raw'])} ({agg['total_seed_wins_off_raw']}/{tp}) | "
                f"{_fmt_pp(agg['mean_delta_off_kept'])} ({agg['total_seed_wins_off_kept']}/{tp}) | "
                f"{agg['n_subjects_a_beats_b_on_raw']}/{agg['n_subjects']} / {agg['n_subjects_a_beats_b_on_kept']}/{agg['n_subjects']} |"
            )
        lines.append("")

    # Section 5: Per-Subject Noise Ceilings
    lines.extend(["## 5. Per-Subject Noise Ceilings", ""])
    lines.append("| subject | ceiling | source |")
    lines.append("| --- | ---: | --- |")
    for subj in loaded_subjects:
        cinfo = summary.get("ceilings", {}).get(subj, {})
        lines.append(
            f"| {subj} | {_fmt(cinfo.get('ceiling'))} | {cinfo.get('source', '')} |"
        )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main checkpointed experiment runner
# ---------------------------------------------------------------------------


def run_round4_packaging_experiment(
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
    round3a_2x2_spikes_dir: Path | None = None,
    device: str = "auto",
    on_checkpoint: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Execute checkpointed Round 4 packaging & uncrowded 8x16 experiment."""
    started = time.time()
    resolved_device = resolve_device(device)
    r4_cfg = config["round4_packaging"]

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    spike_dir = results_dir / "round4_packaging_spikes"
    ckpt_dir = results_dir / "round4_packaging_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    progress_path = results_dir / "round4_packaging_progress.md"
    summary_path = results_dir / "round4_packaging.json"
    markdown_path = results_dir / "ROUND4_PACKAGING.md"

    alpha_grid = [float(a) for a in config["ridge"]["alpha_grid"]]
    default_alpha = float(config["ridge"]["alpha"])
    wiring_seeds = [int(v) for v in r4_cfg.get("wiring_seeds", [0, 1, 2])]
    noise_seeds = [int(v) for v in r4_cfg.get("noise_seeds", [11])]
    record_mode = str(r4_cfg.get("record_mode", "both"))
    reuse_cached = bool(r4_cfg.get("reuse_cached_spikes", True))
    save_new_spikes = bool(r4_cfg.get("save_new_spikes", False))
    if save_new_spikes:
        spike_dir.mkdir(parents=True, exist_ok=True)

    pads_8 = [int(p) for p in r4_cfg.get("pads_8", list(PADS_8))]
    pulse_amplitude = float(r4_cfg.get("pulse_amplitude", 36.0))
    pad_spread = float(config["dish"]["pad_spread"])
    finalists_cfg = dict(r4_cfg["finalists"])
    a10_usd_per_sec = float(config.get("adapter", {}).get("a10_usd_per_sec", 0.000275))

    fit_idx_arr = np.asarray(fit_idx, dtype=np.int64)
    val_idx_arr = np.asarray(val_idx, dtype=np.int64)
    all_targets = _build_eeg_targets(loaded_subjects, train_windows, test_windows)

    condition_specs = build_round4_condition_specs(config)
    n_seed_pairs = len(wiring_seeds) * len(noise_seeds)
    total_units = len(condition_specs) * (1 + 2 * n_seed_pairs)
    adapted_cb = _wrap_on_checkpoint(on_checkpoint)

    checkpoint_store = CheckpointStore(
        ckpt_dir,
        progress_path=progress_path,
        title="Round 4 Concentrated Packaging & 8x16 Progress",
        total_units=total_units,
        on_checkpoint=adapted_cb,
        metadata={
            "device": resolved_device,
            "n_conditions": len(condition_specs),
            "n_subjects": len(loaded_subjects),
            "n_seed_pairs": n_seed_pairs,
            "reuse_cached_spikes": reuse_cached,
            "save_new_spikes": save_new_spikes,
        },
    )

    pad_crosstalk_audit = audit_pads8_perm_pad_mechanism(
        pads_8,
        pad_spread=pad_spread,
        perm_pad_seed=int(r4_cfg.get("reference_perm_pad_seed", DIAGNOSTIC_PERM_PAD_SEED)),
    )

    raw_feature_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _get_raw_features(enc_name: str) -> tuple[np.ndarray, np.ndarray]:
        if enc_name not in raw_feature_cache:
            raw_feature_cache[enc_name] = feature_loader(enc_name)
        return raw_feature_cache[enc_name]

    condition_metas: dict[str, dict[str, Any]] = {}
    pulse_diagnostics: dict[str, dict[str, Any]] = {}
    no_dish_store: dict[str, dict[str, dict[str, float]]] = {}
    dish_store: dict[tuple[str, str], list[dict[str, Any]]] = {}

    def _run_no_dish(
        condition_key: str, train_p: np.ndarray, test_p: np.ndarray
    ) -> dict[str, dict[str, float]]:
        ckpt_key = f"no_dish_{condition_key}"
        cached = checkpoint_store.load(ckpt_key)
        if cached is not None:
            no_dish_store[condition_key] = cached
            if not checkpoint_store.is_recorded(ckpt_key):
                mean_r = float(np.mean([cached[s]["eeg_r"] for s in loaded_subjects]))
                summary_str = (
                    f"no_dish mean_r={mean_r:.4f} avg_r={cached['average']['eeg_r']:.4f}"
                )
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
        summary_str = (
            f"no_dish mean_r={mean_r:.4f} avg_r={scored['average']['eeg_r']:.4f}"
        )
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
        amp: float,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for wiring in wiring_seeds:
            for noise_seed in noise_seeds:
                ckpt_key = (
                    f"dish_{condition_key}_{recurrence_mode}_w{wiring}_n{noise_seed}"
                )
                cached = checkpoint_store.load(ckpt_key)
                if cached is not None:
                    rows.append(cached)
                    if not checkpoint_store.is_recorded(ckpt_key):
                        mean_r = float(
                            np.mean(
                                [cached["targets"][s]["eeg_r"] for s in loaded_subjects]
                            )
                        )
                        summary_str = (
                            f"fire={float(cached['train_firing_rate']):.3f} "
                            f"mean_r={mean_r:.4f} "
                            f"avg_r={float(cached['targets']['average']['eeg_r']):.4f}"
                        )
                        checkpoint_store.update_running_score(
                            f"{condition_key}_{recurrence_mode}", summary_str
                        )
                        checkpoint_store.mark_resumed(
                            ckpt_key, progress_summary=summary_str
                        )
                    continue

                train_path, test_path, cache_source = resolve_round4_cached_spike_paths(
                    condition_key,
                    recurrence_mode,
                    wiring,
                    noise_seed,
                    spike_dir=spike_dir,
                    round1_spikes_dir=round1_spikes_dir,
                    round3a_spikes_dir=round3a_spikes_dir,
                    round3a_2x2_spikes_dir=round3a_2x2_spikes_dir,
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
                    if save_new_spikes:
                        _atomic_save_npy(train_path, train_binned)
                        _atomic_save_npy(test_path, test_binned)
                    reused_spikes = False
                    cache_source = "simulated_ephemeral" if not save_new_spikes else "round4_cache"

                train_x = train_binned.reshape(train_binned.shape[0], -1).astype(
                    np.float32
                )
                test_x = test_binned.reshape(test_binned.shape[0], -1).astype(
                    np.float32
                )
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
                    "pulse_amplitude": float(amp),
                    "train_firing_rate": float(train_fire),
                    "test_firing_rate": float(test_fire),
                    "reused_spikes": bool(reused_spikes),
                    "cache_source": cache_source,
                    "targets": scored,
                }
                mean_r = float(np.mean([scored[s]["eeg_r"] for s in loaded_subjects]))
                summary_str = (
                    f"fire={train_fire:.3f} mean_r={mean_r:.4f} "
                    f"avg_r={float(scored['average']['eeg_r']):.4f}"
                )
                checkpoint_store.update_running_score(
                    f"{condition_key}_{recurrence_mode}", summary_str
                )
                checkpoint_store.save(ckpt_key, record, progress_summary=summary_str)
                rows.append(record)

        dish_store[(condition_key, recurrence_mode)] = rows
        return rows

    # Execute all conditions sequentially, keeping memory lean (one condition's pulses at a time).
    for spec in condition_specs:
        cond_key = str(spec["condition_key"])
        enc_name = str(spec["encoder"])
        fspec = finalists_cfg[enc_name]
        stim_pads = [int(p) for p in spec["stim_pad_indices"]]
        amp = float(spec["pulse_amplitude"])

        tr_raw, te_raw = _get_raw_features(enc_name)
        tr_p, te_p, pmeta = build_round4_condition_pulses(
            spec,
            tr_raw,
            te_raw,
            config=config,
        )
        diag = compute_round4_pulse_diagnostics(
            tr_p,
            te_p,
            stim_pads,
            pad_spread=pad_spread,
        )
        pulse_diagnostics[cond_key] = diag
        condition_metas[cond_key] = {
            "condition_key": cond_key,
            "encoder": enc_name,
            "family": str(fspec["family"]),
            "role": str(fspec.get("role", "")),
            "packaging": str(spec["packaging"]),
            "pad_order": str(spec.get("pad_order", "default")),
            "k": int(spec["k"]),
            "n_frames": int(spec["n_frames"]),
            "n_sites": int(spec["n_sites"]),
            "stim_pad_indices": stim_pads,
            "pulse_amplitude": amp,
            "pulse_transform": pmeta,
            "pulse_diagnostics": diag,
        }
        tr_d = diag["train"]
        te_d = diag["test"]
        print(
            f"[round4 condition] {cond_key} | {pmeta['transform_kind']} ({meta_pad_tag(spec)}) "
            f"{spec['n_sites']}x{spec['n_frames']} | PR={tr_d['participation_ratio']:.2f} "
            f"top8={100.0 * tr_d['top8_var_share']:.1f}% lag1={tr_d['temporal_lag1_corr']:+.3f} "
            f"clip_te={100.0 * te_d['frac_clipped']:.2f}% xtalk={tr_d['weighted_neuron_crosstalk']:.4f}",
            flush=True,
        )

        _run_no_dish(cond_key, tr_p, te_p)
        for recurrent, mode in RECURRENCE_MODES:
            _run_dish_mode(
                cond_key,
                mode,
                recurrent,
                tr_p,
                te_p,
                stim_pad_indices=stim_pads,
                amp=amp,
            )
        del tr_p, te_p

    # Summarize all conditions & build factor-isolated paired comparisons
    condition_summaries: dict[str, dict[str, Any]] = {}
    for spec in condition_specs:
        cond_key = str(spec["condition_key"])
        condition_summaries[cond_key] = summarize_condition(
            condition_metas[cond_key],
            no_dish_store[cond_key],
            dish_store[(cond_key, "connections_on")],
            dish_store[(cond_key, "connections_off")],
            loaded_subjects,
            ceilings_resolved,
        )

    comparisons = _build_round4_comparisons(condition_summaries, loaded_subjects)
    elapsed = time.time() - started

    final_payload: dict[str, Any] = {
        "experiment": "round4_packaging",
        "status": "completed",
        "device": resolved_device,
        "window_ms": [
            float(config["eeg"]["window_start_ms"]),
            float(config["eeg"]["window_end_ms"]),
        ],
        "pads_8": pads_8,
        "pulse_amplitude": pulse_amplitude,
        "dish_batch_size": int(config["dish"]["batch_size"]),
        "wiring_seeds": wiring_seeds,
        "noise_seeds": noise_seeds,
        "record_mode": record_mode,
        "alpha_grid": alpha_grid,
        "loaded_subjects": list(loaded_subjects),
        "excluded_subjects": list(excluded_subjects),
        "ceilings": ceilings_resolved,
        "pad_crosstalk_audit": pad_crosstalk_audit,
        "pulse_diagnostics": pulse_diagnostics,
        "conditions": condition_summaries,
        "comparisons": comparisons,
        "completed_units": len(checkpoint_store._completed_keys),
        "total_units": total_units,
        "seconds": elapsed,
        "gpu_cost_usd": elapsed * a10_usd_per_sec,
    }

    atomic_write_json(summary_path, final_payload)
    atomic_write_text(markdown_path, render_round4_markdown(final_payload))
    checkpoint_store.finish(
        extra_sections=[
            "## Round 4 Final Summary",
            "",
            f"- Conditions completed: `{len(condition_summaries)}`",
            f"- Artifacts: `{summary_path}` and `{markdown_path}`",
        ]
    )
    return final_payload


def meta_pad_tag(spec: dict[str, Any]) -> str:
    return str(spec.get("pad_order", "default"))
