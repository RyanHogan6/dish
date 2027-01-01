"""Round 3a 2x2 Packaging Control (k = 64): Architecture x Pulse Packaging.

Separates ViT-vs-ConvNeXt architecture from spatial site-to-pad packaging across
the full 2x2 factorial design at matched width k = 64 (8 pads x 8 frames,
pulse_amplitude = 36.0, 5 wiring seeds x 3 noise seeds, connections_on and
connections_off, all 10 THINGS-EEG2 subjects + subject average):

  - (ViT, site_pulse_transform)      = dinov3_vits16_k64             [reused from round3a_carry.json]
  - (ViT, pca_minmax)                = dinov3_vits16_pca_k64         [computed]
  - (ConvNeXt, site_pulse_transform) = dinov3_convnext_tiny_site_k64 [computed]
  - (ConvNeXt, pca_minmax)           = dinov3_convnext_tiny_k64      [reused from round3a_carry.json]

All PCA transforms, [0, 1] min-max scalers, pulse geometry diagnostics, and Ridge
alpha selections are fit strictly on training photos / training splits only.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from src.checkpoint import (
    CheckpointStore,
    atomic_write_json,
    atomic_write_text,
)
from src.fast_ridge import resolve_device, score_feature_matrix_targets
from src.round3a import (
    PADS_K64,
    RECURRENCE_MODES,
    _atomic_save_npy,
    _build_eeg_targets,
    _fmt,
    _fmt_pct,
    _fmt_signed,
    _fmt_wins,
    _wrap_on_checkpoint,
    build_finalist_pulses,
    build_paired_comparison,
    make_dish_config,
    simulate_dish_binned,
    summarize_condition,
)

CELL_VIT_SITE = "dinov3_vits16_k64"
CELL_VIT_PCA = "dinov3_vits16_pca_k64"
CELL_CONVNEXT_SITE = "dinov3_convnext_tiny_site_k64"
CELL_CONVNEXT_PCA = "dinov3_convnext_tiny_k64"

DECOMPOSITION_METRICS: tuple[str, ...] = (
    "no_dish_eeg_r",
    "connections_on_eeg_r",
    "kept_fraction_on",
    "connections_off_eeg_r",
    "kept_fraction_off",
    "delta_on_minus_off",
)


def compute_pulse_geometry_diagnostics(train_pulses: np.ndarray) -> dict[str, Any]:
    """Compute train-only spectral and spatial-pad geometry diagnostics on (n, n_frames, n_sites) pulses."""
    arr = np.asarray(train_pulses, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(
            f"Expected 3D train_pulses (n_samples, n_frames, n_sites), got {arr.shape}"
        )
    n_samples, n_frames, n_sites = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
    if n_samples < 2:
        raise ValueError(f"Expected at least 2 training samples, got {n_samples}")
    if n_frames < 1 or n_sites < 2:
        raise ValueError(
            f"Expected n_frames >= 1 and n_sites >= 2, got ({n_frames}, {n_sites})"
        )

    flat = arr.reshape(n_samples, n_frames * n_sites)
    centered = flat - flat.mean(axis=0, keepdims=True)
    s = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    s2 = s * s
    total_var = float(np.sum(s2))
    sum_s4 = float(np.sum(s2 * s2))

    matrix_rank = int(np.linalg.matrix_rank(centered))
    effective_rank = float((total_var ** 2) / sum_s4) if sum_s4 > 0.0 else 0.0

    def _top_share(k_top: int) -> float:
        if total_var <= 0.0:
            return 0.0
        return float(np.sum(s2[: min(k_top, s2.size)]) / total_var)

    # Mean pairwise Pearson correlation across the stimulation pads within each frame.
    tri_i, tri_j = np.triu_indices(n_sites, k=1)
    per_frame_mean_corr: list[float] = []
    per_frame_mean_abs_corr: list[float] = []
    all_pair_corrs: list[np.ndarray] = []

    for frame_idx in range(n_frames):
        xf = arr[:, frame_idx, :]  # (n_samples, n_sites)
        xc = xf - xf.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(xc, axis=0)
        denom = np.outer(norms, norms)
        valid = denom > 1e-12
        cov = xc.T @ xc
        corr_mat = np.zeros((n_sites, n_sites), dtype=np.float64)
        corr_mat[valid] = np.clip(cov[valid] / denom[valid], -1.0, 1.0)
        pair_vals = corr_mat[tri_i, tri_j]
        all_pair_corrs.append(pair_vals)
        per_frame_mean_corr.append(float(np.mean(pair_vals)))
        per_frame_mean_abs_corr.append(float(np.mean(np.abs(pair_vals))))

    stacked_pad_corrs = np.concatenate(all_pair_corrs)
    mean_pairwise_pad_corr = float(np.mean(stacked_pad_corrs))
    mean_abs_pairwise_pad_corr = float(np.mean(np.abs(stacked_pad_corrs)))

    # Companion temporal diagnostic: mean pairwise Pearson correlation across frames within each pad.
    mean_pairwise_frame_corr: float | None = None
    if n_frames >= 2:
        ftri_i, ftri_j = np.triu_indices(n_frames, k=1)
        frame_corrs: list[np.ndarray] = []
        for site_idx in range(n_sites):
            xs = arr[:, :, site_idx]  # (n_samples, n_frames)
            xc = xs - xs.mean(axis=0, keepdims=True)
            norms = np.linalg.norm(xc, axis=0)
            denom = np.outer(norms, norms)
            valid = denom > 1e-12
            cov = xc.T @ xc
            corr_mat = np.zeros((n_frames, n_frames), dtype=np.float64)
            corr_mat[valid] = np.clip(cov[valid] / denom[valid], -1.0, 1.0)
            frame_corrs.append(corr_mat[ftri_i, ftri_j])
        mean_pairwise_frame_corr = float(np.mean(np.concatenate(frame_corrs)))

    return {
        "fit_split": "train",
        "n_samples": n_samples,
        "n_frames": n_frames,
        "n_sites": n_sites,
        "n_dims": n_frames * n_sites,
        "matrix_rank": matrix_rank,
        "effective_rank": effective_rank,
        "top1_pc_var_share": _top_share(1),
        "top4_pc_var_share": _top_share(4),
        "top8_pc_var_share": _top_share(8),
        "mean_pairwise_pad_corr": mean_pairwise_pad_corr,
        "mean_abs_pairwise_pad_corr": mean_abs_pairwise_pad_corr,
        "per_frame_mean_pad_corr": per_frame_mean_corr,
        "per_frame_mean_abs_pad_corr": per_frame_mean_abs_corr,
        "mean_pairwise_frame_corr": mean_pairwise_frame_corr,
        "max_singular_value": float(s[0]) if s.size else 0.0,
        "min_singular_value": float(s[-1]) if s.size else 0.0,
        "mean_value": float(np.mean(arr)),
        "std_value": float(np.std(arr)),
    }


def _extract_seed_pairs(rows: Sequence[dict[str, Any]]) -> set[tuple[int, int]]:
    return {(int(r["wiring_seed"]), int(r["noise_seed"])) for r in rows}


def load_and_validate_reused_cells(
    round3a_carry_path: Path,
    *,
    reused_specs: dict[str, dict[str, Any]],
    expected_subjects: Sequence[str],
    expected_wiring_seeds: Sequence[int],
    expected_noise_seeds: Sequence[int],
    expected_pads: Sequence[int],
    expected_amplitude: float,
    expected_k: int = 64,
    expected_n_frames: int = 8,
    expected_n_sites: int = 8,
) -> dict[str, dict[str, Any]]:
    """Load and strictly validate the 2 reused k=64 cells from round3a_carry.json."""
    path = Path(round3a_carry_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing Round 3a carry summary required for 2x2 cell reuse: {path}"
        )

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {path}")
    status = raw.get("status")
    if status != "completed":
        raise ValueError(
            f"Cannot reuse cells from {path}: expected status='completed', got {status!r}"
        )
    conditions = raw.get("conditions")
    if not isinstance(conditions, dict):
        raise ValueError(f"Missing 'conditions' mapping in {path}")

    expected_seed_pairs = {
        (int(w), int(n)) for w in expected_wiring_seeds for n in expected_noise_seeds
    }
    expected_pads_list = [int(p) for p in expected_pads]
    reused: dict[str, dict[str, Any]] = {}

    for cell_alias, spec in reused_specs.items():
        cond_key = str(spec["condition_key"])
        expected_encoder = str(spec["encoder"])
        expected_mode = str(spec["pulse_mode"])

        if cond_key not in conditions:
            raise KeyError(
                f"Expected reused condition '{cond_key}' ({cell_alias}) not found in {path}"
            )
        entry = copy.deepcopy(conditions[cond_key])
        meta = entry.get("meta")
        if not isinstance(meta, dict):
            raise ValueError(f"Reused condition '{cond_key}' in {path} is missing 'meta'")

        actual_encoder = str(meta.get("encoder", ""))
        if actual_encoder != expected_encoder:
            raise ValueError(
                f"Reused condition '{cond_key}' encoder mismatch: "
                f"expected '{expected_encoder}', got '{actual_encoder}'"
            )

        actual_k = int(meta.get("k", -1))
        if actual_k != int(expected_k):
            raise ValueError(
                f"Reused condition '{cond_key}' width mismatch: "
                f"expected k={expected_k}, got k={actual_k}"
            )

        actual_frames = int(meta.get("n_frames", -1))
        actual_sites = int(meta.get("n_sites", -1))
        if actual_frames != int(expected_n_frames) or actual_sites != int(expected_n_sites):
            raise ValueError(
                f"Reused condition '{cond_key}' grid mismatch: "
                f"expected ({expected_n_frames}, {expected_n_sites}), "
                f"got ({actual_frames}, {actual_sites})"
            )

        actual_pads = [int(p) for p in meta.get("stim_pad_indices", [])]
        if actual_pads != expected_pads_list:
            raise ValueError(
                f"Reused condition '{cond_key}' stim_pad_indices mismatch: "
                f"expected {expected_pads_list}, got {actual_pads}"
            )

        actual_amp = float(meta.get("pulse_amplitude", float("nan")))
        if not np.isfinite(actual_amp) or abs(actual_amp - float(expected_amplitude)) > 1e-6:
            raise ValueError(
                f"Reused condition '{cond_key}' pulse_amplitude mismatch: "
                f"expected {expected_amplitude}, got {actual_amp}"
            )

        pt = meta.get("pulse_transform") or {}
        actual_kind = str(pt.get("transform_kind", ""))
        if actual_kind != expected_mode:
            raise ValueError(
                f"Reused condition '{cond_key}' transform_kind mismatch: "
                f"expected '{expected_mode}', got '{actual_kind}'"
            )

        per_subject = entry.get("per_subject")
        if not isinstance(per_subject, dict):
            raise ValueError(f"Reused condition '{cond_key}' is missing 'per_subject'")
        missing_subjects = [s for s in expected_subjects if s not in per_subject]
        if missing_subjects:
            raise ValueError(
                f"Reused condition '{cond_key}' in {path} is missing subjects: {missing_subjects}"
            )

        for subj in expected_subjects:
            s_entry = per_subject[subj]
            on_pairs = _extract_seed_pairs(s_entry.get("connections_on_rows") or [])
            off_pairs = _extract_seed_pairs(s_entry.get("connections_off_rows") or [])
            if on_pairs != expected_seed_pairs or off_pairs != expected_seed_pairs:
                raise ValueError(
                    f"Reused condition '{cond_key}' seed grid mismatch on {subj}: "
                    f"expected {len(expected_seed_pairs)} pairs, "
                    f"got on={len(on_pairs)} off={len(off_pairs)}"
                )

        if "subject_average" not in entry or not isinstance(entry["subject_average"], dict):
            raise ValueError(f"Reused condition '{cond_key}' is missing 'subject_average'")
        if "mean_across_subjects" not in entry or not isinstance(entry["mean_across_subjects"], dict):
            raise ValueError(f"Reused condition '{cond_key}' is missing 'mean_across_subjects'")
        n_subj_reused = int(entry["mean_across_subjects"].get("n_subjects", -1))
        if n_subj_reused != len(expected_subjects):
            raise ValueError(
                f"Reused condition '{cond_key}' n_subjects mismatch: "
                f"expected {len(expected_subjects)}, got {n_subj_reused}"
            )
        if "firing_rates" not in entry or not isinstance(entry["firing_rates"], dict):
            raise ValueError(f"Reused condition '{cond_key}' is missing 'firing_rates'")

        meta["cell_alias"] = cell_alias
        meta["packaging"] = expected_mode
        meta["reused"] = True
        meta["reused_from"] = str(path)
        reused[cond_key] = entry

    return reused


def _decompose_four_values(
    vit_site: float | None,
    vit_pca: float | None,
    convnext_site: float | None,
    convnext_pca: float | None,
) -> dict[str, float | None]:
    vals = (vit_site, vit_pca, convnext_site, convnext_pca)
    if any(v is None or not np.isfinite(v) for v in vals):
        return {
            "vit_site": vit_site,
            "vit_pca": vit_pca,
            "convnext_site": convnext_site,
            "convnext_pca": convnext_pca,
            "arch_under_site": None,
            "arch_under_pca": None,
            "packaging_within_vit": None,
            "packaging_within_convnext": None,
            "main_architecture": None,
            "main_packaging": None,
            "interaction": None,
            "diagonal_vit_site_minus_convnext_pca": None,
            "architecture_share_of_diagonal": None,
            "packaging_share_of_diagonal": None,
            "architecture_abs_share": None,
            "packaging_abs_share": None,
        }

    vs = float(vit_site)
    vp = float(vit_pca)
    cs = float(convnext_site)
    cp = float(convnext_pca)

    arch_site = vs - cs
    arch_pca = vp - cp
    pack_vit = vs - vp
    pack_conv = cs - cp

    main_arch = 0.5 * (arch_site + arch_pca)
    main_pack = 0.5 * (pack_vit + pack_conv)
    # Interaction: (ViT_site - ViT_pca) - (ConvNeXt_site - ConvNeXt_pca)
    #            = (ViT_site - ConvNeXt_site) - (ViT_pca - ConvNeXt_pca)
    interaction = pack_vit - pack_conv
    # Exact identity: ViT_site - ConvNeXt_pca = main_arch + main_pack.
    diagonal = vs - cp

    arch_share_diag = (main_arch / diagonal) if abs(diagonal) > 1e-12 else None
    pack_share_diag = (main_pack / diagonal) if abs(diagonal) > 1e-12 else None
    sum_abs = abs(main_arch) + abs(main_pack)
    arch_abs_share = (abs(main_arch) / sum_abs) if sum_abs > 1e-12 else None
    pack_abs_share = (abs(main_pack) / sum_abs) if sum_abs > 1e-12 else None

    return {
        "vit_site": vs,
        "vit_pca": vp,
        "convnext_site": cs,
        "convnext_pca": cp,
        "arch_under_site": float(arch_site),
        "arch_under_pca": float(arch_pca),
        "packaging_within_vit": float(pack_vit),
        "packaging_within_convnext": float(pack_conv),
        "main_architecture": float(main_arch),
        "main_packaging": float(main_pack),
        "interaction": float(interaction),
        "diagonal_vit_site_minus_convnext_pca": float(diagonal),
        "architecture_share_of_diagonal": (
            None if arch_share_diag is None else float(arch_share_diag)
        ),
        "packaging_share_of_diagonal": (
            None if pack_share_diag is None else float(pack_share_diag)
        ),
        "architecture_abs_share": (
            None if arch_abs_share is None else float(arch_abs_share)
        ),
        "packaging_abs_share": (
            None if pack_abs_share is None else float(pack_abs_share)
        ),
    }


def compute_2x2_decomposition(
    conditions: dict[str, dict[str, Any]],
    loaded_subjects: Sequence[str],
    *,
    vit_site_key: str = CELL_VIT_SITE,
    vit_pca_key: str = CELL_VIT_PCA,
    convnext_site_key: str = CELL_CONVNEXT_SITE,
    convnext_pca_key: str = CELL_CONVNEXT_PCA,
) -> dict[str, Any]:
    """Compute 2x2 factorial main effects and interaction across metrics and subjects."""
    c_vs = conditions[vit_site_key]
    c_vp = conditions[vit_pca_key]
    c_cs = conditions[convnext_site_key]
    c_cp = conditions[convnext_pca_key]

    mean_across_subjects: dict[str, dict[str, float | None]] = {}
    subject_average: dict[str, dict[str, float | None]] = {}
    per_subject: dict[str, dict[str, dict[str, float | None]]] = {}

    for metric in DECOMPOSITION_METRICS:
        mean_across_subjects[metric] = _decompose_four_values(
            c_vs["mean_across_subjects"].get(metric),
            c_vp["mean_across_subjects"].get(metric),
            c_cs["mean_across_subjects"].get(metric),
            c_cp["mean_across_subjects"].get(metric),
        )
        subject_average[metric] = _decompose_four_values(
            c_vs["subject_average"].get(metric),
            c_vp["subject_average"].get(metric),
            c_cs["subject_average"].get(metric),
            c_cp["subject_average"].get(metric),
        )

    for subj in loaded_subjects:
        per_subject[subj] = {}
        for metric in DECOMPOSITION_METRICS:
            per_subject[subj][metric] = _decompose_four_values(
                c_vs["per_subject"][subj].get(metric),
                c_vp["per_subject"][subj].get(metric),
                c_cs["per_subject"][subj].get(metric),
                c_cp["per_subject"][subj].get(metric),
            )

    return {
        "cell_keys": {
            "vit_site": vit_site_key,
            "vit_pca": vit_pca_key,
            "convnext_site": convnext_site_key,
            "convnext_pca": convnext_pca_key,
        },
        "mean_across_subjects": mean_across_subjects,
        "subject_average": subject_average,
        "per_subject": per_subject,
    }


def classify_2x2_verdict(
    decomposition: dict[str, Any],
    comparisons: dict[str, dict[str, Any]],
    *,
    primary_metric: str = "kept_fraction_on",
    effect_threshold: float = 0.02,
    share_threshold: float = 0.25,
    interaction_threshold: float = 0.03,
) -> dict[str, Any]:
    """Determine whether the Round 3a k=64 carry-through gap was driven by architecture, packaging, or both."""
    primary = decomposition["mean_across_subjects"][primary_metric]
    main_arch = primary["main_architecture"]
    main_pack = primary["main_packaging"]
    interaction = primary["interaction"]
    diagonal = primary["diagonal_vit_site_minus_convnext_pca"]

    if (
        main_arch is None
        or main_pack is None
        or interaction is None
        or diagonal is None
    ):
        return {
            "primary_metric": primary_metric,
            "driver": "indeterminate",
            "has_material_interaction": False,
            "main_architecture": main_arch,
            "main_packaging": main_pack,
            "interaction": interaction,
            "diagonal_vit_site_minus_convnext_pca": diagonal,
            "summary": "Unable to classify 2x2 driver because primary metric values are missing.",
        }

    arch_abs = abs(float(main_arch))
    pack_abs = abs(float(main_pack))
    sum_abs = arch_abs + pack_abs
    arch_share = (arch_abs / sum_abs) if sum_abs > 1e-12 else 0.0
    pack_share = (pack_abs / sum_abs) if sum_abs > 1e-12 else 0.0

    if sum_abs < float(effect_threshold):
        driver = "neither"
    else:
        arch_material = arch_abs >= float(effect_threshold) and arch_share >= float(share_threshold)
        pack_material = pack_abs >= float(effect_threshold) and pack_share >= float(share_threshold)
        if arch_material and pack_material:
            driver = "both"
        elif arch_material:
            driver = "architecture"
        elif pack_material:
            driver = "packaging"
        else:
            driver = "architecture" if arch_abs >= pack_abs else "packaging"

    has_interaction = abs(float(interaction)) >= float(interaction_threshold)

    diag_pp = 100.0 * float(diagonal)
    arch_pp = 100.0 * float(main_arch)
    pack_pp = 100.0 * float(main_pack)
    inter_pp = 100.0 * float(interaction)

    def _wins_str(comp_key: str) -> str:
        comp = comparisons.get(comp_key)
        if not comp:
            return "n/a"
        agg = comp["aggregate"]
        return f"{agg['total_seed_wins_on_kept']}/{agg['total_seed_pairs']}"

    if driver == "architecture":
        headline = (
            "The Round 3a k = 64 kept-fraction gap was driven primarily by **architecture** "
            "(ViT vs ConvNeXt), not spatial site-to-pad packaging."
        )
    elif driver == "packaging":
        headline = (
            "The Round 3a k = 64 kept-fraction gap was driven primarily by **spatial site-to-pad packaging** "
            "(`site_pulse_transform` vs `pca_minmax`), not ViT-vs-ConvNeXt architecture."
        )
    elif driver == "both":
        headline = (
            "The Round 3a k = 64 kept-fraction gap was driven by **both** architecture "
            "(ViT vs ConvNeXt) and **spatial site-to-pad packaging** (`site_pulse_transform` vs `pca_minmax`)."
        )
    else:
        headline = (
            "Neither architecture nor spatial site-to-pad packaging produced a material (>= 2 pp) "
            "main effect on `connections_on` kept fraction."
        )

    interaction_note = (
        f" A material Architecture × Packaging interaction is also present ({inter_pp:+.1f} pp)."
        if has_interaction
        else f" Architecture × Packaging interaction is small ({inter_pp:+.1f} pp)."
    )

    detail = (
        f"{headline} Across the 10-subject mean on `connections_on` kept fraction, the original "
        f"Round 3a diagonal gap (`ViT_site − ConvNeXt_pca` = {diag_pp:+.1f} pp) decomposes identically into "
        f"mean Architecture effect = {arch_pp:+.1f} pp (paired kept wins: {_wins_str('arch_under_site')} under `site_pulse_transform`, "
        f"{_wins_str('arch_under_pca')} under `pca_minmax`) + mean Packaging effect = {pack_pp:+.1f} pp "
        f"(paired kept wins: {_wins_str('packaging_within_vit')} within ViT, "
        f"{_wins_str('packaging_within_convnext')} within ConvNeXt).{interaction_note}"
    )

    raw_on = decomposition["mean_across_subjects"]["connections_on_eeg_r"]
    kept_off = decomposition["mean_across_subjects"]["kept_fraction_off"]
    return {
        "primary_metric": primary_metric,
        "driver": driver,
        "has_material_interaction": bool(has_interaction),
        "effect_threshold": float(effect_threshold),
        "share_threshold": float(share_threshold),
        "interaction_threshold": float(interaction_threshold),
        "diagonal_vit_site_minus_convnext_pca": float(diagonal),
        "main_architecture": float(main_arch),
        "main_packaging": float(main_pack),
        "interaction": float(interaction),
        "architecture_abs_share": float(arch_share),
        "packaging_abs_share": float(pack_share),
        "connections_on_eeg_r_main_architecture": raw_on["main_architecture"],
        "connections_on_eeg_r_main_packaging": raw_on["main_packaging"],
        "connections_on_eeg_r_interaction": raw_on["interaction"],
        "kept_fraction_off_main_architecture": kept_off["main_architecture"],
        "kept_fraction_off_main_packaging": kept_off["main_packaging"],
        "kept_fraction_off_interaction": kept_off["interaction"],
        "headline": headline,
        "summary": detail,
    }


def _fmt_metric_value(metric: str, val: float | None, *, signed: bool = False) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    if "kept_fraction" in metric:
        return f"{100.0 * float(val):+.1f} pp" if signed else f"{100.0 * float(val):.1f}%"
    return _fmt_signed(val, 4) if signed else _fmt(val, 4)


def render_gate3a_2x2_markdown(summary: dict[str, Any]) -> str:
    """Render results/round3/GATE3A_2X2.md with 2x2 table, diagnostics, 4 comparisons, and verdict."""
    loaded_subjects = list(summary.get("loaded_subjects", []))
    conditions = summary.get("conditions", {})
    comparisons = summary.get("comparisons", {})
    decomposition = summary.get("decomposition", {})
    verdict = summary.get("verdict", {})
    pulse_geom = summary.get("pulse_geometry", {})

    n_pairs = len(summary.get("wiring_seeds", [])) * len(summary.get("noise_seeds", []))
    total_pairs = n_pairs * len(loaded_subjects)
    cell_order = [
        CELL_VIT_SITE,
        CELL_VIT_PCA,
        CELL_CONVNEXT_SITE,
        CELL_CONVNEXT_PCA,
    ]

    lines = [
        "# Round 3a 2×2 Packaging Control (`k = 64`): Architecture × Pulse Packaging",
        "",
        f"- Status: **{summary.get('status', 'unknown')}**",
        f"- Driver verdict (`connections_on` kept fraction): **{str(verdict.get('driver', 'unknown')).upper()}**",
        f"- Loaded subjects ({len(loaded_subjects)}): {', '.join(loaded_subjects)}",
        f"- Protocol: `k = 64` (`8` pads `{summary.get('stim_pad_indices', list(PADS_K64))}` × `8` frames, "
        f"`pulse_amplitude = {float(summary.get('pulse_amplitude', 36.0)):.1f}`)",
        f"- Seed grid: `{len(summary.get('wiring_seeds', []))}` wirings × `{len(summary.get('noise_seeds', []))}` noise seeds = "
        f"`{n_pairs}` paired runs per mode (`/{total_pairs}` across `{len(loaded_subjects)}` subjects)",
        f"- Reused cells from `{summary.get('round3a_carry_path', 'results/round3/round3a_carry.json')}`: "
        f"`{CELL_VIT_SITE}` (`site_pulse_transform`), `{CELL_CONVNEXT_PCA}` (`pca_minmax`)",
        f"- Newly computed cells ({summary.get('completed_units', 0)}/{summary.get('total_units', 0)} units): "
        f"`{CELL_VIT_PCA}` (`pca_minmax`), `{CELL_CONVNEXT_SITE}` (`site_pulse_transform`)",
        "",
        "## 1. Verdict & 2×2 Main-Effect Decomposition",
        "",
        verdict.get("summary", ""),
        "",
        "Exact algebraic identity for every metric: `ViT_site − ConvNeXt_pca = Main(Architecture) + Main(Packaging)`, "
        "and `Interaction = (ViT_site − ViT_pca) − (ConvNeXt_site − ConvNeXt_pca) = (ViT_site − ConvNeXt_site) − (ViT_pca − ConvNeXt_pca)`.",
        "",
        "| metric (10-subj mean) | `ViT_site` | `ViT_pca` | `ConvNeXt_site` | `ConvNeXt_pca` | `ViT−Conv` (site) | `ViT−Conv` (pca) | `site−pca` (ViT) | `site−pca` (Conv) | **Main Arch** | **Main Pack** | **Interaction** | `ViT_site − Conv_pca` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    mean_decomp = decomposition.get("mean_across_subjects", {})
    for metric in DECOMPOSITION_METRICS:
        d = mean_decomp.get(metric)
        if not d:
            continue
        lines.append(
            f"| `{metric}` | "
            f"{_fmt_metric_value(metric, d['vit_site'])} | "
            f"{_fmt_metric_value(metric, d['vit_pca'])} | "
            f"{_fmt_metric_value(metric, d['convnext_site'])} | "
            f"{_fmt_metric_value(metric, d['convnext_pca'])} | "
            f"{_fmt_metric_value(metric, d['arch_under_site'], signed=True)} | "
            f"{_fmt_metric_value(metric, d['arch_under_pca'], signed=True)} | "
            f"{_fmt_metric_value(metric, d['packaging_within_vit'], signed=True)} | "
            f"{_fmt_metric_value(metric, d['packaging_within_convnext'], signed=True)} | "
            f"**{_fmt_metric_value(metric, d['main_architecture'], signed=True)}** | "
            f"**{_fmt_metric_value(metric, d['main_packaging'], signed=True)}** | "
            f"{_fmt_metric_value(metric, d['interaction'], signed=True)} | "
            f"{_fmt_metric_value(metric, d['diagonal_vit_site_minus_convnext_pca'], signed=True)} |"
        )

    # Full 2x2 Summary Table
    lines.extend(
        [
            "",
            "## 2. Full 2×2 Summary Table (`k = 64`, 10-Subject Mean & Subject Average)",
            "",
            "| cell | architecture | packaging | source | no-dish r (r/ceil) | connections_on r (kept%) | connections_off r (kept%) | Δ(on−off) | firing (on / off) | eff. rank | cross-pad r | avg on r (kept%) |",
            "| --- | --- | --- | --- | --- | --- | --- | ---: | --- | ---: | ---: | --- |",
        ]
    )
    for cond_key in cell_order:
        if cond_key not in conditions:
            continue
        cond = conditions[cond_key]
        meta = cond["meta"]
        m = cond["mean_across_subjects"]
        avg = cond["subject_average"]
        fr_on = cond["firing_rates"]["connections_on"]["train_mean"]
        fr_off = cond["firing_rates"]["connections_off"]["train_mean"]
        geom = pulse_geom.get(cond_key) or meta.get("pulse_geometry") or {}
        src_tag = "reused (R3a)" if meta.get("reused") else "computed (2×2)"
        packaging = meta.get("packaging") or (meta.get("pulse_transform") or {}).get("transform_kind", "")
        lines.append(
            f"| `{cond_key}` | `{meta['encoder']}` | `{packaging}` | {src_tag} | "
            f"{_fmt(m['no_dish_eeg_r'])} ({_fmt(m['no_dish_over_ceiling'])}) | "
            f"{_fmt(m['connections_on_eeg_r'])} ({_fmt_pct(m['kept_fraction_on'])}) | "
            f"{_fmt(m['connections_off_eeg_r'])} ({_fmt_pct(m['kept_fraction_off'])}) | "
            f"{_fmt_signed(m['delta_on_minus_off'])} | "
            f"{_fmt(fr_on, 3)} / {_fmt(fr_off, 3)} | "
            f"{_fmt(geom.get('effective_rank'), 2)} | "
            f"{_fmt_signed(geom.get('mean_pairwise_pad_corr'), 4)} | "
            f"{_fmt(avg['connections_on_eeg_r'])} ({_fmt_pct(avg['kept_fraction_on'])}) |"
        )

    # Pulse Geometry Diagnostics Table (train-only)
    lines.extend(
        [
            "",
            "## 3. Pulse Geometry Diagnostics (Train-Only, All 4 Pulse Matrices)",
            "",
            "| cell | architecture | packaging | matrix rank | effective rank | top-1 PC var | top-4 PC var | top-8 PC var | mean cross-pad r | mean \\|cross-pad r\\| | frame pad-r [min, max] |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for cond_key in cell_order:
        geom = pulse_geom.get(cond_key)
        if not geom:
            continue
        meta = conditions[cond_key]["meta"]
        packaging = meta.get("packaging") or (meta.get("pulse_transform") or {}).get("transform_kind", "")
        pf = geom.get("per_frame_mean_pad_corr") or []
        pf_range = f"[{min(pf):+.4f}, {max(pf):+.4f}]" if pf else "—"
        lines.append(
            f"| `{cond_key}` | `{meta['encoder']}` | `{packaging}` | "
            f"{int(geom['matrix_rank'])}/{int(geom['n_dims'])} | "
            f"{_fmt(geom['effective_rank'], 2)} | "
            f"{_fmt_pct(geom['top1_pc_var_share'])} | "
            f"{_fmt_pct(geom['top4_pc_var_share'])} | "
            f"{_fmt_pct(geom['top8_pc_var_share'])} | "
            f"{_fmt_signed(geom['mean_pairwise_pad_corr'], 4)} | "
            f"{_fmt(geom['mean_abs_pairwise_pad_corr'], 4)} | "
            f"{pf_range} |"
        )

    # 4 Pairwise Comparisons with /150 paired seed wins
    comp_order = (
        "arch_under_site",
        "arch_under_pca",
        "packaging_within_vit",
        "packaging_within_convnext",
    )
    lines.extend(
        [
            "",
            f"## 4. Pairwise Comparisons Summary (`/{total_pairs}` Paired Seed Wins Across {len(loaded_subjects)} Subjects)",
            "",
            "| comparison | A − B | Δ no-dish r | Δ on r (wins) | Δ on kept% (wins) | Δ off r (wins) | Δ off kept% (wins) | subj majority (on r / on kept) |",
            "| --- | --- | ---: | --- | --- | --- | --- | --- |",
        ]
    )
    for comp_key in comp_order:
        comp = comparisons.get(comp_key)
        if comp is None:
            continue
        agg = comp["aggregate"]
        tp = int(agg["total_seed_pairs"])
        lines.append(
            f"| {comp['label']} | `{comp['condition_a']}` − `{comp['condition_b']}` | "
            f"{_fmt_signed(agg['mean_delta_no_dish'])} | "
            f"{_fmt_signed(agg['mean_delta_on_raw'])} ({agg['total_seed_wins_on_raw']}/{tp}) | "
            f"{_fmt_metric_value('kept_fraction_on', agg['mean_delta_on_kept'], signed=True)} ({agg['total_seed_wins_on_kept']}/{tp}) | "
            f"{_fmt_signed(agg['mean_delta_off_raw'])} ({agg['total_seed_wins_off_raw']}/{tp}) | "
            f"{_fmt_metric_value('kept_fraction_off', agg['mean_delta_off_kept'], signed=True)} ({agg['total_seed_wins_off_kept']}/{tp}) | "
            f"{agg['n_subjects_a_beats_b_on_raw']}/{agg['n_subjects']} / {agg['n_subjects_a_beats_b_on_kept']}/{agg['n_subjects']} |"
        )

    section_num = 5
    for comp_key in comp_order:
        comp = comparisons.get(comp_key)
        if comp is None:
            continue
        cond_a = comp["condition_a"]
        cond_b = comp["condition_b"]
        sa = conditions[cond_a]
        sb = conditions[cond_b]
        agg = comp["aggregate"]
        tp = int(agg["total_seed_pairs"])
        lines.extend(
            [
                "",
                f"## {section_num}. {comp['label']} (`{cond_a}` − `{cond_b}`)",
                "",
                f"- No-dish raw `r`: A > B on `{agg['n_subjects_a_beats_b_no_dish']}/{agg['n_subjects']}` subjects (mean Δ `{_fmt_signed(agg['mean_delta_no_dish'])}`)",
                f"- `connections_on` raw `r`: paired seed wins `{agg['total_seed_wins_on_raw']}/{tp}` (`{agg['n_subjects_a_beats_b_on_raw']}/{agg['n_subjects']}` subjects >50%), mean Δ `{_fmt_signed(agg['mean_delta_on_raw'])}`",
                f"- `connections_on` kept fraction: paired seed wins `{agg['total_seed_wins_on_kept']}/{tp}` (`{agg['n_subjects_a_beats_b_on_kept']}/{agg['n_subjects']}` subjects >50%), mean Δ `{_fmt_metric_value('kept_fraction_on', agg['mean_delta_on_kept'], signed=True)}`",
                f"- `connections_off` raw `r`: paired seed wins `{agg['total_seed_wins_off_raw']}/{tp}` (`{agg['n_subjects_a_beats_b_off_raw']}/{agg['n_subjects']}` subjects >50%), mean Δ `{_fmt_signed(agg['mean_delta_off_raw'])}`",
                f"- `connections_off` kept fraction: paired seed wins `{agg['total_seed_wins_off_kept']}/{tp}` (`{agg['n_subjects_a_beats_b_off_kept']}/{agg['n_subjects']}` subjects >50%), mean Δ `{_fmt_metric_value('kept_fraction_off', agg['mean_delta_off_kept'], signed=True)}`",
                "",
                "| subject | A no-dish | B no-dish | A on (kept%) | B on (kept%) | A off (kept%) | B off (kept%) | on raw wins | on kept wins | off raw wins | off kept wins |",
                "| --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )

        for subj in loaded_subjects:
            ea = sa["per_subject"][subj]
            eb = sb["per_subject"][subj]
            pc = comp["per_subject"][subj]
            lines.append(
                f"| {subj} | "
                f"{_fmt(ea['no_dish_eeg_r'])} | "
                f"{_fmt(eb['no_dish_eeg_r'])} | "
                f"{_fmt(ea['connections_on_eeg_r'])} ({_fmt_pct(ea['kept_fraction_on'])}) | "
                f"{_fmt(eb['connections_on_eeg_r'])} ({_fmt_pct(eb['kept_fraction_on'])}) | "
                f"{_fmt(ea['connections_off_eeg_r'])} ({_fmt_pct(ea['kept_fraction_off'])}) | "
                f"{_fmt(eb['connections_off_eeg_r'])} ({_fmt_pct(eb['kept_fraction_off'])}) | "
                f"{_fmt_wins(pc['connections_on_raw'])} | "
                f"{_fmt_wins(pc['connections_on_kept'])} | "
                f"{_fmt_wins(pc['connections_off_raw'])} | "
                f"{_fmt_wins(pc['connections_off_kept'])} |"
            )

        ma = sa["mean_across_subjects"]
        mb = sb["mean_across_subjects"]
        lines.append(
            f"| **{len(loaded_subjects)}-subj mean** | "
            f"{_fmt(ma['no_dish_eeg_r'])} | "
            f"{_fmt(mb['no_dish_eeg_r'])} | "
            f"{_fmt(ma['connections_on_eeg_r'])} ({_fmt_pct(ma['kept_fraction_on'])}) | "
            f"{_fmt(mb['connections_on_eeg_r'])} ({_fmt_pct(mb['kept_fraction_on'])}) | "
            f"{_fmt(ma['connections_off_eeg_r'])} ({_fmt_pct(ma['kept_fraction_off'])}) | "
            f"{_fmt(mb['connections_off_eeg_r'])} ({_fmt_pct(mb['kept_fraction_off'])}) | "
            f"{agg['total_seed_wins_on_raw']}/{tp} | "
            f"{agg['total_seed_wins_on_kept']}/{tp} | "
            f"{agg['total_seed_wins_off_raw']}/{tp} | "
            f"{agg['total_seed_wins_off_kept']}/{tp} |"
        )

        aa = sa["subject_average"]
        ab = sb["subject_average"]
        pa = comp["subject_average"]
        lines.append(
            f"| **subject_average** | "
            f"{_fmt(aa['no_dish_eeg_r'])} | "
            f"{_fmt(ab['no_dish_eeg_r'])} | "
            f"{_fmt(aa['connections_on_eeg_r'])} ({_fmt_pct(aa['kept_fraction_on'])}) | "
            f"{_fmt(ab['connections_on_eeg_r'])} ({_fmt_pct(ab['kept_fraction_on'])}) | "
            f"{_fmt(aa['connections_off_eeg_r'])} ({_fmt_pct(aa['kept_fraction_off'])}) | "
            f"{_fmt(ab['connections_off_eeg_r'])} ({_fmt_pct(ab['kept_fraction_off'])}) | "
            f"{_fmt_wins(pa['connections_on_raw'])} | "
            f"{_fmt_wins(pa['connections_on_kept'])} | "
            f"{_fmt_wins(pa['connections_off_raw'])} | "
            f"{_fmt_wins(pa['connections_off_kept'])} |"
        )
        section_num += 1

    lines.extend(["", f"## {section_num}. Per-Subject Noise Ceilings", ""])
    lines.append("| subject | ceiling | source |")
    lines.append("| --- | ---: | --- |")
    for subj in loaded_subjects:
        cinfo = summary.get("ceilings", {}).get(subj, {})
        lines.append(
            f"| {subj} | {_fmt(cinfo.get('ceiling'))} | {cinfo.get('source', '')} |"
        )

    return "\n".join(lines) + "\n"


def _default_reused_specs() -> dict[str, dict[str, str]]:
    return {
        "vit_site": {
            "condition_key": CELL_VIT_SITE,
            "encoder": "dinov3_vits16",
            "pulse_mode": "site_pulse_transform",
        },
        "convnext_pca": {
            "condition_key": CELL_CONVNEXT_PCA,
            "encoder": "dinov3_convnext_tiny",
            "pulse_mode": "pca_minmax",
        },
    }


def _default_missing_specs() -> dict[str, dict[str, str]]:
    return {
        "vit_pca": {
            "condition_key": CELL_VIT_PCA,
            "encoder": "dinov3_vits16",
            "pulse_mode": "pca_minmax",
        },
        "convnext_site": {
            "condition_key": CELL_CONVNEXT_SITE,
            "encoder": "dinov3_convnext_tiny",
            "pulse_mode": "site_pulse_transform",
        },
    }


def run_round3a_2x2_experiment(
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
    round3a_carry_path: Path,
    device: str = "auto",
    on_checkpoint: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Execute the checkpointed k=64 2x2 packaging control (reusing 2 cells, running 2 missing cells)."""
    started = time.time()
    resolved_device = resolve_device(device)
    cfg_2x2 = config["round3a_2x2"]

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    spike_dir = results_dir / "round3a_2x2_spikes"
    spike_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = results_dir / "round3a_2x2_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    progress_path = results_dir / "round3a_2x2_progress.md"
    summary_path = results_dir / "round3a_2x2.json"
    gate_path = results_dir / "GATE3A_2X2.md"

    k = int(cfg_2x2.get("k", 64))
    n_sites = int(cfg_2x2.get("n_sites", 8))
    n_frames = int(cfg_2x2.get("n_frames", 8))
    stim_pad_indices = [int(p) for p in cfg_2x2.get("stim_pad_indices", PADS_K64)]
    pulse_amplitude = float(cfg_2x2.get("pulse_amplitude", 36.0))
    wiring_seeds = [int(v) for v in cfg_2x2.get("wiring_seeds", config["noise_wiring"]["seeds"])]
    noise_seeds = [int(v) for v in cfg_2x2.get("noise_seeds", config["adapter"]["audit_noise_seeds"])]
    record_mode = str(cfg_2x2.get("record_mode", "both"))
    alpha_grid = [float(a) for a in config["ridge"]["alpha_grid"]]
    default_alpha = float(config["ridge"]["alpha"])
    a10_usd_per_sec = float(config.get("adapter", {}).get("a10_usd_per_sec", 0.000275))
    finalists_cfg = dict(cfg_2x2["finalists"])

    reused_specs = dict(cfg_2x2.get("reused_cells") or _default_reused_specs())
    missing_specs = dict(cfg_2x2.get("missing_cells") or _default_missing_specs())

    # Step 1: Load and strictly validate the 2 reused cells from round3a_carry.json first.
    reused_conditions = load_and_validate_reused_cells(
        round3a_carry_path,
        reused_specs=reused_specs,
        expected_subjects=loaded_subjects,
        expected_wiring_seeds=wiring_seeds,
        expected_noise_seeds=noise_seeds,
        expected_pads=stim_pad_indices,
        expected_amplitude=pulse_amplitude,
        expected_k=k,
        expected_n_frames=n_frames,
        expected_n_sites=n_sites,
    )

    fit_idx_arr = np.asarray(fit_idx, dtype=np.int64)
    val_idx_arr = np.asarray(val_idx, dtype=np.int64)
    all_targets = _build_eeg_targets(loaded_subjects, train_windows, test_windows)

    n_seed_pairs = len(wiring_seeds) * len(noise_seeds)
    total_units = len(missing_specs) * (1 + 2 * n_seed_pairs)
    adapted_cb = _wrap_on_checkpoint(on_checkpoint)

    checkpoint_store = CheckpointStore(
        ckpt_dir,
        progress_path=progress_path,
        title="Round 3a 2x2 Packaging Control (k = 64) Progress",
        total_units=total_units,
        on_checkpoint=adapted_cb,
        metadata={
            "device": resolved_device,
            "k": k,
            "pulse_amplitude": pulse_amplitude,
            "n_subjects": len(loaded_subjects),
            "n_seed_pairs": n_seed_pairs,
            "reused_cells": list(reused_conditions.keys()),
            "computed_cells": [str(spec["condition_key"]) for spec in missing_specs.values()],
        },
    )

    # Step 2: Load raw 4D patch maps for both finalists and build all 4 train-only pulse matrices
    # so pulse geometry diagnostics are computed uniformly across all 4 cells.
    raw_feature_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _get_raw_features(enc_name: str) -> tuple[np.ndarray, np.ndarray]:
        if enc_name not in raw_feature_cache:
            raw_feature_cache[enc_name] = feature_loader(enc_name)
        return raw_feature_cache[enc_name]

    pulse_geometry: dict[str, dict[str, Any]] = {}
    missing_pulses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    missing_metas: dict[str, dict[str, Any]] = {}

    # Compute train-only pulse geometry for the 2 reused cells without re-simulating them.
    for cell_alias, spec in reused_specs.items():
        cond_key = str(spec["condition_key"])
        enc_name = str(spec["encoder"])
        pulse_mode = str(spec["pulse_mode"])
        tr_raw, te_raw = _get_raw_features(enc_name)
        tr_p, _te_p, _pmeta = build_finalist_pulses(
            enc_name,
            tr_raw,
            te_raw,
            k=k,
            config=config,
            pulse_mode=pulse_mode,
            n_frames=n_frames,
            n_sites=n_sites,
        )
        geom = compute_pulse_geometry_diagnostics(tr_p)
        pulse_geometry[cond_key] = geom
        reused_conditions[cond_key]["meta"]["pulse_geometry"] = geom
        print(
            f"[2x2 reused cell] {cond_key} ({enc_name}, {pulse_mode}) | "
            f"rank={geom['matrix_rank']}/{geom['n_dims']} eff_rank={geom['effective_rank']:.2f} "
            f"pad_corr={geom['mean_pairwise_pad_corr']:+.4f}",
            flush=True,
        )

    # Build train/test pulses + pulse geometry for the 2 missing cells.
    for cell_alias, spec in missing_specs.items():
        cond_key = str(spec["condition_key"])
        enc_name = str(spec["encoder"])
        pulse_mode = str(spec["pulse_mode"])
        fspec = finalists_cfg[enc_name]
        tr_raw, te_raw = _get_raw_features(enc_name)
        tr_p, te_p, pmeta = build_finalist_pulses(
            enc_name,
            tr_raw,
            te_raw,
            k=k,
            config=config,
            pulse_mode=pulse_mode,
            n_frames=n_frames,
            n_sites=n_sites,
        )
        geom = compute_pulse_geometry_diagnostics(tr_p)
        pulse_geometry[cond_key] = geom
        missing_pulses[cond_key] = (tr_p, te_p)
        missing_metas[cond_key] = {
            "condition_key": cond_key,
            "cell_alias": cell_alias,
            "encoder": enc_name,
            "family": str(fspec["family"]),
            "role": str(fspec.get("role", "")),
            "packaging": pulse_mode,
            "reused": False,
            "control": True,
            "k": k,
            "n_frames": n_frames,
            "n_sites": n_sites,
            "stim_pad_indices": list(stim_pad_indices),
            "pulse_amplitude": pulse_amplitude,
            "calibrate_amplitude": False,
            "pulse_transform": pmeta,
            "pulse_geometry": geom,
        }
        print(
            f"[2x2 missing cell] {cond_key} ({enc_name}, {pulse_mode}) | "
            f"rank={geom['matrix_rank']}/{geom['n_dims']} eff_rank={geom['effective_rank']:.2f} "
            f"pad_corr={geom['mean_pairwise_pad_corr']:+.4f}",
            flush=True,
        )

    # Step 3: Run ONLY the 2 missing cells (no-dish + 15 seeds x 2 recurrence modes = 31 units each -> 62 total).
    no_dish_store: dict[str, dict[str, dict[str, float]]] = {}
    dish_store: dict[tuple[str, str], list[dict[str, Any]]] = {}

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

                stem = f"{condition_key}_{recurrence_mode}_w{wiring}_n{noise_seed}"
                train_path = spike_dir / f"{stem}_train.npy"
                test_path = spike_dir / f"{stem}_test.npy"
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
                    "pulse_amplitude": pulse_amplitude,
                    "train_firing_rate": float(train_fire),
                    "test_firing_rate": float(test_fire),
                    "reused_spikes": bool(reused_spikes),
                    "cache_source": "round3a_2x2_cache",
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

    for spec in missing_specs.values():
        cond_key = str(spec["condition_key"])
        tr_p, te_p = missing_pulses[cond_key]
        _run_no_dish(cond_key, tr_p, te_p)
        for recurrent, mode in RECURRENCE_MODES:
            _run_dish_mode(cond_key, mode, recurrent, tr_p, te_p)

    # Step 4: Combine reused + newly computed conditions, compute 4 pairwise comparisons & 2x2 decomposition.
    computed_conditions: dict[str, dict[str, Any]] = {}
    for spec in missing_specs.values():
        cond_key = str(spec["condition_key"])
        computed_conditions[cond_key] = summarize_condition(
            missing_metas[cond_key],
            no_dish_store[cond_key],
            dish_store[(cond_key, "connections_on")],
            dish_store[(cond_key, "connections_off")],
            loaded_subjects,
            ceilings_resolved,
        )

    vit_site_key = str(reused_specs["vit_site"]["condition_key"])
    convnext_pca_key = str(reused_specs["convnext_pca"]["condition_key"])
    vit_pca_key = str(missing_specs["vit_pca"]["condition_key"])
    convnext_site_key = str(missing_specs["convnext_site"]["condition_key"])

    conditions: dict[str, dict[str, Any]] = {
        vit_site_key: reused_conditions[vit_site_key],
        vit_pca_key: computed_conditions[vit_pca_key],
        convnext_site_key: computed_conditions[convnext_site_key],
        convnext_pca_key: reused_conditions[convnext_pca_key],
    }

    comparisons: dict[str, dict[str, Any]] = {
        "arch_under_site": build_paired_comparison(
            name="arch_under_site",
            label="Architecture Effect under `site_pulse_transform` (`ViT_site − ConvNeXt_site`)",
            condition_a=vit_site_key,
            condition_b=convnext_site_key,
            conditions=conditions,
            loaded_subjects=loaded_subjects,
        ),
        "arch_under_pca": build_paired_comparison(
            name="arch_under_pca",
            label="Architecture Effect under `pca_minmax` (`ViT_pca − ConvNeXt_pca`)",
            condition_a=vit_pca_key,
            condition_b=convnext_pca_key,
            conditions=conditions,
            loaded_subjects=loaded_subjects,
        ),
        "packaging_within_vit": build_paired_comparison(
            name="packaging_within_vit",
            label="Packaging Effect within ViT (`ViT_site − ViT_pca`)",
            condition_a=vit_site_key,
            condition_b=vit_pca_key,
            conditions=conditions,
            loaded_subjects=loaded_subjects,
        ),
        "packaging_within_convnext": build_paired_comparison(
            name="packaging_within_convnext",
            label="Packaging Effect within ConvNeXt (`ConvNeXt_site − ConvNeXt_pca`)",
            condition_a=convnext_site_key,
            condition_b=convnext_pca_key,
            conditions=conditions,
            loaded_subjects=loaded_subjects,
        ),
    }

    decomposition = compute_2x2_decomposition(
        conditions,
        loaded_subjects,
        vit_site_key=vit_site_key,
        vit_pca_key=vit_pca_key,
        convnext_site_key=convnext_site_key,
        convnext_pca_key=convnext_pca_key,
    )
    verdict = classify_2x2_verdict(decomposition, comparisons)

    elapsed = time.time() - started
    final_payload: dict[str, Any] = {
        "experiment": "round3a_2x2",
        "status": "completed",
        "device": resolved_device,
        "window_ms": [
            float(config["eeg"]["window_start_ms"]),
            float(config["eeg"]["window_end_ms"]),
        ],
        "k": k,
        "n_sites": n_sites,
        "n_frames": n_frames,
        "stim_pad_indices": stim_pad_indices,
        "pulse_amplitude": pulse_amplitude,
        "wiring_seeds": wiring_seeds,
        "noise_seeds": noise_seeds,
        "record_mode": record_mode,
        "alpha_grid": alpha_grid,
        "round3a_carry_path": str(round3a_carry_path),
        "reused_cells": [vit_site_key, convnext_pca_key],
        "computed_cells": [vit_pca_key, convnext_site_key],
        "loaded_subjects": list(loaded_subjects),
        "excluded_subjects": list(excluded_subjects),
        "ceilings": ceilings_resolved,
        "pulse_geometry": pulse_geometry,
        "conditions": conditions,
        "comparisons": comparisons,
        "decomposition": decomposition,
        "verdict": verdict,
        "completed_units": len(checkpoint_store._completed_keys),
        "total_units": total_units,
        "seconds": elapsed,
        "gpu_cost_usd": elapsed * a10_usd_per_sec,
    }

    atomic_write_json(summary_path, final_payload)
    atomic_write_text(gate_path, render_gate3a_2x2_markdown(final_payload))
    checkpoint_store.finish(
        extra_sections=[
            "## Gate 3a 2×2 Final Verdict",
            "",
            f"- Driver: **{verdict['driver'].upper()}**",
            f"- Summary: {verdict['summary']}",
            f"- Artifacts: `{summary_path}` and `{gate_path}`",
        ]
    )
    return final_payload
