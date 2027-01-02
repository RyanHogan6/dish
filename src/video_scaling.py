"""Sheet-size and inhibition follow-up for the THINGS-EEG2 video benchmark.

The 16x16 dish stays the N=256 baseline. Larger sheets keep the same pads,
mean in-degree, and pulse amplitude unless connections_off firing leaves the
healthy band. Inhibition is calibrated on training clips only.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.checkpoint import CheckpointStore, atomic_write_json, atomic_write_text
from src.network import build_network
from src.video_benchmark import (
    no_dish_final_frame_features,
    resolve_git_commit,
    score_readout,
    simulate_continuous_clips,
    summarize_rows,
)

HEALTHY_FIRE = (0.15, 0.40)


def scaling_settings(config: dict[str, Any]) -> dict[str, Any]:
    raw = dict(config.get("video_scaling") or {})
    sizes = []
    for row in raw.get("sizes") or []:
        sizes.append(
            {
                "name": str(row["name"]),
                "n_neurons": int(row["n_neurons"]),
                "grid_rows": int(row["grid_rows"]),
                "grid_cols": int(row["grid_cols"]),
            }
        )
    if not sizes:
        raise ValueError("video_scaling.sizes must list the sheet geometries")
    fire_min = float(raw.get("fire_min", HEALTHY_FIRE[0]))
    fire_max = float(raw.get("fire_max", HEALTHY_FIRE[1]))
    present = {int(size["n_neurons"]) for size in sizes}
    listed_scores = [
        int(n)
        for n in raw.get(
            "score_sizes",
            [int(size["n_neurons"]) for size in sizes],
        )
    ]
    settings = {
        "sizes": sizes,
        "calibration_sizes": [
            int(n) for n in raw.get("calibration_sizes", [int(size["n_neurons"]) for size in sizes])
        ],
        "score_sizes": [n for n in listed_scores if n in present],
        "allow_failed_sizes": [int(n) for n in raw.get("allow_failed_sizes", [])],
        "w_inh_grid": [
            float(v)
            for v in raw.get(
                "w_inh_grid",
                [4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 32.0, 40.0, 48.0, 64.0, 80.0, 96.0],
            )
        ],
        "frac_exc_fallback": float(raw.get("frac_exc_fallback", 0.75)),
        "fire_min": fire_min,
        "fire_max": fire_max,
        "runaway_fire": float(raw.get("runaway_fire", 0.60)),
        "scale_1_fire_ratio_max": float(raw.get("scale_1_fire_ratio_max", 1.5)),
        "calibration_clips": int(raw.get("calibration_clips", 32)),
        "timing_frame_steps": int(raw.get("timing_frame_steps", 10)),
        "timing_tau_syn": float(raw.get("timing_tau_syn", 20.0)),
        "scored_conditions": [
            str(name)
            for name in raw.get(
                "scored_conditions",
                ["connections_off", "reset_connections_off", "scale_1.00"],
            )
        ],
        "extra_conditions_small_n": [
            str(name) for name in raw.get("extra_conditions_small_n", ["scale_0.50"])
        ],
        "small_n": [int(n) for n in raw.get("small_n", [256, 512])],
        "wiring_seeds": [int(v) for v in raw.get("wiring_seeds", [0, 1, 2])],
        "fallback_wiring_seeds_large_n": [
            int(v) for v in raw.get("fallback_wiring_seeds_large_n", [0])
        ],
        "hard_stop_seconds": float(raw.get("hard_stop_seconds", 5400)),
        "hard_stop_usd": float(raw.get("hard_stop_usd", 1.50)),
        "memory_limit_bytes": int(raw.get("memory_limit_bytes", 16 * 1024**3)),
        "smoke_clips": int(raw.get("smoke_clips", 32)),
        "batch_size_fallback": int(raw.get("batch_size_fallback", 64)),
    }
    return settings


def size_by_neurons(settings: dict[str, Any], n_neurons: int) -> dict[str, Any]:
    for row in settings["sizes"]:
        if int(row["n_neurons"]) == int(n_neurons):
            return row
    raise KeyError(f"No video_scaling size for N={n_neurons}")


def condition_spec(name: str) -> dict[str, Any]:
    if name == "connections_off" or name == "reset_connections_off":
        return {"name": name, "recurrent": False, "recurrent_scale": 0.0}
    if name.startswith("scale_"):
        scale = float(name.split("_", 1)[1])
        return {"name": name, "recurrent": True, "recurrent_scale": scale}
    raise KeyError(f"Unknown scaling condition {name}")


def apply_sheet(
    config: dict[str, Any],
    size: dict[str, Any],
    *,
    w_inh: float,
    frac_exc: float,
    pulse_amplitude: float,
    reference_abs_row_sum: float | None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    cfg = copy.deepcopy(config)
    cfg["dish"]["grid_rows"] = int(size["grid_rows"])
    cfg["dish"]["grid_cols"] = int(size["grid_cols"])
    cfg["dish"]["w_inh"] = float(w_inh)
    cfg["dish"]["frac_exc"] = float(frac_exc)
    cfg["dish"]["pulse_amplitude"] = float(pulse_amplitude)
    if reference_abs_row_sum is None:
        cfg["dish"].pop("reference_abs_row_sum", None)
    else:
        cfg["dish"]["reference_abs_row_sum"] = float(reference_abs_row_sum)
    if batch_size is not None:
        cfg["dish"]["batch_size"] = int(batch_size)
    n = int(cfg["dish"]["grid_rows"]) * int(cfg["dish"]["grid_cols"])
    if n != int(size["n_neurons"]):
        raise ValueError(f"Grid {size['grid_rows']}x{size['grid_cols']} != N={size['n_neurons']}")
    return cfg


def measure_wiring(config: dict[str, Any], wiring_seed: int = 0) -> dict[str, Any]:
    cfg = copy.deepcopy(config)
    cfg["seed"] = int(wiring_seed)
    cfg["dish"]["recurrent"] = True
    cfg["dish"]["recurrent_scale"] = 1.0
    dish = build_network(cfg)
    return {
        "n_neurons": int(dish.config.n_neurons),
        "n_exc": int(dish.n_exc),
        "n_pads": int(dish.coupling.shape[0]),
        "realized_mean_in_degree": float(dish.realized_mean_in_degree),
        "mean_abs_row_sum": float(dish.mean_abs_row_sum),
        "row_sum_scale": float(dish.row_sum_scale),
        "finite_weights": bool(np.isfinite(dish.W).all()),
    }


def _healthy(fire: float, settings: dict[str, Any]) -> bool:
    return float(settings["fire_min"]) <= float(fire) <= float(settings["fire_max"])


def _simulate_fire(
    pulses: np.ndarray,
    config: dict[str, Any],
    condition_name: str,
    *,
    device: str,
    timing: bool,
    settings: dict[str, Any],
) -> float:
    cond = condition_spec(condition_name)
    kwargs: dict[str, Any] = {
        "reset_between_frames": condition_name.startswith("reset_"),
    }
    if timing:
        kwargs["frame_steps"] = int(settings["timing_frame_steps"])
        kwargs["tau_syn"] = float(settings["timing_tau_syn"])
    _, fire = simulate_continuous_clips(
        pulses,
        config,
        cond,
        wiring_seed=0,
        noise_seed=int(config["video_benchmark"]["noise_seed"]),
        gap_ms=0,
        device=device,
        **kwargs,
    )
    return float(fire)


def retune_connections_off_amplitude(
    task_b_train: np.ndarray,
    config: dict[str, Any],
    settings: dict[str, Any],
    *,
    target_fire: float,
    device: str,
) -> dict[str, Any]:
    """Match connections_off fire to the N=256 target using training clips only."""
    n_cal = min(int(settings["calibration_clips"]), int(task_b_train.shape[0]))
    clips = np.asarray(task_b_train[:n_cal], dtype=np.float32)
    base_amp = float(config["dish"]["pulse_amplitude"])
    fire = _simulate_fire(
        clips, config, "connections_off", device=device, timing=False, settings=settings
    )
    if _healthy(fire, settings):
        return {
            "pulse_amplitude": base_amp,
            "connections_off_fire": float(fire),
            "retuned": False,
            "fit_split": "train",
            "n_calibration_clips": n_cal,
        }
    lo, hi = 4.0, max(base_amp, 4.0)
    chosen = base_amp
    matched = fire
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        trial = copy.deepcopy(config)
        trial["dish"]["pulse_amplitude"] = float(mid)
        matched = _simulate_fire(
            clips, trial, "connections_off", device=device, timing=False, settings=settings
        )
        chosen = float(mid)
        if abs(matched - target_fire) / max(target_fire, 1e-6) <= 0.15:
            break
        if matched > target_fire:
            hi = mid
        else:
            lo = mid
    return {
        "pulse_amplitude": float(chosen),
        "connections_off_fire": float(matched),
        "retuned": True,
        "fit_split": "train",
        "n_calibration_clips": n_cal,
        "target_fire": float(target_fire),
    }


def _candidate_passes(
    fires: dict[str, float],
    settings: dict[str, Any],
) -> bool:
    if not all(_healthy(fires[key], settings) for key in ("connections_off", "scale_1.00", "timing_scale_0.50")):
        return False
    off = float(fires["connections_off"])
    return float(fires["scale_1.00"]) <= float(settings["scale_1_fire_ratio_max"]) * off


def calibrate_inhibition_at_size(
    *,
    task_a_train: np.ndarray,
    task_b_train: np.ndarray,
    config: dict[str, Any],
    size: dict[str, Any],
    settings: dict[str, Any],
    reference_abs_row_sum: float | None,
    target_off_fire: float | None,
    frac_exc: float,
    device: str,
) -> dict[str, Any]:
    n_cal = min(int(settings["calibration_clips"]), int(task_b_train.shape[0]), int(task_a_train.shape[0]))
    task_b = np.asarray(task_b_train[:n_cal], dtype=np.float32)
    task_a = np.asarray(task_a_train[:n_cal], dtype=np.float32)
    base = apply_sheet(
        config,
        size,
        w_inh=float(config["dish"]["w_inh"]),
        frac_exc=float(frac_exc),
        pulse_amplitude=float(config["dish"]["pulse_amplitude"]),
        reference_abs_row_sum=reference_abs_row_sum,
    )
    amplitude = {
        "pulse_amplitude": float(base["dish"]["pulse_amplitude"]),
        "retuned": False,
        "fit_split": "train",
    }
    if target_off_fire is not None:
        amplitude = retune_connections_off_amplitude(
            task_b,
            base,
            settings,
            target_fire=float(target_off_fire),
            device=device,
        )
        base["dish"]["pulse_amplitude"] = float(amplitude["pulse_amplitude"])

    trials = []
    chosen = None
    for w_inh in settings["w_inh_grid"]:
        trial_cfg = copy.deepcopy(base)
        trial_cfg["dish"]["w_inh"] = float(w_inh)
        fires = {
            "connections_off": _simulate_fire(
                task_b, trial_cfg, "connections_off", device=device, timing=False, settings=settings
            ),
            "scale_1.00": _simulate_fire(
                task_b, trial_cfg, "scale_1.00", device=device, timing=False, settings=settings
            ),
            "timing_scale_0.50": _simulate_fire(
                task_a, trial_cfg, "scale_0.50", device=device, timing=True, settings=settings
            ),
        }
        passed = _candidate_passes(fires, settings)
        trials.append({"w_inh": float(w_inh), "fires": fires, "passed": passed})
        if passed and chosen is None:
            chosen = float(w_inh)
    return {
        "n_neurons": int(size["n_neurons"]),
        "frac_exc": float(frac_exc),
        "w_inh": chosen,
        "passed": chosen is not None,
        "amplitude": amplitude,
        "trials": trials,
        "fit_split": "train",
        "n_calibration_clips": n_cal,
        "wiring": measure_wiring(base),
    }


def sizes_requiring_calibration(settings: dict[str, Any]) -> list[int]:
    """Calibrate the sizes named for this run, including a failed baseline."""
    present = [int(size["n_neurons"]) for size in settings["sizes"]]
    listed = [int(n) for n in settings.get("calibration_sizes") or present]
    ordered: list[int] = []
    for n in listed:
        if n in present and n not in ordered:
            ordered.append(n)
    return ordered


def sizes_to_score(settings: dict[str, Any]) -> list[int]:
    """Sizes that may receive Task A/B scores after a passing calibration."""
    present = [int(size["n_neurons"]) for size in settings["sizes"]]
    listed = [int(n) for n in settings.get("score_sizes") or present]
    return [n for n in listed if n in present]


def sizes_required_to_pass(settings: dict[str, Any]) -> list[int]:
    """A scored size must calibrate. A failed baseline may be recorded and skipped."""
    allowed_fail = {int(n) for n in settings.get("allow_failed_sizes") or []}
    return [n for n in sizes_to_score(settings) if n not in allowed_fail]


def missing_required_calibrations(
    inhibition: dict[str, Any],
    calibration: dict[int, dict[str, Any]],
    settings: dict[str, Any],
) -> list[int]:
    missing = []
    for n in sizes_required_to_pass(settings):
        if inhibition.get("w_inh_by_n", {}).get(str(n)) is None or int(n) not in calibration:
            missing.append(int(n))
    return missing


def choose_inhibition(
    per_size: dict[int, dict[str, Any]],
    settings: dict[str, Any],
) -> dict[str, Any]:
    score_sizes = sizes_to_score(settings) or sizes_requiring_calibration(settings)
    recorded = sizes_requiring_calibration(settings)
    shared = None
    if score_sizes and all(n in per_size for n in score_sizes):
        for w_inh in settings["w_inh_grid"]:
            if all(
                any(
                    abs(float(trial["w_inh"]) - float(w_inh)) < 1e-9 and trial["passed"]
                    for trial in per_size[n]["trials"]
                )
                for n in score_sizes
            ):
                shared = float(w_inh)
                break
    by_n = {}
    for n in recorded:
        row = per_size.get(n) or {}
        by_n[str(n)] = row.get("w_inh")
    if shared is not None:
        for n in score_sizes:
            by_n[str(n)] = shared
        return {
            "mode": "shared",
            "w_inh_by_n": by_n,
            "shared_w_inh": shared,
        }
    return {"mode": "per_size", "w_inh_by_n": by_n, "shared_w_inh": None}


def evaluate_scaling_checks(report: dict[str, Any]) -> dict[str, Any]:
    settings = report.get("settings") or {}
    fire_min = float(settings.get("fire_min", 0.15))
    fire_max = float(settings.get("fire_max", 0.40))
    checks: list[dict[str, Any]] = []
    commit = str(report.get("git_commit") or "")
    checks.append(
        {
            "name": "provenance",
            "status": "pass" if commit and commit != "unknown" else "fail",
            "detail": f"git commit `{commit or 'missing'}`",
        }
    )
    balance = report.get("task_b_balance") or {}
    sizes = report.get("sizes") or {}
    direction_wins: list[str] = []
    memory_wins: list[str] = []
    healthy_sizes: list[str] = []
    best_t1 = None
    for n_key, block in sizes.items():
        task_b = block.get("task_b") or {}
        task_a = block.get("task_a_timing") or {}
        no_dish = task_b.get("no_dish")
        off = task_b.get("connections_off")
        reset = task_b.get("reset_connections_off")
        if no_dish is None or off is None or reset is None:
            checks.append(
                {
                    "name": f"n{n_key}_controls",
                    "status": "incomplete",
                    "detail": "missing no_dish, connections_off, or reset_connections_off",
                }
            )
            continue
        balance_ok = bool(balance.get("balanced")) and abs(float(no_dish["acc_direction"]) - 0.25) <= 0.04
        reset_ok = float(reset["acc_direction"]) <= 0.30
        checks.append(
            {
                "name": f"n{n_key}_balance_reset",
                "status": "pass" if balance_ok and reset_ok else "fail",
                "detail": (
                    f"balanced={balance.get('balanced')}, no_dish direction={no_dish['acc_direction']}, "
                    f"reset direction={reset['acc_direction']}"
                ),
            }
        )
        recurrent_names = [name for name in task_b if name.startswith("scale_")]
        fires_ok = True
        runaway = []
        for name in recurrent_names:
            fire_b = task_b[name].get("mean_firing")
            fire_a = (task_a.get(name) or {}).get("mean_firing")
            for label, fire in (("task_b", fire_b), ("task_a", fire_a)):
                if fire is None:
                    continue
                if float(fire) > 0.60:
                    runaway.append(f"{name} {label} fire {float(fire):.4f}")
                if not (fire_min <= float(fire) <= fire_max):
                    fires_ok = False
        if "scale_1.00" in task_b and off.get("mean_firing") is not None:
            ratio_ok = float(task_b["scale_1.00"]["mean_firing"]) <= 1.5 * float(off["mean_firing"])
        else:
            ratio_ok = False
        healthy = fires_ok and ratio_ok and not runaway
        if healthy:
            healthy_sizes.append(str(n_key))
        checks.append(
            {
                "name": f"n{n_key}_healthy_fire",
                "status": "pass" if healthy else "fail",
                "detail": "healthy" if healthy else ("; ".join(runaway) or "fire outside 0.15-0.40 or scale_1 ratio"),
            }
        )
        won_dir = False
        for name in recurrent_names:
            row = task_b[name]
            fire = row.get("mean_firing")
            if fire is None or not (fire_min <= float(fire) <= fire_max) or float(fire) > 0.60:
                continue
            if float(row["acc_identity"]) < float(off["acc_identity"]) - 0.05:
                continue
            if float(row["acc_direction"]) < float(off["acc_direction"]) + 0.05:
                continue
            if float(row["acc_direction"]) < float(reset["acc_direction"]) + 0.05:
                continue
            won_dir = True
            direction_wins.append(f"n{n_key}:{name}")
        checks.append(
            {
                "name": f"n{n_key}_task_b_recurrence",
                "status": "pass" if won_dir else "fail",
                "detail": "direction win" if won_dir else "recurrence did not earn Task B direction",
            }
        )
        off_a = task_a.get("connections_off")
        won_mem = False
        t1_vals = []
        if off_a is not None:
            for name in recurrent_names:
                row = task_a.get(name)
                if row is None:
                    continue
                t1_vals.append(float(row["acc_t1"]))
                fire = row.get("mean_firing")
                if fire is None or not (fire_min <= float(fire) <= fire_max):
                    continue
                if abs(float(row["acc_t"]) - float(off_a["acc_t"])) > 0.08:
                    continue
                if float(row["acc_t1"]) >= 0.20 and float(row["acc_t1"]) >= float(off_a["acc_t1"]) + 0.04:
                    won_mem = True
                    memory_wins.append(f"n{n_key}:{name}")
        if t1_vals:
            best_t1 = max(t1_vals) if best_t1 is None else max(best_t1, max(t1_vals))
        checks.append(
            {
                "name": f"n{n_key}_task_a_memory",
                "status": "pass" if won_mem else "fail",
                "detail": "1-back win" if won_mem else "no timing-arm scale earned a 1-back win",
            }
        )

    calibration = report.get("calibration") or {}
    for n in settings.get("allow_failed_sizes") or []:
        row = calibration.get(str(n)) or calibration.get(n) or {}
        passed = bool(row.get("passed"))
        checks.append(
            {
                "name": f"n{n}_calibration",
                "status": "pass" if passed else "fail",
                "detail": (
                    "baseline calibrated"
                    if passed
                    else "baseline failed calibration and was not scored"
                ),
            }
        )
    for n in sizes_required_to_pass(settings) if settings.get("sizes") else []:
        row = calibration.get(str(n)) or calibration.get(n) or {}
        passed = bool(row.get("passed")) and row.get("w_inh") is not None
        checks.append(
            {
                "name": f"n{n}_calibration",
                "status": "pass" if passed else "fail",
                "detail": "scored size calibrated" if passed else "scored size did not calibrate",
            }
        )

    larger_win = any(not item.startswith("n256:") for item in direction_wins + memory_wins)
    if report.get("status") == "stopped_calibration":
        size_detail = "calibration did not restore the healthy firing band"
        size_status = "fail"
    elif larger_win:
        size_detail = "a sheet larger than 256 earned a video win"
        size_status = "pass"
    elif healthy_sizes and not direction_wins and not memory_wins:
        size_detail = "balanced inhibition stopped the runaway, and recurrence still did not earn the video tasks"
        size_status = "fail"
    else:
        size_detail = "no sheet larger than 256 earned a Task B direction win or a Task A 1-back win"
        size_status = "fail"
    checks.append({"name": "size_claim", "status": size_status, "detail": size_detail})

    seconds = float(report.get("seconds") or 0.0)
    cost = float(report.get("gpu_cost_usd") or 0.0)
    hard_s = float(settings.get("hard_stop_seconds", 5400))
    hard_usd = float(settings.get("hard_stop_usd", 1.50))
    checks.append(
        {
            "name": "budget",
            "status": "pass" if seconds <= hard_s and cost <= hard_usd else "fail",
            "detail": f"elapsed {seconds:.1f} s, estimated cost ${cost:.4f}",
        }
    )
    return {
        "checks": checks,
        "direction_wins": direction_wins,
        "memory_wins": memory_wins,
        "healthy_sizes": healthy_sizes,
        "larger_n_win": larger_win,
        "best_timing_t1": best_t1,
        "stop_for_sample_count": bool(
            best_t1 is not None and best_t1 <= 0.15 and healthy_sizes and not memory_wins
        ),
    }


def _fmt_fire(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value):.4f}"


def render_scaling_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# THINGS-EEG2 video scaling and inhibition",
        "",
        "The continuous main comparison carries dish state across video frames.",
        "Reset controls reinitialize state at later frame boundaries.",
        "Readouts use the final frame's spike window only.",
        "",
        f"- Status: **{report['status']}**",
        f"- Git commit: `{report['git_commit']}`",
        f"- Elapsed: `{report['seconds']:.1f} s` | estimated A10 cost `${report['gpu_cost_usd']:.4f}`",
        f"- Inhibition mode: `{(report.get('inhibition') or {}).get('mode')}`",
        f"- frac_exc: `{report.get('frac_exc')}`",
        f"- frac_exc fallback used: `{report.get('frac_fallback_used')}`",
        "",
    ]
    calibration = report.get("calibration") or {}
    if calibration:
        lines.extend(["## Calibration", ""])
        for n_key, row in calibration.items():
            amp = (row.get("amplitude") or {}).get("pulse_amplitude")
            lines.extend(
                [
                    f"### N = {n_key}",
                    "",
                    f"- passed: `{row.get('passed')}`",
                    f"- chosen w_inh: `{row.get('w_inh')}`",
                    f"- pulse amplitude: `{amp}`",
                    "",
                    "| w_inh | connections_off | scale_1.00 | timing_scale_0.50 | passed |",
                    "| ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for trial in row.get("trials") or []:
                fires = trial.get("fires") or {}
                lines.append(
                    "| {w} | {off} | {s1} | {timing} | {passed} |".format(
                        w=trial.get("w_inh"),
                        off=_fmt_fire(fires.get("connections_off")),
                        s1=_fmt_fire(fires.get("scale_1.00")),
                        timing=_fmt_fire(fires.get("timing_scale_0.50")),
                        passed=trial.get("passed"),
                    )
                )
            lines.append("")
    skipped = report.get("skipped_sizes") or {}
    if skipped:
        lines.extend(["## Skipped sizes", ""])
        for n_key, row in skipped.items():
            lines.append(
                f"- N = {n_key}: `{row.get('reason')}`; Task A/B were not scored"
            )
        lines.append("")
    for n_key, block in (report.get("sizes") or {}).items():
        lines.extend(
            [
                f"## N = {n_key}",
                "",
                f"- Grid: `{block.get('grid_rows')} x {block.get('grid_cols')}`",
                f"- w_inh: `{block.get('w_inh')}`",
                f"- frac_exc: `{block.get('frac_exc')}`",
                f"- pulse amplitude: `{block.get('pulse_amplitude')}`",
                f"- mean in-degree: `{block.get('realized_mean_in_degree')}`",
                f"- row-sum scale: `{block.get('row_sum_scale')}`",
                "",
                "| task | condition | metric | value | fire |",
                "| --- | --- | --- | ---: | ---: |",
            ]
        )
        for name, row in (block.get("task_a_timing") or {}).items():
            fire = row.get("mean_firing")
            fire_s = f"{fire:.4f}" if fire is not None else "—"
            lines.append(
                f"| A timing | `{name}` | t / t-1 / t-2 | "
                f"{row['acc_t']:.3f} / {row['acc_t1']:.3f} / {row['acc_t2']:.3f} | {fire_s} |"
            )
        for name, row in (block.get("task_b") or {}).items():
            fire = row.get("mean_firing")
            fire_s = f"{fire:.4f}" if fire is not None else "—"
            lines.append(
                f"| B | `{name}` | dir / quad / id | "
                f"{row['acc_direction']:.3f} / {row['acc_quadrant']:.3f} / {row['acc_identity']:.3f} | {fire_s} |"
            )
        lines.append("")
    verdict = report.get("checks") or {}
    lines.extend(["## Pass/fail checks", ""])
    for row in verdict.get("checks", []):
        lines.append(f"- `{row['name']}`: **{row['status']}** — {row['detail']}")
    if verdict.get("stop_for_sample_count"):
        lines.append("- Stop: timing-arm t-1 stayed ≤ 0.15 after firing was healthy. Next lever is sample count.")
    lines.extend(
        [
            "",
            "## Protocol notes",
            "",
            "- Photos are real THINGS-EEG2 training images.",
            "- Inhibition, amplitude correction, pulse transforms, and ridge readouts use training clips only.",
            "- Weights are not scaled by 1/sqrt(N). Row-sum correction applies only when clipping moves the mean absolute row sum by more than 10% from N=256.",
            "- The finished video benchmark results are not overwritten.",
        ]
    )
    return "\n".join(lines) + "\n"


def _score_task_a(Xtr, ytr, Xte, yte, n_concepts, alpha_grid, cv_folds, seed):
    return {
        "acc_t": score_readout(Xtr, ytr["t"], Xte, yte["t"], n_concepts, alpha_grid, cv_folds, seed),
        "acc_t1": score_readout(Xtr, ytr["t1"], Xte, yte["t1"], n_concepts, alpha_grid, cv_folds, seed + 1),
        "acc_t2": score_readout(Xtr, ytr["t2"], Xte, yte["t2"], n_concepts, alpha_grid, cv_folds, seed + 2),
    }


def run_video_scaling_from_pulses(
    config: dict[str, Any],
    *,
    task_a_train: np.ndarray,
    task_a_test: np.ndarray,
    task_a_train_labels: dict[str, np.ndarray],
    task_a_test_labels: dict[str, np.ndarray],
    task_b_train: np.ndarray,
    task_b_test: np.ndarray,
    task_b_train_labels: dict[str, np.ndarray],
    task_b_test_labels: dict[str, np.ndarray],
    results_dir: Path,
    device: str = "auto",
    git_commit: str | None = None,
    protocol_extra: dict[str, Any] | None = None,
    on_checkpoint: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    settings = scaling_settings(config)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    commit = resolve_git_commit(git_commit, Path(config.get("_root", ".")))
    started = time.time()
    vb = config["video_benchmark"]
    alpha_grid = [float(a) for a in config["ridge"]["alpha_grid"]]
    cv_folds = int(vb["cv_folds"])
    n_concepts = int(vb["n_concepts"])
    noise_seed = int(vb["noise_seed"])
    base_frac = float(config["dish"]["frac_exc"])
    base_amp = float(config["dish"]["pulse_amplitude"])

    size_256 = size_by_neurons(settings, 256)
    ref_cfg = apply_sheet(
        config,
        size_256,
        w_inh=float(config["dish"]["w_inh"]),
        frac_exc=base_frac,
        pulse_amplitude=base_amp,
        reference_abs_row_sum=None,
    )
    reference = measure_wiring(ref_cfg)
    reference_row_sum = float(reference["mean_abs_row_sum"])

    n_cal = min(settings["calibration_clips"], int(task_b_train.shape[0]))
    target_off_fire = _simulate_fire(
        np.asarray(task_b_train[:n_cal]),
        ref_cfg,
        "connections_off",
        device=device,
        timing=False,
        settings=settings,
    )

    def _calibrate(frac_exc: float) -> dict[int, dict[str, Any]]:
        out: dict[int, dict[str, Any]] = {}
        for n in sizes_requiring_calibration(settings):
            size = size_by_neurons(settings, int(n))
            ref = None if int(n) == 256 else reference_row_sum
            target = None if int(n) == 256 else float(target_off_fire)
            out[int(n)] = calibrate_inhibition_at_size(
                task_a_train=task_a_train,
                task_b_train=task_b_train,
                config=config,
                size=size,
                settings=settings,
                reference_abs_row_sum=ref,
                target_off_fire=target,
                frac_exc=frac_exc,
                device=device,
            )
        return out

    calibration = _calibrate(base_frac)
    inhibition = choose_inhibition(calibration, settings)
    frac_exc = base_frac
    frac_fallback_used = False
    failed_score_sizes = [
        n
        for n in sizes_to_score(settings)
        if (calibration.get(int(n)) or {}).get("w_inh") is None
    ]
    if failed_score_sizes:
        calibration = _calibrate(float(settings["frac_exc_fallback"]))
        inhibition = choose_inhibition(calibration, settings)
        frac_exc = float(settings["frac_exc_fallback"])
        frac_fallback_used = True
    calibration_failed = bool(missing_required_calibrations(inhibition, calibration, settings))
    skipped_sizes = {}
    for n in sizes_requiring_calibration(settings):
        row = calibration.get(int(n)) or {}
        if int(n) not in sizes_to_score(settings) or row.get("w_inh") is None:
            skipped_sizes[str(n)] = {
                "reason": "calibration_failed" if row.get("w_inh") is None else "not_scored",
                "passed": bool(row.get("passed")),
                "w_inh": row.get("w_inh"),
            }
    if calibration_failed:
        elapsed = time.time() - started
        report = {
            "experiment": "video_scaling",
            "status": "stopped_calibration",
            "git_commit": commit,
            "settings": settings,
            "reference_wiring": reference,
            "calibration": {str(k): v for k, v in calibration.items()},
            "inhibition": inhibition,
            "frac_exc": frac_exc,
            "frac_fallback_used": frac_fallback_used,
            "skipped_sizes": skipped_sizes,
            "sizes": {},
            "task_b_balance": (protocol_extra or {}).get("task_b_balance", {}),
            "seconds": float(elapsed),
            "gpu_cost_usd": float(elapsed * float(vb.get("a10_usd_per_sec", 0.000275))),
        }
        report["checks"] = evaluate_scaling_checks(report)
        atomic_write_json(results_dir / "video_scaling.json", report)
        atomic_write_text(results_dir / "VIDEO_SCALING.md", render_scaling_markdown(report))
        return report

    if inhibition.get("shared_w_inh") is not None:
        for n in sizes_to_score(settings):
            inhibition["w_inh_by_n"][str(n)] = float(inhibition["shared_w_inh"])

    missing = missing_required_calibrations(inhibition, calibration, settings)
    if missing:
        elapsed = time.time() - started
        report = {
            "experiment": "video_scaling",
            "status": "stopped_calibration",
            "git_commit": commit,
            "settings": settings,
            "reference_wiring": reference,
            "calibration": {str(k): v for k, v in calibration.items()},
            "inhibition": inhibition,
            "frac_exc": frac_exc,
            "frac_fallback_used": frac_fallback_used,
            "skipped_sizes": skipped_sizes,
            "sizes": {},
            "task_b_balance": (protocol_extra or {}).get("task_b_balance", {}),
            "seconds": float(elapsed),
            "gpu_cost_usd": float(elapsed * float(vb.get("a10_usd_per_sec", 0.000275))),
        }
        report["checks"] = evaluate_scaling_checks(report)
        atomic_write_json(results_dir / "video_scaling.json", report)
        atomic_write_text(results_dir / "VIDEO_SCALING.md", render_scaling_markdown(report))
        return report

    smoke = _run_n2048_smoke(
        config,
        settings,
        task_b_train,
        inhibition,
        frac_exc,
        reference_row_sum,
        float(target_off_fire),
        device,
    )
    wirings_large = list(settings["wiring_seeds"])
    batch_size = int(config["dish"]["batch_size"])
    if smoke.get("fallback"):
        wirings_large = list(settings["fallback_wiring_seeds_large_n"])
        batch_size = int(settings["batch_size_fallback"])

    store = CheckpointStore(
        results_dir / "checkpoints",
        progress_path=results_dir / "progress.md",
        title="Video scaling progress",
        total_units=1,
        metadata={"git_commit": commit},
    )
    size_reports: dict[str, Any] = {}
    score_sizes = set(sizes_to_score(settings))
    for size in settings["sizes"]:
        n = int(size["n_neurons"])
        if n not in score_sizes:
            continue
        chosen = inhibition["w_inh_by_n"].get(str(n))
        if chosen is None:
            skipped_sizes[str(n)] = {
                "reason": "calibration_failed",
                "passed": False,
                "w_inh": None,
            }
            continue
        w_inh = float(chosen)
        sheet = apply_sheet(
            config,
            size,
            w_inh=w_inh,
            frac_exc=frac_exc,
            pulse_amplitude=base_amp,
            reference_abs_row_sum=None if n == 256 else reference_row_sum,
            batch_size=batch_size if n >= 1024 else None,
        )
        if n != 256:
            amp = retune_connections_off_amplitude(
                task_b_train,
                sheet,
                settings,
                target_fire=float(target_off_fire),
                device=device,
            )
            sheet["dish"]["pulse_amplitude"] = float(amp["pulse_amplitude"])
        else:
            amp = {
                "pulse_amplitude": base_amp,
                "retuned": False,
                "fit_split": "train",
            }
        wiring = measure_wiring(sheet)
        wirings = settings["wiring_seeds"] if n in settings["small_n"] else wirings_large
        conditions = list(settings["scored_conditions"])
        if n in settings["small_n"]:
            conditions.extend(settings["extra_conditions_small_n"])
        task_a_rows: dict[str, list[dict[str, Any]]] = {}
        task_b_rows: dict[str, list[dict[str, Any]]] = {}
        names = ["no_dish", *conditions]
        for name in names:
            for wiring_seed in (["none"] if name == "no_dish" else wirings):
                if time.time() - started > settings["hard_stop_seconds"]:
                    break
                key = f"n{n}_{name}_w{wiring_seed}"
                if store.has(key):
                    payload = store.load(key)
                else:
                    payload = _score_condition(
                        name=name,
                        sheet=sheet,
                        settings=settings,
                        task_a_train=task_a_train,
                        task_a_test=task_a_test,
                        task_a_train_labels=task_a_train_labels,
                        task_a_test_labels=task_a_test_labels,
                        task_b_train=task_b_train,
                        task_b_test=task_b_test,
                        task_b_train_labels=task_b_train_labels,
                        task_b_test_labels=task_b_test_labels,
                        wiring_seed=wiring_seed,
                        noise_seed=noise_seed,
                        n_concepts=n_concepts,
                        alpha_grid=alpha_grid,
                        cv_folds=cv_folds,
                        seed=int(config["seed"]),
                        device=device,
                    )
                    store.save(key, payload, progress_summary=payload["summary"])
                    if on_checkpoint is not None:
                        on_checkpoint({"key": key})
                task_a_rows.setdefault(name, []).append(payload["task_a"])
                task_b_rows.setdefault(name, []).append(payload["task_b"])
        size_reports[str(n)] = {
            "grid_rows": int(size["grid_rows"]),
            "grid_cols": int(size["grid_cols"]),
            "w_inh": w_inh,
            "frac_exc": frac_exc,
            "pulse_amplitude": float(sheet["dish"]["pulse_amplitude"]),
            "amplitude": amp,
            "realized_mean_in_degree": wiring["realized_mean_in_degree"],
            "mean_abs_row_sum": wiring["mean_abs_row_sum"],
            "row_sum_scale": wiring["row_sum_scale"],
            "wiring_seeds": list(wirings),
            "task_a_timing": _summarize_task_a(task_a_rows),
            "task_b": _summarize_task_b(task_b_rows),
        }

    elapsed = time.time() - started
    report = {
        "experiment": "video_scaling",
        "status": "completed",
        "git_commit": commit,
        "settings": settings,
        "reference_wiring": reference,
        "calibration": {str(k): v for k, v in calibration.items()},
        "inhibition": inhibition,
        "frac_exc": frac_exc,
        "frac_fallback_used": frac_fallback_used,
        "skipped_sizes": skipped_sizes,
        "smoke": smoke,
        "sizes": size_reports,
        "task_b_balance": (protocol_extra or {}).get("task_b_balance", {}),
        "protocol_extra": protocol_extra or {},
        "seconds": float(elapsed),
        "gpu_cost_usd": float(elapsed * float(vb.get("a10_usd_per_sec", 0.000275))),
    }
    report["checks"] = evaluate_scaling_checks(report)
    atomic_write_json(results_dir / "video_scaling.json", report)
    atomic_write_text(results_dir / "VIDEO_SCALING.md", render_scaling_markdown(report))
    store.finish()
    if on_checkpoint is not None:
        on_checkpoint({"final": True})
    return report


def _summarize_task_a(rows_by_name: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    out = {}
    for name, rows in rows_by_name.items():
        summary = summarize_rows(rows, ["acc_t", "acc_t1", "acc_t2"])
        fires = [float(r["mean_firing"]) for r in rows if r.get("mean_firing") is not None]
        summary["mean_firing"] = float(np.mean(fires)) if fires else None
        out[name] = summary
    return out


def _summarize_task_b(rows_by_name: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    out = {}
    for name, rows in rows_by_name.items():
        summary = summarize_rows(rows, ["acc_direction", "acc_quadrant", "acc_identity"])
        fires = [float(r["mean_firing"]) for r in rows if r.get("mean_firing") is not None]
        summary["mean_firing"] = float(np.mean(fires)) if fires else None
        out[name] = summary
    return out


def _score_condition(**kwargs: Any) -> dict[str, Any]:
    name = kwargs["name"]
    sheet = kwargs["sheet"]
    settings = kwargs["settings"]
    device = kwargs["device"]
    timing_kwargs = {
        "frame_steps": int(settings["timing_frame_steps"]),
        "tau_syn": float(settings["timing_tau_syn"]),
    }
    if name == "no_dish":
        Xtr_a = no_dish_final_frame_features(kwargs["task_a_train"])
        Xte_a = no_dish_final_frame_features(kwargs["task_a_test"])
        Xtr_b = no_dish_final_frame_features(kwargs["task_b_train"])
        Xte_b = no_dish_final_frame_features(kwargs["task_b_test"])
        fire_a = None
        fire_b = None
    else:
        cond = condition_spec(name)
        reset = name.startswith("reset_")
        wiring = int(kwargs["wiring_seed"])
        Xtr_a, fire_tr_a = simulate_continuous_clips(
            kwargs["task_a_train"], sheet, cond, wiring, kwargs["noise_seed"], 0,
            device=device, reset_between_frames=reset, **timing_kwargs,
        )
        Xte_a, fire_te_a = simulate_continuous_clips(
            kwargs["task_a_test"], sheet, cond, wiring, kwargs["noise_seed"] + 1_000_000, 0,
            device=device, reset_between_frames=reset, **timing_kwargs,
        )
        Xtr_b, fire_tr_b = simulate_continuous_clips(
            kwargs["task_b_train"], sheet, cond, wiring, kwargs["noise_seed"], 0,
            device=device, reset_between_frames=reset,
        )
        Xte_b, fire_te_b = simulate_continuous_clips(
            kwargs["task_b_test"], sheet, cond, wiring, kwargs["noise_seed"] + 1_000_000, 0,
            device=device, reset_between_frames=reset,
        )
        fire_a = 0.5 * (fire_tr_a + fire_te_a)
        fire_b = 0.5 * (fire_tr_b + fire_te_b)
    seed = int(kwargs["seed"]) + (0 if kwargs["wiring_seed"] == "none" else int(kwargs["wiring_seed"]) * 31)
    scored_a = _score_task_a(
        Xtr_a, kwargs["task_a_train_labels"], Xte_a, kwargs["task_a_test_labels"],
        kwargs["n_concepts"], kwargs["alpha_grid"], kwargs["cv_folds"], seed,
    )
    scored_b = {
        "acc_direction": score_readout(
            Xtr_b, kwargs["task_b_train_labels"]["direction"], Xte_b, kwargs["task_b_test_labels"]["direction"],
            4, kwargs["alpha_grid"], kwargs["cv_folds"], seed,
        ),
        "acc_quadrant": score_readout(
            Xtr_b, kwargs["task_b_train_labels"]["quadrant"], Xte_b, kwargs["task_b_test_labels"]["quadrant"],
            4, kwargs["alpha_grid"], kwargs["cv_folds"], seed + 1,
        ),
        "acc_identity": score_readout(
            Xtr_b, kwargs["task_b_train_labels"]["identity"], Xte_b, kwargs["task_b_test_labels"]["identity"],
            kwargs["n_concepts"], kwargs["alpha_grid"], kwargs["cv_folds"], seed + 2,
        ),
    }
    return {
        "task_a": {
            "acc_t": scored_a["acc_t"]["accuracy"],
            "acc_t1": scored_a["acc_t1"]["accuracy"],
            "acc_t2": scored_a["acc_t2"]["accuracy"],
            "mean_firing": fire_a,
            "n_features": int(Xtr_a.shape[1]),
        },
        "task_b": {
            "acc_direction": scored_b["acc_direction"]["accuracy"],
            "acc_quadrant": scored_b["acc_quadrant"]["accuracy"],
            "acc_identity": scored_b["acc_identity"]["accuracy"],
            "mean_firing": fire_b,
            "n_features": int(Xtr_b.shape[1]),
        },
        "summary": f"{name} scored",
    }


def _run_n2048_smoke(
    config: dict[str, Any],
    settings: dict[str, Any],
    task_b_train: np.ndarray,
    inhibition: dict[str, Any],
    frac_exc: float,
    reference_row_sum: float,
    target_off_fire: float,
    device: str,
) -> dict[str, Any]:
    scored = sizes_to_score(settings)
    if not scored:
        return {"skipped": True, "fallback": False}
    largest = max(scored)
    size = size_by_neurons(settings, largest)
    w_inh = inhibition["w_inh_by_n"].get(str(largest)) or inhibition.get("shared_w_inh")
    if w_inh is None:
        for n in reversed(scored):
            w_inh = inhibition["w_inh_by_n"].get(str(n))
            if w_inh is not None:
                break
    if w_inh is None:
        w_inh = inhibition["w_inh_by_n"].get("256") or float(config["dish"]["w_inh"])
    sheet = apply_sheet(
        config,
        size,
        w_inh=float(w_inh),
        frac_exc=float(frac_exc),
        pulse_amplitude=float(config["dish"]["pulse_amplitude"]),
        reference_abs_row_sum=reference_row_sum,
    )
    n_smoke = min(int(settings["smoke_clips"]), int(task_b_train.shape[0]))
    clips = np.asarray(task_b_train[:n_smoke], dtype=np.float32)
    peak = None
    if str(device) in {"cuda", "auto"}:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
    t0 = time.time()
    _simulate_fire(clips, sheet, "connections_off", device=device, timing=False, settings=settings)
    _simulate_fire(clips, sheet, "scale_1.00", device=device, timing=False, settings=settings)
    elapsed = time.time() - t0
    try:
        import torch

        if torch.cuda.is_available():
            peak = int(torch.cuda.max_memory_allocated())
    except Exception:
        peak = None
    seconds_per_clip = elapsed / max(2 * n_smoke, 1)
    # Project scored sizes from the largest-sheet smoke rate, scaled by N^2.
    clip_units = (280 + 120 + 288 + 128) * 4 * 3
    projected = 0.0
    for n in scored:
        projected += seconds_per_clip * ((float(n) / float(largest)) ** 2) * clip_units
    fallback = bool(
        (peak is not None and peak > int(settings["memory_limit_bytes"]))
        or projected > float(settings["hard_stop_seconds"])
    )
    return {
        "n_neurons": int(largest),
        "n_clips": n_smoke,
        "seconds": float(elapsed),
        "seconds_per_clip": float(seconds_per_clip),
        "peak_memory_bytes": peak,
        "projected_seconds": float(projected),
        "fallback": fallback,
        "target_off_fire": float(target_off_fire),
        "w_inh": float(w_inh),
    }
