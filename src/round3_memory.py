"""Gate 3b: 8-photo post-offset memory curve with recurrence and shuffled controls.

Evaluates whether the simulated dish retains stimulus identity after stimulus
offset (record_mode="response" ONLY, zero stimulus-period bins) across delays
in [0, 50, 100, 300, 1000] ms, with three mandatory controls:
  1. connections_off (recurrent=False, W=0) -> delta_rec = acc(on) - acc(off)
  2. shuffled-label control across every delay point (~12.5% chance)
  3. matched-strength random patterns (matched pulse distribution / ~2.0 firing rate)
"""

from __future__ import annotations

import copy
import inspect
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import stats
from sklearn.model_selection import StratifiedKFold

from src.network import build_network

REAL_CELL_NOTE = (
    "A simulation null does not cancel future real-cell experiments "
    "(real biological cultures have ~800k neurons, synaptic depression, "
    "astrocytes, and slow intrinsic currents)."
)


def get_git_commit_hash(root: Path | None = None) -> str:
    """Return the current git HEAD commit hash, or 'unknown' if unavailable."""
    cwd = str(root) if root is not None else None
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _invoke_checkpoint_callback(
    callback: Callable[..., Any] | None,
    info: dict[str, Any],
) -> None:
    if callback is None:
        return
    try:
        sig = inspect.signature(callback)
        positional = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.VAR_POSITIONAL,
            )
        ]
        if positional:
            callback(info)
        else:
            callback()
    except (ValueError, TypeError):
        # Builtins or callables whose signature cannot be inspected: try 0-arg first.
        try:
            callback()
        except TypeError:
            callback(info)


def select_memory_photos(
    test_images: list[Any],
    photo_indices: list[int] | None = None,
    n_photos: int = 8,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Deterministically select pre-registered held-out THINGS-EEG2 test photos."""
    n_total = len(test_images)
    if n_photos < 2:
        raise ValueError(f"n_photos must be >= 2, got {n_photos}")
    if n_total < n_photos:
        raise ValueError(f"Need at least {n_photos} test images, got {n_total}")

    if photo_indices is None:
        indices = [int(i * n_total // n_photos) for i in range(n_photos)]
    else:
        indices = [int(idx) for idx in photo_indices]
        if len(indices) != n_photos:
            raise ValueError(
                f"Expected {n_photos} photo_indices, got {len(indices)}"
            )
        if len(set(indices)) != len(indices):
            raise ValueError(f"photo_indices must be unique, got {indices}")
        if any(idx < 0 or idx >= n_total for idx in indices):
            raise ValueError(
                f"photo_indices out of bounds for {n_total} test images: {indices}"
            )

    selected: list[dict[str, Any]] = []
    seen_concepts: set[str] = set()
    for slot, idx in enumerate(indices):
        rec = test_images[idx]
        concept = str(getattr(rec, "concept", f"concept_{idx}"))
        if concept in seen_concepts:
            raise ValueError(
                f"Selected test photos must have distinct concepts; duplicate {concept}"
            )
        seen_concepts.add(concept)
        selected.append(
            {
                "slot": slot,
                "test_index": int(idx),
                "image_id": str(getattr(rec, "image_id", f"test-{idx:05d}")),
                "concept": concept,
                "category": str(getattr(rec, "category", concept)),
                "filename": str(getattr(rec, "filename", f"{idx}.jpg")),
                "path": str(getattr(rec, "path", "")),
            }
        )
    return indices, selected


def build_matched_random_pulses(
    photo_pulses: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Create random spatiotemporal pulse patterns with matched empirical strength.

    Independently permutes each photo pattern's (n_frames, n_sites) entries,
    preserving exact per-pattern and global pulse distributions (mean, std,
    quantiles, and drive strength) while destroying spatiotemporal structure.
    """
    arr = np.asarray(photo_pulses, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected (n_photos, n_frames, n_sites) pulses, got {arr.shape}")
    rng = np.random.default_rng(int(seed))
    out = np.empty_like(arr)
    for i in range(arr.shape[0]):
        flat = arr[i].ravel().copy()
        rng.shuffle(flat)
        out[i] = flat.reshape(arr.shape[1], arr.shape[2])
    return out


def build_dish_config(
    base_config: dict[str, Any],
    wiring_seed: int,
    noise_seed: int,
    recurrent: bool,
    delay_steps: int,
) -> dict[str, Any]:
    """Build an isolated dish config for one Gate 3b block."""
    mem = base_config["round3_memory"]
    record_mode = str(mem.get("record_mode", "response"))
    if record_mode != "response":
        raise ValueError(
            f"Gate 3b requires record_mode='response' (zero stimulus bins), got {record_mode!r}"
        )
    if int(delay_steps) < 0:
        raise ValueError(f"delay_steps must be non-negative, got {delay_steps}")

    cfg = copy.deepcopy(base_config)
    cfg["seed"] = int(wiring_seed)
    cfg["noise_seed"] = int(noise_seed)
    cfg["dish"]["recurrent"] = bool(recurrent)
    cfg["dish"]["response_delay_steps"] = int(delay_steps)
    cfg["dish"]["response_steps"] = int(mem["response_steps"])
    cfg["dish"]["n_bins"] = int(mem["n_bins"])
    cfg["dish"]["record_mode"] = "response"
    return cfg


def measure_stimulus_drive(
    pulses: np.ndarray,
    config: dict[str, Any],
    wiring_seed: int = 0,
    noise_seed: int = 777,
    device: str = "auto",
) -> dict[str, float]:
    """Report pulse distribution stats and baseline record_mode='both' firing rate."""
    arr = np.asarray(pulses, dtype=np.float32)
    cfg = copy.deepcopy(config)
    cfg["seed"] = int(wiring_seed)
    cfg["noise_seed"] = int(noise_seed)
    cfg["dish"]["recurrent"] = True
    cfg["dish"]["response_delay_steps"] = 0
    dish = build_network(cfg)
    stim_pad_indices = np.asarray(cfg["stimulus"]["stim_pad_indices"], dtype=np.int64)
    # Match the standard 160 ms stim + 200 ms response (10 bins) reference rate (~2.0).
    binned_both = dish.transform_spatiotemporal(
        arr,
        batch_size=max(1, min(int(cfg["dish"]["batch_size"]), int(arr.shape[0]))),
        stim_pad_indices=stim_pad_indices,
        warmup_steps=int(cfg["dish"]["warmup_steps"]),
        frame_steps=int(cfg["dish"]["frame_steps"]),
        response_steps=200,
        n_bins=10,
        record_mode="both",
        device=device,
    )
    return {
        "pulse_mean": float(arr.mean()),
        "pulse_std": float(arr.std()),
        "pulse_min": float(arr.min()),
        "pulse_max": float(arr.max()),
        "baseline_both_firing_rate": float(binned_both.mean()),
    }


def simulate_memory_trials(
    pulses: np.ndarray,
    dish_cfg: dict[str, Any],
    stim_pad_indices: np.ndarray,
    n_repeats: int,
    device: str = "auto",
) -> tuple[np.ndarray, np.ndarray, float]:
    """Simulate repeated noisy post-offset trials in record_mode='response' only."""
    arr = np.asarray(pulses, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected (n_photos, n_frames, n_sites) pulses, got {arr.shape}")
    if int(n_repeats) < 1:
        raise ValueError(f"n_repeats must be >= 1, got {n_repeats}")
    record_mode = str(dish_cfg["dish"].get("record_mode", "response"))
    if record_mode != "response":
        raise ValueError(
            f"Gate 3b requires record_mode='response' only, got {record_mode!r}"
        )

    n_photos = int(arr.shape[0])
    n_bins = int(dish_cfg["dish"]["n_bins"])
    response_steps = int(dish_cfg["dish"]["response_steps"])
    trial_pulses = np.repeat(arr, int(n_repeats), axis=0)
    labels = np.repeat(np.arange(n_photos, dtype=np.int64), int(n_repeats))

    dish = build_network(dish_cfg)
    binned = dish.transform_spatiotemporal(
        trial_pulses,
        batch_size=int(dish_cfg["dish"]["batch_size"]),
        stim_pad_indices=np.asarray(stim_pad_indices, dtype=np.int64),
        warmup_steps=int(dish_cfg["dish"]["warmup_steps"]),
        frame_steps=int(dish_cfg["dish"]["frame_steps"]),
        response_steps=response_steps,
        n_bins=n_bins,
        record_mode="response",
        device=device,
    )
    expected_shape = (n_photos * int(n_repeats), n_bins, dish.config.n_neurons)
    if binned.shape != expected_shape:
        raise RuntimeError(
            f"Expected response-only binned shape {expected_shape}, got {binned.shape}"
        )
    mean_firing = float(binned.mean())
    flat = binned.reshape(binned.shape[0], -1).astype(np.float32)
    return flat, labels, mean_firing


def balanced_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
) -> float:
    """Compute macro-averaged recall (balanced accuracy) across present classes."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape:
        raise ValueError(f"Label shape mismatch {yt.shape} vs {yp.shape}")
    recalls = []
    for cls in range(int(n_classes)):
        mask = yt == cls
        if np.any(mask):
            recalls.append(float(np.mean(yp[mask] == cls)))
    return float(np.mean(recalls)) if recalls else 0.0


def _balanced_accuracy_batch(
    y_true: np.ndarray,
    y_preds: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Vectorized balanced accuracy for predictions of shape (n_evals, n_samples)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_preds, dtype=np.int64)
    n_evals = yp.shape[0]
    total = np.zeros(n_evals, dtype=np.float64)
    present = 0
    for cls in range(int(n_classes)):
        mask = yt == cls
        if np.any(mask):
            total += np.mean(yp[:, mask] == cls, axis=1)
            present += 1
    if present == 0:
        return np.zeros(n_evals, dtype=np.float64)
    return total / float(present)


def _one_hot(labels: np.ndarray, n_classes: int) -> np.ndarray:
    y = np.zeros((labels.shape[0], int(n_classes)), dtype=np.float64)
    y[np.arange(labels.shape[0]), labels] = 1.0
    return y


def _fit_svd_cache(
    X_train: np.ndarray,
    X_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute economy SVD of centered training features and project eval features."""
    x_tr = np.asarray(X_train, dtype=np.float64)
    x_ev = np.asarray(X_eval, dtype=np.float64)
    x_mean = x_tr.mean(axis=0, keepdims=True)
    xc = x_tr - x_mean
    xev_c = x_ev - x_mean
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    z_ev = xev_c @ vt.T
    return u, s, vt, z_ev


def _predict_from_svd(
    u: np.ndarray,
    s: np.ndarray,
    z_ev: np.ndarray,
    Y_train: np.ndarray,
    alpha: float,
) -> np.ndarray:
    y_tr = np.asarray(Y_train, dtype=np.float64)
    y_mean = y_tr.mean(axis=0, keepdims=True)
    yc = y_tr - y_mean
    scale = s / (s * s + float(alpha))
    return (z_ev * scale) @ (u.T @ yc) + y_mean


def choose_ridge_alpha_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    alpha_grid: list[float] | tuple[float, ...],
    n_classes: int,
    cv_folds: int = 5,
    seed: int = 0,
) -> tuple[float, dict[str, float]]:
    """Select Ridge alpha by stratified K-fold CV on training trials only."""
    x_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int64)
    alphas = [float(a) for a in alpha_grid]
    if not alphas:
        raise ValueError("alpha_grid must be non-empty")

    counts = np.bincount(y_tr, minlength=int(n_classes))
    present_counts = counts[counts > 0]
    min_count = int(present_counts.min()) if present_counts.size else 0
    n_splits = min(int(cv_folds), min_count)
    if n_splits < 2:
        raise ValueError(
            f"Need at least 2 training repeats per class for CV, got min_count={min_count}"
        )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    Y_oh = _one_hot(y_tr, n_classes)
    fold_scores: dict[float, list[float]] = {a: [] for a in alphas}

    for tr_idx, val_idx in skf.split(x_tr, y_tr):
        u, s, _, z_val = _fit_svd_cache(x_tr[tr_idx], x_tr[val_idx])
        Y_fold_tr = Y_oh[tr_idx]
        y_fold_val = y_tr[val_idx]
        for a in alphas:
            pred_scores = _predict_from_svd(u, s, z_val, Y_fold_tr, a)
            pred_cls = np.argmax(pred_scores, axis=1)
            fold_scores[a].append(balanced_accuracy(y_fold_val, pred_cls, n_classes))

    mean_scores = {a: float(np.mean(vals)) for a, vals in fold_scores.items()}
    # Break exact ties in favor of stronger regularization (larger alpha).
    best_alpha = max(alphas, key=lambda a: (round(mean_scores[a], 12), a))
    return float(best_alpha), {str(a): mean_scores[a] for a in alphas}


def fit_and_score_ridge_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    alpha_grid: list[float] | tuple[float, ...],
    n_classes: int,
    cv_folds: int = 5,
    seed: int = 0,
    n_shuffle_repeats: int = 5,
    n_permutations: int = 1000,
    permutation_seed: int = 2026,
) -> dict[str, Any]:
    """Fit train-only Ridge classifier, evaluate on held-out trials, and run controls."""
    x_tr = np.asarray(X_train, dtype=np.float64)
    x_te = np.asarray(X_test, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int64)
    y_te = np.asarray(y_test, dtype=np.int64)

    best_alpha, cv_scores = choose_ridge_alpha_cv(
        x_tr,
        y_tr,
        alpha_grid=alpha_grid,
        n_classes=n_classes,
        cv_folds=cv_folds,
        seed=seed,
    )
    Y_tr = _one_hot(y_tr, n_classes)
    u, s, _, z_te = _fit_svd_cache(x_tr, x_te)
    pred_scores = _predict_from_svd(u, s, z_te, Y_tr, best_alpha)
    y_pred = np.argmax(pred_scores, axis=1)
    obs_acc = balanced_accuracy(y_te, y_pred, n_classes)

    # Full-CV shuffled-label controls: permute y_train, re-select alpha via CV, fit & score.
    shuf_rng = np.random.default_rng(int(seed) + 7919)
    shuffled_accs: list[float] = []
    for rep in range(max(1, int(n_shuffle_repeats))):
        y_tr_shuf = shuf_rng.permutation(y_tr)
        shuf_alpha, _ = choose_ridge_alpha_cv(
            x_tr,
            y_tr_shuf,
            alpha_grid=alpha_grid,
            n_classes=n_classes,
            cv_folds=cv_folds,
            seed=int(seed) + 100 + rep,
        )
        Y_tr_shuf = _one_hot(y_tr_shuf, n_classes)
        shuf_pred_scores = _predict_from_svd(u, s, z_te, Y_tr_shuf, shuf_alpha)
        shuf_pred_cls = np.argmax(shuf_pred_scores, axis=1)
        shuffled_accs.append(balanced_accuracy(y_te, shuf_pred_cls, n_classes))

    # Fast exact hat-matrix permutation test at selected alpha.
    scale = s / (s * s + float(best_alpha))
    hat = (z_te * scale) @ u.T  # (n_test, n_train)
    y_mean = Y_tr.mean(axis=0, keepdims=True)
    y_tr_c = Y_tr - y_mean
    perm_rng = np.random.default_rng(int(permutation_seed))
    n_perm = max(1, int(n_permutations))
    n_tr = y_tr.shape[0]
    n_te = y_te.shape[0]
    perm_preds = np.empty((n_perm, n_te), dtype=np.int64)
    for p_idx in range(n_perm):
        order = perm_rng.permutation(n_tr)
        scores_p = hat @ y_tr_c[order] + y_mean
        perm_preds[p_idx] = np.argmax(scores_p, axis=1)
    perm_accs = _balanced_accuracy_batch(y_te, perm_preds, n_classes)
    wiring_p_val = float(
        (1 + int(np.sum(perm_accs >= obs_acc - 1e-12))) / (1 + n_perm)
    )

    return {
        "accuracy": float(obs_acc),
        "alpha": float(best_alpha),
        "cv_scores": cv_scores,
        "shuffled_accuracy": float(np.mean(shuffled_accs)),
        "shuffled_std": float(np.std(shuffled_accs, ddof=1)) if len(shuffled_accs) > 1 else 0.0,
        "shuffled_accuracies": [float(v) for v in shuffled_accs],
        "perm_null_mean": float(np.mean(perm_accs)),
        "perm_null_std": float(np.std(perm_accs, ddof=1)) if n_perm > 1 else 0.0,
        "perm_null_p95": float(np.quantile(perm_accs, 0.95)),
        "wiring_p_value": wiring_p_val,
        "perm_accuracies": [round(float(v), 6) for v in perm_accs],
        "fit_split": "train",
        "n_train_trials": int(x_tr.shape[0]),
        "n_test_trials": int(x_te.shape[0]),
        "n_features": int(x_tr.shape[1]),
    }


def _block_noise_seeds(
    base_noise_seed: int,
    stimulus_type: str,
    delay_ms: int,
    wiring_seed: int,
) -> tuple[int, int]:
    """Deterministic paired noise seeds shared by connections_on and connections_off."""
    stim_offset = 0 if stimulus_type == "photo" else 500_000
    block_base = (
        int(base_noise_seed)
        + stim_offset
        + int(wiring_seed) * 10_000
        + int(delay_ms) * 7
    )
    train_seed = block_base
    test_seed = block_base + 1_000_000
    return train_seed, test_seed


def _block_fingerprint(config: dict[str, Any], photo_indices: list[int]) -> dict[str, Any]:
    mem = config["round3_memory"]
    return {
        "n_photos": int(mem["n_photos"]),
        "photo_indices": [int(i) for i in photo_indices],
        "response_steps": int(mem["response_steps"]),
        "n_bins": int(mem["n_bins"]),
        "record_mode": str(mem["record_mode"]),
        "n_train_repeats": int(mem["n_train_repeats"]),
        "n_test_repeats": int(mem["n_test_repeats"]),
        "base_noise_seed": int(mem["base_noise_seed"]),
        "random_pattern_seed": int(mem["random_pattern_seed"]),
        "cv_folds": int(mem["cv_folds"]),
        "n_shuffle_repeats": int(mem["n_shuffle_repeats"]),
        "n_permutations": int(mem["n_permutations"]),
        "permutation_seed": int(mem["permutation_seed"]),
        "alpha_grid": [float(a) for a in config["ridge"]["alpha_grid"]],
        "pulse_mode": str(config["dish"]["pulse_mode"]),
        "pulse_amplitude": float(config["dish"]["pulse_amplitude"]),
        "dt": float(config["dish"]["dt"]),
    }


def checkpoint_path_for_block(
    checkpoint_dir: Path,
    stimulus_type: str,
    condition: str,
    delay_ms: int,
    wiring_seed: int,
) -> Path:
    return (
        checkpoint_dir
        / f"{stimulus_type}_{condition}_delay{int(delay_ms):04d}ms_w{int(wiring_seed)}.json"
    )


def evaluate_memory_block(
    stimulus_type: str,
    condition: str,
    delay_ms: int,
    wiring_seed: int,
    pulses: np.ndarray,
    config: dict[str, Any],
    photo_indices: list[int],
    device: str = "auto",
) -> dict[str, Any]:
    """Run simulation + train-only classifier + controls for one Gate 3b block."""
    if condition not in {"connections_on", "connections_off"}:
        raise ValueError(f"Unknown condition {condition!r}")
    recurrent = condition == "connections_on"
    mem = config["round3_memory"]
    dt = float(config["dish"]["dt"])
    delay_steps = int(round(float(delay_ms) / dt))
    stim_pad_indices = np.asarray(config["stimulus"]["stim_pad_indices"], dtype=np.int64)

    train_noise_seed, test_noise_seed = _block_noise_seeds(
        int(mem["base_noise_seed"]),
        stimulus_type,
        int(delay_ms),
        int(wiring_seed),
    )

    t0 = time.time()
    train_cfg = build_dish_config(config, wiring_seed, train_noise_seed, recurrent, delay_steps)
    test_cfg = build_dish_config(config, wiring_seed, test_noise_seed, recurrent, delay_steps)

    X_train, y_train, train_firing = simulate_memory_trials(
        pulses,
        train_cfg,
        stim_pad_indices=stim_pad_indices,
        n_repeats=int(mem["n_train_repeats"]),
        device=device,
    )
    X_test, y_test, test_firing = simulate_memory_trials(
        pulses,
        test_cfg,
        stim_pad_indices=stim_pad_indices,
        n_repeats=int(mem["n_test_repeats"]),
        device=device,
    )

    perm_seed = (
        int(mem["permutation_seed"])
        + (0 if stimulus_type == "photo" else 100_000)
        + (0 if recurrent else 200_000)
        + int(delay_ms) * 13
        + int(wiring_seed) * 997
    )
    scores = fit_and_score_ridge_classifier(
        X_train,
        y_train,
        X_test,
        y_test,
        alpha_grid=config["ridge"]["alpha_grid"],
        n_classes=int(pulses.shape[0]),
        cv_folds=int(mem["cv_folds"]),
        seed=int(config["seed"]) + int(wiring_seed) * 31 + int(delay_ms),
        n_shuffle_repeats=int(mem["n_shuffle_repeats"]),
        n_permutations=int(mem["n_permutations"]),
        permutation_seed=perm_seed,
    )
    elapsed = time.time() - t0

    return {
        "stimulus_type": str(stimulus_type),
        "condition": str(condition),
        "recurrent": bool(recurrent),
        "delay_ms": int(delay_ms),
        "delay_steps": int(delay_steps),
        "wiring_seed": int(wiring_seed),
        "train_noise_seed": int(train_noise_seed),
        "test_noise_seed": int(test_noise_seed),
        "record_mode": "response",
        "response_steps": int(mem["response_steps"]),
        "n_bins": int(mem["n_bins"]),
        "train_response_firing_rate": float(train_firing),
        "test_response_firing_rate": float(test_firing),
        "mean_response_firing_rate": float(0.5 * (train_firing + test_firing)),
        "seconds": float(elapsed),
        "block_fingerprint": _block_fingerprint(config, photo_indices),
        **scores,
    }


def _student_t_ci95(values: list[float] | np.ndarray) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return 0.0, 0.0
    mean = float(np.mean(arr))
    if n < 2:
        return mean, mean
    sd = float(np.std(arr, ddof=1))
    if sd == 0.0:
        return mean, mean
    sem = sd / float(np.sqrt(n))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    half = t_crit * sem
    return float(mean - half), float(mean + half)


def _strip_heavy_block_fields(block: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in block.items()
        if k not in {"perm_accuracies", "block_fingerprint"}
    }


def summarize_memory_blocks(
    blocks: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate per-block Gate 3b metrics across wiring seeds and delays."""
    mem = config["round3_memory"]
    gate_cfg = mem["gate3b"]
    chance = float(gate_cfg["chance_accuracy"])
    shuf_tol = float(gate_cfg["shuffled_tolerance"])
    attr_min_delta = float(gate_cfg["attribution_min_delta_rec"])
    attr_min_wirings = int(gate_cfg["attribution_min_wirings"])

    stimulus_types = [str(s) for s in mem["stimulus_types"]]
    conditions = [str(c) for c in mem["conditions"]]
    delays_ms = [int(d) for d in mem["delays_ms"]]

    by_key: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for b in blocks:
        key = (str(b["stimulus_type"]), str(b["condition"]), int(b["delay_ms"]))
        by_key.setdefault(key, []).append(b)

    curves: dict[str, dict[str, dict[str, Any]]] = {}
    for stim in stimulus_types:
        curves[stim] = {}
        for cond in conditions:
            curves[stim][cond] = {}
            for delay in delays_ms:
                rows = sorted(
                    by_key.get((stim, cond, delay), []),
                    key=lambda r: int(r["wiring_seed"]),
                )
                if not rows:
                    continue
                accs = [float(r["accuracy"]) for r in rows]
                shufs = [float(r["shuffled_accuracy"]) for r in rows]
                fires = [float(r["mean_response_firing_rate"]) for r in rows]
                mean_acc = float(np.mean(accs))
                std_acc = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
                ci_low, ci_high = _student_t_ci95(accs)
                shuf_mean = float(np.mean(shufs))
                shuf_std = float(np.std(shufs, ddof=1)) if len(shufs) > 1 else 0.0

                # Exact permutation p-value on the wiring-mean accuracy.
                perm_lists = [r.get("perm_accuracies") for r in rows]
                if all(isinstance(p, list) and len(p) > 0 for p in perm_lists):
                    min_len = min(len(p) for p in perm_lists)
                    perm_mat = np.asarray([p[:min_len] for p in perm_lists], dtype=np.float64)
                    null_means = perm_mat.mean(axis=0)
                    perm_p = float(
                        (1 + int(np.sum(null_means >= mean_acc - 1e-12)))
                        / (1 + min_len)
                    )
                    perm_null_mean = float(np.mean(null_means))
                    perm_null_std = float(np.std(null_means, ddof=1)) if min_len > 1 else 0.0
                    perm_null_p95 = float(np.quantile(null_means, 0.95))
                    n_permutations_used = int(min_len)
                else:
                    # Fallback for synthetic summary tests providing wiring_p_value directly.
                    wiring_ps = [float(r.get("wiring_p_value", 1.0)) for r in rows]
                    perm_p = float(np.mean(wiring_ps))
                    perm_null_mean = float(np.mean([float(r.get("perm_null_mean", chance)) for r in rows]))
                    perm_null_std = float(np.mean([float(r.get("perm_null_std", 0.0)) for r in rows]))
                    perm_null_p95 = float(np.mean([float(r.get("perm_null_p95", chance)) for r in rows]))
                    n_permutations_used = int(mem.get("n_permutations", 0))

                curves[stim][cond][str(delay)] = {
                    "delay_ms": int(delay),
                    "n_wirings": len(rows),
                    "wiring_seeds": [int(r["wiring_seed"]) for r in rows],
                    "per_wiring_accuracy": {
                        str(int(r["wiring_seed"])): float(r["accuracy"]) for r in rows
                    },
                    "mean_accuracy": mean_acc,
                    "std_accuracy": std_acc,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "shuffled_mean_accuracy": shuf_mean,
                    "shuffled_std_accuracy": shuf_std,
                    "shuffled_at_chance": bool(abs(shuf_mean - chance) <= shuf_tol + 1e-12),
                    "permutation_p_value": perm_p,
                    "perm_null_mean": perm_null_mean,
                    "perm_null_std": perm_null_std,
                    "perm_null_p95": perm_null_p95,
                    "n_permutations": n_permutations_used,
                    "mean_response_firing_rate": float(np.mean(fires)),
                }

    # Paired recurrence attribution: delta_rec = acc(connections_on) - acc(connections_off).
    recurrence_attribution: dict[str, dict[str, Any]] = {}
    for stim in stimulus_types:
        recurrence_attribution[stim] = {}
        for delay in delays_ms:
            on_rows = {
                int(r["wiring_seed"]): float(r["accuracy"])
                for r in by_key.get((stim, "connections_on", delay), [])
            }
            off_rows = {
                int(r["wiring_seed"]): float(r["accuracy"])
                for r in by_key.get((stim, "connections_off", delay), [])
            }
            shared = sorted(set(on_rows) & set(off_rows))
            if not shared:
                continue
            deltas = [on_rows[w] - off_rows[w] for w in shared]
            ci_low, ci_high = _student_t_ci95(deltas)
            n_above = int(sum(d >= attr_min_delta - 1e-12 for d in deltas))
            needed = min(attr_min_wirings, len(shared)) if len(shared) < attr_min_wirings else attr_min_wirings
            recurrence_attribution[stim][str(delay)] = {
                "delay_ms": int(delay),
                "n_paired_wirings": len(shared),
                "wiring_deltas": {str(w): float(on_rows[w] - off_rows[w]) for w in shared},
                "delta_rec_mean": float(np.mean(deltas)),
                "delta_rec_std": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
                "delta_rec_ci95_low": ci_low,
                "delta_rec_ci95_high": ci_high,
                "n_wirings_delta_ge_threshold": n_above,
                "min_wirings_needed": int(needed),
                "threshold": attr_min_delta,
                "network_level_memory": bool(n_above >= needed),
            }

    # Equal-prominence comparison between photo pulses and matched-strength random patterns.
    photo_vs_matched_random: dict[str, Any] = {}
    if "photo" in curves and "matched_random" in curves:
        for delay in delays_ms:
            key = str(delay)
            p_on = curves["photo"].get("connections_on", {}).get(key)
            r_on = curves["matched_random"].get("connections_on", {}).get(key)
            if p_on is not None and r_on is not None:
                photo_vs_matched_random[key] = {
                    "delay_ms": int(delay),
                    "photo_connections_on_mean": float(p_on["mean_accuracy"]),
                    "matched_random_connections_on_mean": float(r_on["mean_accuracy"]),
                    "delta_photo_minus_random": float(
                        p_on["mean_accuracy"] - r_on["mean_accuracy"]
                    ),
                }

    return {
        "curves": curves,
        "recurrence_attribution": recurrence_attribution,
        "photo_vs_matched_random": photo_vs_matched_random,
    }


def evaluate_gate3b_verdict(
    summary: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Compute the explicit Gate 3b PASS/FAIL verdict and recurrence attribution."""
    mem = config["round3_memory"]
    gate_cfg = mem["gate3b"]
    min_delay = int(gate_cfg["min_delay_ms"])
    chance = float(gate_cfg["chance_accuracy"])
    min_acc = float(gate_cfg["pass_min_accuracy"])
    max_p = float(gate_cfg["pass_max_p_value"])
    shuf_tol = float(gate_cfg["shuffled_tolerance"])
    delays_ms = [int(d) for d in mem["delays_ms"]]

    curves = summary.get("curves", {})
    attribution = summary.get("recurrence_attribution", {})

    def _evaluate_stimulus(stim_name: str) -> dict[str, Any]:
        on_curve = curves.get(stim_name, {}).get("connections_on", {})
        off_curve = curves.get(stim_name, {}).get("connections_off", {})
        attr_curve = attribution.get(stim_name, {})

        per_delay_checks: dict[str, Any] = {}
        passing_delays: list[int] = []
        shuffled_all_ok = True

        for delay in delays_ms:
            key = str(delay)
            entry = on_curve.get(key)
            if entry is None:
                shuffled_all_ok = False
                continue
            shuf_ok = bool(abs(float(entry["shuffled_mean_accuracy"]) - chance) <= shuf_tol + 1e-12)
            if not shuf_ok:
                shuffled_all_ok = False
            if delay < min_delay:
                per_delay_checks[key] = {
                    "delay_ms": delay,
                    "qualifying_delay": False,
                    "mean_accuracy": float(entry["mean_accuracy"]),
                    "ci95_low": float(entry["ci95_low"]),
                    "ci95_high": float(entry["ci95_high"]),
                    "permutation_p_value": float(entry["permutation_p_value"]),
                    "shuffled_mean_accuracy": float(entry["shuffled_mean_accuracy"]),
                    "shuffled_at_chance": shuf_ok,
                    "passes_delay_gate": False,
                    "delta_rec_mean": (
                        float(attr_curve[key]["delta_rec_mean"]) if key in attr_curve else None
                    ),
                    "network_level_memory": (
                        bool(attr_curve[key]["network_level_memory"]) if key in attr_curve else False
                    ),
                }
                continue

            meets_acc = float(entry["mean_accuracy"]) >= min_acc - 1e-12
            ci_above = float(entry["ci95_low"]) > chance
            p_sig = float(entry["permutation_p_value"]) < max_p
            passes = bool(meets_acc and ci_above and p_sig and shuf_ok)
            if passes:
                passing_delays.append(delay)
            attr_info = attr_curve.get(key, {})
            off_entry = off_curve.get(key)
            per_delay_checks[key] = {
                "delay_ms": delay,
                "qualifying_delay": True,
                "mean_accuracy": float(entry["mean_accuracy"]),
                "connections_off_mean_accuracy": (
                    float(off_entry["mean_accuracy"]) if off_entry is not None else None
                ),
                "ci95_low": float(entry["ci95_low"]),
                "ci95_high": float(entry["ci95_high"]),
                "permutation_p_value": float(entry["permutation_p_value"]),
                "shuffled_mean_accuracy": float(entry["shuffled_mean_accuracy"]),
                "meets_min_accuracy": meets_acc,
                "ci95_above_chance": ci_above,
                "permutation_significant": p_sig,
                "shuffled_at_chance": shuf_ok,
                "passes_delay_gate": passes,
                "delta_rec_mean": (
                    float(attr_info["delta_rec_mean"]) if "delta_rec_mean" in attr_info else None
                ),
                "n_wirings_delta_ge_threshold": (
                    int(attr_info["n_wirings_delta_ge_threshold"])
                    if "n_wirings_delta_ge_threshold" in attr_info
                    else None
                ),
                "network_level_memory": bool(attr_info.get("network_level_memory", False)),
            }

        passed = bool(len(passing_delays) > 0 and shuffled_all_ok)
        network_mem = bool(
            passed
            and any(
                bool(per_delay_checks[str(d)]["network_level_memory"])
                for d in passing_delays
            )
        )
        if not passed:
            mem_attr = "none"
        elif network_mem:
            mem_attr = "network_level_memory"
        else:
            mem_attr = "single_cell_slow_dynamics"

        return {
            "stimulus_type": stim_name,
            "decision": "pass" if passed else "fail",
            "passed": passed,
            "shuffled_control_ok": shuffled_all_ok,
            "passing_delays_ms": passing_delays,
            "max_passing_delay_ms": max(passing_delays) if passing_delays else None,
            "network_level_memory": network_mem,
            "memory_attribution": mem_attr,
            "per_delay": per_delay_checks,
        }

    photo_eval = _evaluate_stimulus("photo")
    random_eval = _evaluate_stimulus("matched_random") if "matched_random" in curves else None

    passed = bool(photo_eval["passed"])
    network_level_memory = bool(photo_eval["network_level_memory"])
    memory_attribution = str(photo_eval["memory_attribution"])

    if not photo_eval["shuffled_control_ok"]:
        reason = (
            "Gate 3b FAIL: shuffled-label control drifted outside "
            f"{chance:.3f} +/- {shuf_tol:.3f} on at least one delay point; "
            "pipeline/classifier must be audited before trusting any curve."
        )
    elif passed:
        delays_str = ", ".join(f"{d} ms" for d in photo_eval["passing_delays_ms"])
        attr_text = (
            "Recurrence attribution: network-level memory "
            "(delta_rec >= 0.05 on >= 4/5 wirings)."
            if network_level_memory
            else "Recurrence attribution: single-cell slow dynamics "
            "(connections_off matched connections_on; delta_rec < 0.05 threshold)."
        )
        rand_note = ""
        if random_eval is not None:
            rand_delays = (
                ", ".join(f"{d} ms" for d in random_eval["passing_delays_ms"])
                if random_eval["passing_delays_ms"]
                else "none"
            )
            rand_note = (
                f" Matched-strength random patterns verdict: "
                f"{random_eval['decision'].upper()} (passing >=100 ms delays: {rand_delays})."
            )
        reason = (
            f"Gate 3b PASS: 8-photo connections_on accuracy stayed reliably above chance "
            f"(>= {min_acc:.2f}, 95% CI > {chance:.3f}, perm p < {max_p}) with shuffled "
            f"controls at chance at delay(s): {delays_str}. {attr_text}{rand_note}"
        )
    else:
        reason = (
            f"Gate 3b FAIL: 8-photo connections_on accuracy did not clear "
            f"the >= {min_acc:.2f} / 95% CI > {chance:.3f} / perm p < {max_p} bar "
            f"at any delay >= {min_delay} ms (static 256-neuron Izhikevich sheet holds "
            f"no reliable photo identity past the post-offset window). "
            f"Gate 3c scaling is NOT unlocked. {REAL_CELL_NOTE}"
        )

    return {
        "decision": "pass" if passed else "fail",
        "passed": passed,
        "round3c_allowed": bool(passed),
        "round3c_started": False,
        "network_level_memory": network_level_memory,
        "memory_attribution": memory_attribution,
        "passing_delays_ms": photo_eval["passing_delays_ms"],
        "max_passing_delay_ms": photo_eval["max_passing_delay_ms"],
        "shuffled_control_ok": bool(photo_eval["shuffled_control_ok"]),
        "criteria": {
            "min_delay_ms": min_delay,
            "chance_accuracy": chance,
            "pass_min_accuracy": min_acc,
            "pass_max_p_value": max_p,
            "shuffled_tolerance": shuf_tol,
            "attribution_min_delta_rec": float(gate_cfg["attribution_min_delta_rec"]),
            "attribution_min_wirings": int(gate_cfg["attribution_min_wirings"]),
        },
        "photo_verdict": photo_eval,
        "matched_random_verdict": random_eval,
        "real_cell_note": REAL_CELL_NOTE,
        "reason": reason,
    }


def _curve_table_lines(
    stim_name: str,
    summary: dict[str, Any],
    delays_ms: list[int],
) -> list[str]:
    on_curve = summary.get("curves", {}).get(stim_name, {}).get("connections_on", {})
    off_curve = summary.get("curves", {}).get(stim_name, {}).get("connections_off", {})
    attr_curve = summary.get("recurrence_attribution", {}).get(stim_name, {})

    lines = [
        "| delay (ms) | on acc (95% CI) | off acc (95% CI) | delta_rec (on - off) | >=0.05 wirings | shuffled acc | perm p | on fire/bin |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for delay in delays_ms:
        key = str(delay)
        on = on_curve.get(key)
        off = off_curve.get(key)
        attr = attr_curve.get(key)
        on_str = (
            f"{on['mean_accuracy']:.4f} [{on['ci95_low']:.4f}, {on['ci95_high']:.4f}]"
            if on is not None
            else "-"
        )
        off_str = (
            f"{off['mean_accuracy']:.4f} [{off['ci95_low']:.4f}, {off['ci95_high']:.4f}]"
            if off is not None
            else "-"
        )
        delta_str = f"{attr['delta_rec_mean']:+.4f}" if attr is not None else "-"
        wirings_str = (
            f"{attr['n_wirings_delta_ge_threshold']}/{attr['n_paired_wirings']}"
            if attr is not None
            else "-"
        )
        shuf_str = f"{on['shuffled_mean_accuracy']:.4f}" if on is not None else "-"
        perm_str = f"{on['permutation_p_value']:.4f}" if on is not None else "-"
        fire_str = f"{on['mean_response_firing_rate']:.4f}" if on is not None else "-"
        lines.append(
            f"| {delay} | {on_str} | {off_str} | {delta_str} | {wirings_str} | {shuf_str} | {perm_str} | {fire_str} |"
        )
    return lines


def render_progress_markdown(
    *,
    completed: int,
    total: int,
    elapsed_s: float,
    status: str,
    git_commit: str,
    stimulus_drive: dict[str, dict[str, float]],
    summary: dict[str, Any],
    delays_ms: list[int],
    last_block: dict[str, Any] | None = None,
) -> str:
    rate = completed / elapsed_s if elapsed_s > 0 and completed > 0 else 0.0
    eta_s = (total - completed) / rate if rate > 0 else 0.0
    lines = [
        "# Round 3 / Gate 3b Memory Curve Progress",
        "",
        f"- Status: `{status}`",
        f"- Completed blocks: `{completed} / {total}` ({100.0 * completed / max(total, 1):.1f}%)",
        f"- Elapsed: `{elapsed_s:.1f}s` | Est. remaining: `{eta_s:.1f}s`",
        f"- Git commit: `{git_commit}`",
    ]
    if last_block is not None:
        lines.append(
            f"- Last block: `{last_block['stimulus_type']}` / `{last_block['condition']}` / "
            f"`delay={last_block['delay_ms']}ms` / `w{last_block['wiring_seed']}` -> "
            f"acc=`{last_block['accuracy']:.4f}`, shuf=`{last_block['shuffled_accuracy']:.4f}`, "
            f"fire=`{last_block['mean_response_firing_rate']:.4f}`"
        )
    if stimulus_drive:
        lines.extend(["", "## Stimulus Drive & Matched Firing Rate Check", ""])
        lines.append("| stimulus | pulse mean | pulse std | pulse min | pulse max | baseline both fire/bin |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for stim_name, stats_row in stimulus_drive.items():
            lines.append(
                f"| {stim_name} | {stats_row['pulse_mean']:.4f} | {stats_row['pulse_std']:.4f} | "
                f"{stats_row['pulse_min']:.4f} | {stats_row['pulse_max']:.4f} | "
                f"{stats_row['baseline_both_firing_rate']:.4f} |"
            )

    lines.extend(["", "## Structured Photo Pulses (8 Held-Out THINGS-EEG2 Photos)", ""])
    lines.extend(_curve_table_lines("photo", summary, delays_ms))

    lines.extend(["", "## Matched-Strength Random Patterns (Equal-Prominence Control)", ""])
    lines.extend(_curve_table_lines("matched_random", summary, delays_ms))
    return "\n".join(lines) + "\n"


def render_gate3b_markdown(report: dict[str, Any]) -> str:
    """Render the final Gate 3b verdict markdown (`results/round3/GATE3B.md`)."""
    verdict = report["verdict"]
    delays_ms = [int(d) for d in report["protocol"]["delays_ms"]]
    lines = [
        "# Gate 3b — 8-Photo Post-Offset Memory Curve",
        "",
        f"- **Decision**: **{verdict['decision'].upper()}**",
        f"- **round3c_allowed**: `{str(verdict['round3c_allowed']).lower()}` (Gate 3c was **not** started)",
        f"- **network_level_memory**: `{str(verdict['network_level_memory']).lower()}`",
        f"- **memory_attribution**: `{verdict['memory_attribution']}`",
        f"- **Passing delays (>= {verdict['criteria']['min_delay_ms']} ms)**: `{verdict['passing_delays_ms']}`",
        f"- **Shuffled-label control OK (all delays in 0.125 +/- 0.03)**: `{str(verdict['shuffled_control_ok']).lower()}`",
        f"- **Git commit**: `{report['git_commit']}`",
        "",
        "## Summary Verdict",
        "",
        verdict["reason"],
        "",
        f"> **Real-cell note**: {verdict['real_cell_note']}",
        "",
        "## Protocol",
        "",
        f"- Task: {report['protocol']['n_photos']}-way balanced accuracy on fixed held-out THINGS-EEG2 test photos (chance = `{verdict['criteria']['chance_accuracy']:.3f}`).",
        f"- Readout window: `record_mode=\"{report['protocol']['record_mode']}\"` ONLY (zero stimulus-period bins), `response_steps={report['protocol']['response_steps']}` ms across `n_bins={report['protocol']['n_bins']}` bins.",
        f"- Delays post-offset: `{delays_ms}` ms.",
        f"- Wiring seeds: `{report['protocol']['wiring_seeds']}` | Train repeats/photo: `{report['protocol']['n_train_repeats']}` | Held-out test repeats/photo: `{report['protocol']['n_test_repeats']}`.",
        f"- Classifier: Train-only CV-regularized Ridge (`alpha_grid={report['protocol']['alpha_grid']}`), evaluated on held-out trials only; `{report['protocol']['n_permutations']}` label permutations per block.",
        "",
        "## Stimulus Drive Match (Photo vs Matched-Strength Random)",
        "",
        "| stimulus | pulse mean | pulse std | pulse min | pulse max | baseline both fire/bin |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stim_name, stats_row in report.get("stimulus_drive", {}).items():
        lines.append(
            f"| {stim_name} | {stats_row['pulse_mean']:.4f} | {stats_row['pulse_std']:.4f} | "
            f"{stats_row['pulse_min']:.4f} | {stats_row['pulse_max']:.4f} | "
            f"{stats_row['baseline_both_firing_rate']:.4f} |"
        )

    lines.extend(["", "## Structured Photo Pulses (THINGS-EEG2)", ""])
    lines.extend(_curve_table_lines("photo", report["summary"], delays_ms))

    lines.extend(["", "## Matched-Strength Random Patterns (Equal-Prominence Control)", ""])
    lines.extend(_curve_table_lines("matched_random", report["summary"], delays_ms))

    pvr = report["summary"].get("photo_vs_matched_random", {})
    if pvr:
        lines.extend(
            [
                "",
                "## Photo vs Matched-Strength Random Comparison (connections_on)",
                "",
                "| delay (ms) | photo acc | matched_random acc | photo - random |",
                "| ---: | ---: | ---: | ---: |",
            ]
        )
        for delay in delays_ms:
            row = pvr.get(str(delay))
            if row is not None:
                lines.append(
                    f"| {delay} | {row['photo_connections_on_mean']:.4f} | "
                    f"{row['matched_random_connections_on_mean']:.4f} | "
                    f"{row['delta_photo_minus_random']:+.4f} |"
                )

    lines.extend(
        [
            "",
            "## Pre-Registered Held-Out THINGS-EEG2 Test Photos",
            "",
            "| slot | test_index | image_id | concept | filename | path |",
            "| ---: | ---: | --- | --- | --- | --- |",
        ]
    )
    for rec in report["selected_photos"]:
        lines.append(
            f"| {rec['slot']} | {rec['test_index']} | {rec['image_id']} | "
            f"{rec['concept']} | {rec['filename']} | `{rec['path']}` |"
        )

    return "\n".join(lines) + "\n"


def run_memory_experiment(
    config: dict[str, Any],
    photo_pulses: np.ndarray,
    selected_photos: list[dict[str, Any]],
    results_dir: Path,
    *,
    device: str = "auto",
    on_checkpoint: Callable[..., Any] | None = None,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Execute Gate 3b end-to-end with per-block checkpointing and live updates."""
    mem = config["round3_memory"]
    if str(mem.get("record_mode", "response")) != "response":
        raise ValueError("Gate 3b requires round3_memory.record_mode='response'")

    photo_arr = np.asarray(photo_pulses, dtype=np.float32)
    n_photos = int(mem["n_photos"])
    if photo_arr.shape[0] != n_photos:
        raise ValueError(
            f"Expected {n_photos} photo pulse patterns, got shape {photo_arr.shape}"
        )
    if len(selected_photos) != n_photos:
        raise ValueError(
            f"Expected {n_photos} selected_photos records, got {len(selected_photos)}"
        )

    photo_indices = [int(rec["test_index"]) for rec in selected_photos]
    random_arr = build_matched_random_pulses(
        photo_arr, seed=int(mem["random_pattern_seed"])
    )
    pulses_by_type = {
        "photo": photo_arr,
        "matched_random": random_arr,
    }

    results_dir = Path(results_dir)
    ckpt_dir = results_dir / "memory_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    progress_path = results_dir / "memory_progress.md"
    json_path = results_dir / "round3_memory.json"
    gate_path = results_dir / "GATE3B.md"

    commit = (
        str(git_commit)
        if git_commit is not None
        else get_git_commit_hash(Path(config.get("_root", ".")))
    )

    stimulus_types = [str(s) for s in mem["stimulus_types"]]
    conditions = [str(c) for c in mem["conditions"]]
    delays_ms = [int(d) for d in mem["delays_ms"]]
    wiring_seeds = [int(w) for w in mem["wiring_seeds"]]

    stimulus_drive = {
        stim: measure_stimulus_drive(pulses_by_type[stim], config, device=device)
        for stim in stimulus_types
    }

    plan = [
        (stim, cond, delay, wiring)
        for stim in stimulus_types
        for delay in delays_ms
        for cond in conditions
        for wiring in wiring_seeds
    ]
    total_blocks = len(plan)
    expected_fp = _block_fingerprint(config, photo_indices)

    started = time.time()
    blocks: list[dict[str, Any]] = []
    resumed_count = 0

    def _build_report(status: str, include_verdict: bool) -> dict[str, Any]:
        elapsed = time.time() - started
        summary = summarize_memory_blocks(blocks, config)
        verdict = evaluate_gate3b_verdict(summary, config) if include_verdict else None
        return {
            "experiment": "round3_gate3b_memory_curve",
            "status": status,
            "completed_blocks": len(blocks),
            "total_blocks": total_blocks,
            "resumed_blocks": resumed_count,
            "git_commit": commit,
            "protocol": {
                "dataset": str(config["dataset"]["name"]),
                "encoder": str(config["encoder"]["name"]),
                "model_id": str(config["encoder"].get("model_id", "")),
                "n_photos": n_photos,
                "photo_indices": photo_indices,
                "delays_ms": delays_ms,
                "response_steps": int(mem["response_steps"]),
                "n_bins": int(mem["n_bins"]),
                "record_mode": "response",
                "wiring_seeds": wiring_seeds,
                "n_train_repeats": int(mem["n_train_repeats"]),
                "n_test_repeats": int(mem["n_test_repeats"]),
                "base_noise_seed": int(mem["base_noise_seed"]),
                "random_pattern_seed": int(mem["random_pattern_seed"]),
                "cv_folds": int(mem["cv_folds"]),
                "n_shuffle_repeats": int(mem["n_shuffle_repeats"]),
                "n_permutations": int(mem["n_permutations"]),
                "alpha_grid": [float(a) for a in config["ridge"]["alpha_grid"]],
                "stimulus_types": stimulus_types,
                "conditions": conditions,
                "dish": {
                    "grid_rows": int(config["dish"]["grid_rows"]),
                    "grid_cols": int(config["dish"]["grid_cols"]),
                    "n_pads": int(config["dish"]["n_pads"]),
                    "pulse_mode": str(config["dish"]["pulse_mode"]),
                    "pulse_amplitude": float(config["dish"]["pulse_amplitude"]),
                    "dt": float(config["dish"]["dt"]),
                    "frame_steps": int(config["dish"]["frame_steps"]),
                    "warmup_steps": int(config["dish"]["warmup_steps"]),
                    "membrane_noise": bool(config["dish"]["membrane_noise"]),
                    "membrane_noise_scale": float(config["dish"]["membrane_noise_scale"]),
                },
            },
            "selected_photos": selected_photos,
            "stimulus_drive": stimulus_drive,
            "blocks": [_strip_heavy_block_fields(b) for b in blocks],
            "summary": summary,
            "verdict": verdict,
            "seconds": float(elapsed),
            "gpu_cost_usd": float(elapsed * float(mem.get("a10_usd_per_sec", 0.000275))),
        }

    for idx, (stim, cond, delay, wiring) in enumerate(plan, start=1):
        ckpt_path = checkpoint_path_for_block(ckpt_dir, stim, cond, delay, wiring)
        loaded_block: dict[str, Any] | None = None
        if ckpt_path.is_file():
            try:
                candidate = json.loads(ckpt_path.read_text(encoding="utf-8"))
                if (
                    candidate.get("stimulus_type") == stim
                    and candidate.get("condition") == cond
                    and int(candidate.get("delay_ms", -1)) == delay
                    and int(candidate.get("wiring_seed", -1)) == wiring
                    and candidate.get("block_fingerprint") == expected_fp
                ):
                    loaded_block = candidate
            except Exception:
                loaded_block = None

        if loaded_block is not None:
            block = loaded_block
            resumed_count += 1
            reused = True
        else:
            block = evaluate_memory_block(
                stimulus_type=stim,
                condition=cond,
                delay_ms=delay,
                wiring_seed=wiring,
                pulses=pulses_by_type[stim],
                config=config,
                photo_indices=photo_indices,
                device=device,
            )
            _atomic_write_text(ckpt_path, json.dumps(block, indent=2) + "\n")
            reused = False

        blocks.append(block)
        elapsed = time.time() - started
        live_report = _build_report(status="in_progress", include_verdict=False)
        _atomic_write_text(json_path, json.dumps(live_report, indent=2) + "\n")
        _atomic_write_text(
            progress_path,
            render_progress_markdown(
                completed=len(blocks),
                total=total_blocks,
                elapsed_s=elapsed,
                status="in_progress",
                git_commit=commit,
                stimulus_drive=stimulus_drive,
                summary=live_report["summary"],
                delays_ms=delays_ms,
                last_block=block,
            ),
        )
        tag = "resume" if reused else "done  "
        print(
            f"[{idx}/{total_blocks}] {tag} {stim:14s} {cond:15s} "
            f"delay={delay:4d}ms w{wiring} "
            f"acc={block['accuracy']:.4f} shuf={block['shuffled_accuracy']:.4f} "
            f"fire={block['mean_response_firing_rate']:.4f} elapsed={elapsed:.1f}s",
            flush=True,
        )
        if not reused:
            _invoke_checkpoint_callback(
                on_checkpoint,
                {
                    "completed": len(blocks),
                    "total": total_blocks,
                    "checkpoint_path": str(ckpt_path),
                    "stimulus_type": stim,
                    "condition": cond,
                    "delay_ms": delay,
                    "wiring_seed": wiring,
                },
            )

    final_report = _build_report(status="completed", include_verdict=True)
    _atomic_write_text(json_path, json.dumps(final_report, indent=2) + "\n")
    _atomic_write_text(
        progress_path,
        render_progress_markdown(
            completed=len(blocks),
            total=total_blocks,
            elapsed_s=final_report["seconds"],
            status="completed",
            git_commit=commit,
            stimulus_drive=stimulus_drive,
            summary=final_report["summary"],
            delays_ms=delays_ms,
            last_block=blocks[-1] if blocks else None,
        ),
    )
    _atomic_write_text(gate_path, render_gate3b_markdown(final_report))
    _invoke_checkpoint_callback(
        on_checkpoint,
        {
            "completed": len(blocks),
            "total": total_blocks,
            "final": True,
            "gate_path": str(gate_path),
            "json_path": str(json_path),
        },
    )
    return final_report
