"""Fast, mathematically equivalent batched Ridge regression for EEG scoring.

Exploits two properties of multi-output Ridge with fit_intercept=True:
1. Target columns are independent, so restricting Y to window_mask columns
   produces identical predictions and Pearson r on the scored window.
2. Precomputing a single eigendecomposition of centered X^T X (primal, p <= n)
   or X X^T (dual, p > n) lets us evaluate all alpha_grid values across many
   subjects, subject-average, and LOSO targets in vectorized BLAS / CUDA ops.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.linalg import eigh as scipy_eigh

from src.targets import TrainOnlyStandardizer, fit_standardizer_on_training

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


@dataclass(frozen=True)
class EEGTargetSet:
    """Windowed EEG training/evaluation targets for one subject or aggregate."""

    name: str
    train_window: np.ndarray
    test_window: np.ndarray


def resolve_device(device: str = "auto") -> str:
    if device == "auto":
        if torch is not None and torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if device == "cuda":
        if torch is None or not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested for fast Ridge, but CUDA is unavailable")
        return "cuda"
    if device == "cpu":
        return "cpu"
    raise ValueError(f"Unknown device {device!r}; expected 'auto', 'cpu', or 'cuda'")


def window_slice(eeg_avg: np.ndarray, window_mask: np.ndarray | None) -> np.ndarray:
    """Restrict (images, channels, time) EEG array to window_mask columns."""
    arr = np.asarray(eeg_avg)
    if window_mask is None:
        return arr
    mask = np.asarray(window_mask, dtype=bool)
    if mask.ndim != 1 or not np.any(mask):
        raise ValueError("window_mask must be a non-empty 1D boolean mask")
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (images, channels, time) array, got {arr.shape}")
    if arr.shape[2] != mask.shape[0]:
        raise ValueError(f"window_mask length {mask.shape[0]} != time axis {arr.shape[2]}")
    return arr[:, :, mask]


def make_eeg_target(
    name: str,
    train_avg: np.ndarray,
    test_avg: np.ndarray,
    window_mask: np.ndarray | None,
) -> EEGTargetSet:
    return EEGTargetSet(
        name=name,
        train_window=np.ascontiguousarray(window_slice(train_avg, window_mask)),
        test_window=np.ascontiguousarray(window_slice(test_avg, window_mask)),
    )


def mean_window_pearson_r(
    predicted: np.ndarray,
    actual: np.ndarray,
    n_channels: int | None = None,
    n_times: int | None = None,
) -> float:
    """Mean Pearson r across channels then time points, matching accuracy_over_time + window_mean."""
    pred = np.asarray(predicted, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    if pred.shape != act.shape:
        raise ValueError(f"Shape mismatch {pred.shape} vs {act.shape}")
    n_images = pred.shape[0]
    if n_images < 2:
        return 0.0
    if pred.ndim == 3:
        n_channels = pred.shape[1]
        n_times = pred.shape[2]
    pred_2d = pred.reshape(n_images, -1)
    act_2d = act.reshape(n_images, -1)
    pred_c = pred_2d - pred_2d.mean(axis=0, keepdims=True)
    act_c = act_2d - act_2d.mean(axis=0, keepdims=True)
    num = np.sum(pred_c * act_c, axis=0)
    denom = np.sqrt(np.sum(pred_c * pred_c, axis=0) * np.sum(act_c * act_c, axis=0))
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    r = np.where(denom > 0.0, num / safe_denom, 0.0)
    if n_channels is not None and n_times is not None and r.size == n_channels * n_times:
        return float(np.mean(r.reshape(n_channels, n_times).mean(axis=0)))
    return float(np.mean(r))


def _torch_mean_window_pearson_r(
    pred_2d: "torch.Tensor",
    act_2d: "torch.Tensor",
    n_channels: int | None,
    n_times: int | None,
) -> float:
    n_images = int(pred_2d.shape[0])
    if n_images < 2:
        return 0.0
    pred_c = pred_2d - pred_2d.mean(dim=0, keepdim=True)
    act_c = act_2d - act_2d.mean(dim=0, keepdim=True)
    num = (pred_c * act_c).sum(dim=0)
    denom = torch.sqrt((pred_c * pred_c).sum(dim=0) * (act_c * act_c).sum(dim=0))
    zero = torch.zeros_like(num)
    safe_denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
    r = torch.where(denom > 0.0, num / safe_denom, zero)
    if n_channels is not None and n_times is not None and r.numel() == n_channels * n_times:
        return float(r.reshape(n_channels, n_times).mean(dim=0).mean().item())
    return float(r.mean().item())


def _cpu_eigh(sym_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        eigvals, eigvecs = scipy_eigh(sym_matrix, check_finite=False, driver="evd")
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(sym_matrix)
    return np.maximum(eigvals, 0.0), eigvecs


def _flatten_target(arr: np.ndarray) -> tuple[np.ndarray, int | None, int | None]:
    if arr.ndim == 3:
        return arr.reshape(arr.shape[0], -1), int(arr.shape[1]), int(arr.shape[2])
    if arr.ndim == 2:
        return arr, None, None
    raise ValueError(f"Expected 2D or 3D target array, got {arr.shape}")


class PrecomputedRidge:
    """Single-decomposition multi-alpha, multi-target Ridge solver.

    Computes the eigendecomposition of centered X^T X (when p <= n) or X X^T
    (when p > n) once in float64, on CUDA via PyTorch if available or on CPU
    via NumPy/SciPy BLAS.
    """

    def __init__(
        self,
        *,
        device: str,
        mode: str,
        n_samples_fit: int,
        n_features: int,
        x_mean: Any,
        x_centered: Any,
        eigvals: Any,
        eigvecs: Any,
        z_eval: Any | None,
    ) -> None:
        self.device = device
        self.mode = mode
        self.n_samples_fit_ = n_samples_fit
        self.n_features_ = n_features
        self.fit_split_ = "train"
        self._x_mean = x_mean
        self._x_centered = x_centered
        self._eigvals = eigvals
        self._eigvecs = eigvecs
        self._z_eval = z_eval

    @classmethod
    def fit(
        cls,
        train_x: np.ndarray,
        eval_x: np.ndarray | None = None,
        *,
        device: str = "auto",
    ) -> "PrecomputedRidge":
        x_np = np.asarray(train_x)
        if x_np.ndim != 2:
            raise ValueError(f"Expected 2D train_x, got {x_np.shape}")
        n_samples, n_features = int(x_np.shape[0]), int(x_np.shape[1])
        resolved = resolve_device(device)
        mode = "primal" if n_features <= n_samples else "dual"

        if resolved == "cuda":
            dev = torch.device("cuda")
            x_t = torch.as_tensor(x_np, device=dev, dtype=torch.float64)
            x_mean = x_t.mean(dim=0)
            x_c = x_t - x_mean
            gram = x_c.T @ x_c if mode == "primal" else x_c @ x_c.T
            eigvals, eigvecs = torch.linalg.eigh(gram)
            eigvals = torch.clamp(eigvals, min=0.0)
            z_eval = None
            if eval_x is not None:
                z_eval = cls._project_eval_torch(eval_x, x_mean, x_c, eigvecs, mode, dev)
            return cls(
                device="cuda",
                mode=mode,
                n_samples_fit=n_samples,
                n_features=n_features,
                x_mean=x_mean,
                x_centered=x_c,
                eigvals=eigvals,
                eigvecs=eigvecs,
                z_eval=z_eval,
            )

        x64 = np.asarray(x_np, dtype=np.float64)
        x_mean = x64.mean(axis=0)
        x_c = x64 - x_mean
        gram = x_c.T @ x_c if mode == "primal" else x_c @ x_c.T
        eigvals, eigvecs = _cpu_eigh(gram)
        z_eval = None
        if eval_x is not None:
            z_eval = cls._project_eval_cpu(eval_x, x_mean, x_c, eigvecs, mode)
        return cls(
            device="cpu",
            mode=mode,
            n_samples_fit=n_samples,
            n_features=n_features,
            x_mean=x_mean,
            x_centered=x_c,
            eigvals=eigvals,
            eigvecs=eigvecs,
            z_eval=z_eval,
        )

    @staticmethod
    def _project_eval_cpu(
        eval_x: np.ndarray,
        x_mean: np.ndarray,
        x_centered: np.ndarray,
        eigvecs: np.ndarray,
        mode: str,
    ) -> np.ndarray:
        x_eval = np.asarray(eval_x, dtype=np.float64)
        if x_eval.ndim != 2 or x_eval.shape[1] != x_mean.shape[0]:
            raise ValueError(f"eval_x shape {x_eval.shape} incompatible with {x_mean.shape[0]} features")
        x_eval_c = x_eval - x_mean
        if mode == "primal":
            return x_eval_c @ eigvecs
        return (x_eval_c @ x_centered.T) @ eigvecs

    @staticmethod
    def _project_eval_torch(
        eval_x: np.ndarray,
        x_mean: "torch.Tensor",
        x_centered: "torch.Tensor",
        eigvecs: "torch.Tensor",
        mode: str,
        dev: "torch.device",
    ) -> "torch.Tensor":
        x_eval = torch.as_tensor(np.asarray(eval_x), device=dev, dtype=torch.float64)
        if x_eval.ndim != 2 or x_eval.shape[1] != x_mean.shape[0]:
            raise ValueError(
                f"eval_x shape {tuple(x_eval.shape)} incompatible with {x_mean.shape[0]} features"
            )
        x_eval_c = x_eval - x_mean
        if mode == "primal":
            return x_eval_c @ eigvecs
        return (x_eval_c @ x_centered.T) @ eigvecs

    def _get_z_eval(self, eval_x: np.ndarray | None) -> Any:
        if eval_x is not None:
            if self.device == "cuda":
                return self._project_eval_torch(
                    eval_x,
                    self._x_mean,
                    self._x_centered,
                    self._eigvecs,
                    self.mode,
                    torch.device("cuda"),
                )
            return self._project_eval_cpu(
                eval_x, self._x_mean, self._x_centered, self._eigvecs, self.mode
            )
        if self._z_eval is None:
            raise ValueError("eval_x must be provided at fit() or call time")
        return self._z_eval

    def _prepare_target(
        self,
        train_y_flat: np.ndarray,
        standardize: bool = True,
    ) -> tuple[Any, Any, TrainOnlyStandardizer | None]:
        y_arr = np.asarray(train_y_flat)
        if y_arr.ndim != 2 or y_arr.shape[0] != self.n_samples_fit_:
            raise ValueError(
                f"train_y_flat shape {y_arr.shape} incompatible with {self.n_samples_fit_} fit samples"
            )
        standardizer: TrainOnlyStandardizer | None = None
        if standardize:
            standardizer = fit_standardizer_on_training(y_arr)
            y_work = np.asarray(standardizer.transform(y_arr), dtype=np.float64)
        else:
            y_work = np.asarray(y_arr, dtype=np.float64)

        if self.device == "cuda":
            dev = torch.device("cuda")
            y_t = torch.as_tensor(y_work, device=dev, dtype=torch.float64)
            y_mean = y_t.mean(dim=0)
            y_c = y_t - y_mean
            if self.mode == "primal":
                proj = self._eigvecs.T @ (self._x_centered.T @ y_c)
            else:
                proj = self._eigvecs.T @ y_c
            return proj, y_mean, standardizer

        y_mean = y_work.mean(axis=0)
        y_c = y_work - y_mean
        if self.mode == "primal":
            proj = self._eigvecs.T @ (self._x_centered.T @ y_c)
        else:
            proj = self._eigvecs.T @ y_c
        return proj, y_mean, standardizer

    @staticmethod
    def _inv_reg_cpu(eigvals: np.ndarray, alpha: float) -> np.ndarray:
        a = float(alpha)
        if a < 0.0:
            raise ValueError(f"alpha must be non-negative, got {a}")
        if a == 0.0:
            eps = max(float(eigvals.max()) * 1e-12, 1e-15) if eigvals.size else 1e-15
            return np.where(eigvals > eps, 1.0 / np.where(eigvals > eps, eigvals, 1.0), 0.0)
        return 1.0 / (eigvals + a)

    @staticmethod
    def _inv_reg_torch(eigvals: "torch.Tensor", alpha: float) -> "torch.Tensor":
        a = float(alpha)
        if a < 0.0:
            raise ValueError(f"alpha must be non-negative, got {a}")
        if a == 0.0:
            max_ev = float(eigvals.max().item()) if eigvals.numel() else 0.0
            eps = max(max_ev * 1e-12, 1e-15)
            safe = torch.where(eigvals > eps, eigvals, torch.ones_like(eigvals))
            return torch.where(eigvals > eps, 1.0 / safe, torch.zeros_like(eigvals))
        return 1.0 / (eigvals + a)

    def predict_alphas(
        self,
        train_y_flat: np.ndarray,
        alphas: Sequence[float],
        *,
        eval_x: np.ndarray | None = None,
        standardize: bool = True,
    ) -> dict[float, np.ndarray]:
        """Predict unstandardized targets on eval_x for every alpha in alphas."""
        z_eval = self._get_z_eval(eval_x)
        proj, y_mean, standardizer = self._prepare_target(train_y_flat, standardize=standardize)
        out: dict[float, np.ndarray] = {}

        if self.device == "cuda":
            dev = torch.device("cuda")
            scale_t = (
                torch.as_tensor(standardizer.scale_, device=dev, dtype=torch.float64)
                if standardizer is not None
                else None
            )
            mean_t = (
                torch.as_tensor(standardizer.mean_, device=dev, dtype=torch.float64)
                if standardizer is not None
                else None
            )
            for alpha in alphas:
                a = float(alpha)
                inv = self._inv_reg_torch(self._eigvals, a)
                pred = z_eval @ (proj * inv[:, None]) + y_mean
                if scale_t is not None and mean_t is not None:
                    pred = pred * scale_t + mean_t
                out[a] = pred.detach().cpu().numpy()
            return out

        for alpha in alphas:
            a = float(alpha)
            inv = self._inv_reg_cpu(self._eigvals, a)
            pred = z_eval @ (proj * inv[:, None]) + y_mean
            if standardizer is not None:
                pred = pred * standardizer.scale_ + standardizer.mean_
            out[a] = pred
        return out

    def score_eeg_alphas(
        self,
        train_avg: np.ndarray,
        eval_avg: np.ndarray,
        window_mask: np.ndarray | None,
        alphas: Sequence[float],
        *,
        eval_x: np.ndarray | None = None,
    ) -> dict[float, float]:
        """Score all alphas on windowed EEG targets (train-only standardizer)."""
        train_win = window_slice(train_avg, window_mask)
        eval_win = window_slice(eval_avg, window_mask)
        train_flat, n_channels, n_times = _flatten_target(train_win)
        eval_flat, eval_c, eval_t = _flatten_target(eval_win)
        if train_flat.shape[1] != eval_flat.shape[1] or n_channels != eval_c or n_times != eval_t:
            raise ValueError(f"Target shape mismatch {train_win.shape} vs {eval_win.shape}")

        z_eval = self._get_z_eval(eval_x)
        proj, y_mean, standardizer = self._prepare_target(train_flat, standardize=True)
        assert standardizer is not None
        scores: dict[float, float] = {}

        if self.device == "cuda":
            dev = torch.device("cuda")
            scale_t = torch.as_tensor(standardizer.scale_, device=dev, dtype=torch.float64)
            mean_t = torch.as_tensor(standardizer.mean_, device=dev, dtype=torch.float64)
            eval_t_gpu = torch.as_tensor(
                np.asarray(eval_flat, dtype=np.float64), device=dev, dtype=torch.float64
            )
            for alpha in alphas:
                a = float(alpha)
                inv = self._inv_reg_torch(self._eigvals, a)
                pred = (z_eval @ (proj * inv[:, None]) + y_mean) * scale_t + mean_t
                scores[a] = _torch_mean_window_pearson_r(pred, eval_t_gpu, n_channels, n_times)
            return scores

        eval_64 = np.asarray(eval_flat, dtype=np.float64)
        for alpha in alphas:
            a = float(alpha)
            inv = self._inv_reg_cpu(self._eigvals, a)
            pred = (z_eval @ (proj * inv[:, None]) + y_mean) * standardizer.scale_ + standardizer.mean_
            scores[a] = mean_window_pearson_r(pred, eval_64, n_channels=n_channels, n_times=n_times)
        return scores

    def choose_alpha(
        self,
        train_avg: np.ndarray,
        val_avg: np.ndarray,
        window_mask: np.ndarray | None,
        alpha_grid: Sequence[float],
        *,
        default_alpha: float = 100.0,
        eval_x: np.ndarray | None = None,
    ) -> tuple[float, float, dict[float, float]]:
        """Evaluate all alpha_grid values in one pass and return (best_alpha, best_r, all_scores)."""
        alpha_scores = self.score_eeg_alphas(
            train_avg, val_avg, window_mask, alpha_grid, eval_x=eval_x
        )
        best_alpha = float(default_alpha)
        best_score = -1e9
        for alpha in alpha_grid:
            a = float(alpha)
            score = alpha_scores[a]
            if score > best_score:
                best_score = score
                best_alpha = a
        return best_alpha, float(best_score), alpha_scores

    def close(self) -> None:
        self._x_mean = None
        self._x_centered = None
        self._eigvals = None
        self._eigvecs = None
        self._z_eval = None
        if self.device == "cuda" and torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


def fast_eeg_score(
    train_x: np.ndarray,
    test_x: np.ndarray,
    train_avg: np.ndarray,
    test_avg: np.ndarray,
    window_mask: np.ndarray | None,
    alpha: float,
    *,
    device: str = "auto",
) -> float:
    solver = PrecomputedRidge.fit(train_x, eval_x=test_x, device=device)
    try:
        return solver.score_eeg_alphas(train_avg, test_avg, window_mask, [float(alpha)])[
            float(alpha)
        ]
    finally:
        solver.close()


def fast_choose_eeg_alpha_with_score(
    train_x: np.ndarray,
    val_x: np.ndarray,
    train_avg: np.ndarray,
    val_avg: np.ndarray,
    window_mask: np.ndarray | None,
    alpha_grid: Sequence[float],
    *,
    default_alpha: float = 100.0,
    device: str = "auto",
) -> tuple[float, float]:
    solver = PrecomputedRidge.fit(train_x, eval_x=val_x, device=device)
    try:
        best_alpha, best_score, _ = solver.choose_alpha(
            train_avg,
            val_avg,
            window_mask,
            alpha_grid,
            default_alpha=default_alpha,
        )
        return best_alpha, best_score
    finally:
        solver.close()


def fast_choose_eeg_alpha(
    train_x: np.ndarray,
    val_x: np.ndarray,
    train_avg: np.ndarray,
    val_avg: np.ndarray,
    window_mask: np.ndarray | None,
    alpha_grid: Sequence[float],
    *,
    default_alpha: float = 100.0,
    device: str = "auto",
) -> float:
    best_alpha, _ = fast_choose_eeg_alpha_with_score(
        train_x,
        val_x,
        train_avg,
        val_avg,
        window_mask,
        alpha_grid,
        default_alpha=default_alpha,
        device=device,
    )
    return best_alpha


def score_feature_matrix_targets(
    train_x: np.ndarray,
    test_x: np.ndarray,
    targets: Sequence[EEGTargetSet],
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    alpha_grid: Sequence[float],
    *,
    default_alpha: float = 100.0,
    device: str = "auto",
    shuffled_target_names: Iterable[str] = (),
    shuffle_seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Score one (train_x, test_x) matrix across many EEGTargetSets with two decompositions.

    1. Fit-split decomposition (train_x[fit_idx] -> train_x[val_idx]) selects best alpha
       across alpha_grid for every target.
    2. Full-train decomposition (train_x -> test_x) computes held-out test EEG r (and
       optional row-shuffled control via exact permutation invariance of X^T X) for every target.
    """
    fit_idx_arr = np.asarray(fit_idx, dtype=np.int64)
    val_idx_arr = np.asarray(val_idx, dtype=np.int64)
    shuffled_set = set(shuffled_target_names)

    chosen: dict[str, tuple[float, float]] = {}
    fit_solver = PrecomputedRidge.fit(
        train_x[fit_idx_arr], eval_x=train_x[val_idx_arr], device=device
    )
    try:
        for target in targets:
            best_alpha, val_r, _ = fit_solver.choose_alpha(
                target.train_window[fit_idx_arr],
                target.train_window[val_idx_arr],
                None,
                alpha_grid,
                default_alpha=default_alpha,
            )
            chosen[target.name] = (best_alpha, val_r)
    finally:
        fit_solver.close()

    inv_shuffle: np.ndarray | None = None
    if shuffled_set:
        shuffled_idx = np.random.default_rng(int(shuffle_seed)).permutation(len(train_x))
        inv_shuffle = np.argsort(shuffled_idx)

    results: dict[str, dict[str, float]] = {}
    train_solver = PrecomputedRidge.fit(train_x, eval_x=test_x, device=device)
    try:
        for target in targets:
            alpha, val_r = chosen[target.name]
            test_r = train_solver.score_eeg_alphas(
                target.train_window, target.test_window, None, [alpha]
            )[alpha]
            entry: dict[str, float] = {
                "eeg_r": float(test_r),
                "alpha": float(alpha),
                "val_eeg_r": float(val_r),
            }
            if target.name in shuffled_set and inv_shuffle is not None:
                shuffled_r = train_solver.score_eeg_alphas(
                    target.train_window[inv_shuffle], target.test_window, None, [alpha]
                )[alpha]
                entry["shuffled_eeg_r"] = float(shuffled_r)
            results[target.name] = entry
    finally:
        train_solver.close()

    return results


def _score_grid_worker(task: tuple[Any, ...]) -> tuple[str, dict[str, dict[str, float]]]:
    (
        key,
        train_x,
        test_x,
        targets,
        fit_idx,
        val_idx,
        alpha_grid,
        default_alpha,
        shuffled_target_names,
        shuffle_seed,
    ) = task
    scored = score_feature_matrix_targets(
        train_x,
        test_x,
        targets,
        fit_idx,
        val_idx,
        alpha_grid,
        default_alpha=default_alpha,
        device="cpu",
        shuffled_target_names=shuffled_target_names,
        shuffle_seed=shuffle_seed,
    )
    return key, scored


def score_feature_grid(
    feature_pairs: Sequence[tuple[str, np.ndarray, np.ndarray]],
    targets: Sequence[EEGTargetSet],
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    alpha_grid: Sequence[float],
    *,
    default_alpha: float = 100.0,
    device: str = "auto",
    max_workers: int = 1,
    shuffled_target_names: Iterable[str] = (),
    shuffle_seed: int = 0,
) -> dict[str, dict[str, dict[str, float]]]:
    """Score multiple independent feature matrices, optionally sharded across CPU workers."""
    resolved = resolve_device(device)
    shuffled_tuple = tuple(shuffled_target_names)
    if resolved == "cuda" or int(max_workers) <= 1 or len(feature_pairs) <= 1:
        return {
            key: score_feature_matrix_targets(
                train_x,
                test_x,
                targets,
                fit_idx,
                val_idx,
                alpha_grid,
                default_alpha=default_alpha,
                device=resolved,
                shuffled_target_names=shuffled_tuple,
                shuffle_seed=shuffle_seed,
            )
            for key, train_x, test_x in feature_pairs
        }

    tasks = [
        (
            key,
            train_x,
            test_x,
            targets,
            fit_idx,
            val_idx,
            tuple(float(a) for a in alpha_grid),
            float(default_alpha),
            shuffled_tuple,
            int(shuffle_seed),
        )
        for key, train_x, test_x in feature_pairs
    ]
    out: dict[str, dict[str, dict[str, float]]] = {}
    with ProcessPoolExecutor(max_workers=int(max_workers)) as pool:
        for key, scored in pool.map(_score_grid_worker, tasks):
            out[key] = scored
    return out
