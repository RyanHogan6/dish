"""Unit tests for fast batched Ridge scoring and incremental checkpoint/resume."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_round1_subjects import score_round1_blocks
from src.checkpoint import CheckpointStore
from src.fast_ridge import (
    EEGTargetSet,
    PrecomputedRidge,
    fast_choose_eeg_alpha,
    fast_eeg_score,
    make_eeg_target,
    mean_window_pearson_r,
    score_feature_grid,
    score_feature_matrix_targets,
)
from src.metrics import accuracy_over_time, window_mean
from src.round1 import choose_eeg_alpha, eeg_score
from src.targets import fit_standardizer_on_training

ALPHA_GRID = [1.0, 10.0, 100.0, 1000.0, 10000.0]


def _sklearn_eeg_score(
    train_x: np.ndarray,
    test_x: np.ndarray,
    train_avg: np.ndarray,
    test_avg: np.ndarray,
    window_mask: np.ndarray,
    alpha: float,
) -> float:
    flat = train_avg.reshape(train_avg.shape[0], -1)
    standardizer = fit_standardizer_on_training(flat)
    model = Ridge(alpha=float(alpha), fit_intercept=True, random_state=0)
    model.fit(train_x, standardizer.transform(flat))
    pred = model.predict(test_x) * standardizer.scale_ + standardizer.mean_
    pred = pred.reshape(test_x.shape[0], train_avg.shape[1], train_avg.shape[2])
    return float(window_mean(accuracy_over_time(pred, test_avg), window_mask))


def _sklearn_choose_alpha(
    train_x: np.ndarray,
    val_x: np.ndarray,
    train_avg: np.ndarray,
    val_avg: np.ndarray,
    window_mask: np.ndarray,
    alpha_grid: list[float],
    default_alpha: float = 100.0,
) -> float:
    best_alpha = float(default_alpha)
    best = -1e9
    for alpha in alpha_grid:
        score = _sklearn_eeg_score(train_x, val_x, train_avg, val_avg, window_mask, alpha)
        if score > best:
            best = score
            best_alpha = float(alpha)
    return best_alpha


def _synthetic_eeg_problem(
    seed: int,
    n_train: int,
    n_test: int,
    n_features: int,
    n_subjects: int = 3,
    n_channels: int = 5,
    n_times: int = 20,
):
    rng = np.random.default_rng(seed)
    train_x = rng.poisson(1.5, size=(n_train, n_features)).astype(np.float32)
    test_x = rng.poisson(1.5, size=(n_test, n_features)).astype(np.float32)
    # Include a constant column and a collinear column to exercise rank deficiency.
    train_x[:, 0] = 0.0
    test_x[:, 0] = 0.0
    if n_features >= 3:
        train_x[:, 1] = 2.0 * train_x[:, 2] + 0.5
        test_x[:, 1] = 2.0 * test_x[:, 2] + 0.5

    window_mask = np.zeros(n_times, dtype=bool)
    window_mask[4:11] = True

    subjects = {}
    for s_idx in range(n_subjects):
        w = rng.normal(scale=0.15, size=(n_features, n_channels * n_times))
        bias = rng.normal(scale=1.0, size=(1, n_channels * n_times))
        tr_y = (train_x @ w + bias + rng.normal(scale=0.8, size=(n_train, n_channels * n_times))).reshape(
            n_train, n_channels, n_times
        )
        te_y = (test_x @ w + bias + rng.normal(scale=0.8, size=(n_test, n_channels * n_times))).reshape(
            n_test, n_channels, n_times
        )
        # Include a constant target column to verify zero-variance handling.
        tr_y[:, 0, 5] = 3.25
        te_y[:, 0, 5] = 3.25
        subjects[f"sub-{s_idx + 1:02d}"] = (tr_y.astype(np.float64), te_y.astype(np.float64))

    return train_x, test_x, subjects, window_mask


def test_fast_ridge_parity_primal_and_dual_across_alphas_and_subjects():
    for n_train, n_features in ((140, 32), (50, 96)):
        train_x, test_x, subjects, window_mask = _synthetic_eeg_problem(
            seed=100 + n_features,
            n_train=n_train,
            n_test=25,
            n_features=n_features,
            n_subjects=3,
        )
        solver = PrecomputedRidge.fit(train_x, eval_x=test_x, device="cpu")
        expected_mode = "primal" if n_features <= n_train else "dual"
        assert solver.mode == expected_mode
        assert solver.fit_split_ == "train"
        assert solver.n_samples_fit_ == n_train

        max_diff = 0.0
        for _, (tr_avg, te_avg) in subjects.items():
            fast_scores = solver.score_eeg_alphas(tr_avg, te_avg, window_mask, ALPHA_GRID)
            for alpha in ALPHA_GRID:
                ref = _sklearn_eeg_score(train_x, test_x, tr_avg, te_avg, window_mask, alpha)
                diff = abs(fast_scores[alpha] - ref)
                max_diff = max(max_diff, diff)
                assert diff <= 1e-5, f"mode={expected_mode} alpha={alpha} diff={diff}"

        # Also verify round1.eeg_score / choose_eeg_alpha wrappers.
        tr0, te0 = subjects["sub-01"]
        cfg = {"seed": 0, "ridge": {"alpha": 100.0, "alpha_grid": ALPHA_GRID}}
        n_fit = int(0.8 * n_train)
        fit_idx = np.arange(0, n_fit)
        val_idx = np.arange(n_fit, n_train)
        ref_alpha = _sklearn_choose_alpha(
            train_x[fit_idx], train_x[val_idx], tr0[fit_idx], tr0[val_idx], window_mask, ALPHA_GRID
        )
        got_alpha = choose_eeg_alpha(
            train_x[fit_idx], train_x[val_idx], tr0[fit_idx], tr0[val_idx], window_mask, cfg
        )
        assert got_alpha == ref_alpha
        ref_r = _sklearn_eeg_score(train_x, test_x, tr0, te0, window_mask, ref_alpha)
        got_r = eeg_score(train_x, test_x, tr0, te0, window_mask, got_alpha, 0)
        assert abs(got_r - ref_r) <= 1e-5
        assert max_diff <= 1e-5
        solver.close()


def test_batched_targets_and_shuffled_parity_primal_and_dual():
    for n_train, n_features in ((120, 24), (45, 80)):
        train_x, test_x, subjects, window_mask = _synthetic_eeg_problem(
            seed=200 + n_features,
            n_train=n_train,
            n_test=20,
            n_features=n_features,
            n_subjects=3,
        )
        n_fit = int(0.75 * n_train)
        fit_idx = np.arange(0, n_fit)
        val_idx = np.arange(n_fit, n_train)
        names = list(subjects)

        targets = [
            make_eeg_target(name, subjects[name][0], subjects[name][1], window_mask)
            for name in names
        ]
        avg_tr = np.mean([subjects[s][0] for s in names], axis=0)
        avg_te = np.mean([subjects[s][1] for s in names], axis=0)
        targets.append(make_eeg_target("average", avg_tr, avg_te, window_mask))

        batched = score_feature_matrix_targets(
            train_x,
            test_x,
            targets,
            fit_idx,
            val_idx,
            ALPHA_GRID,
            default_alpha=100.0,
            device="cpu",
            shuffled_target_names=names,
            shuffle_seed=0,
        )

        shuffled_idx = np.random.default_rng(0).permutation(len(train_x))
        for name in names:
            tr_avg, te_avg = subjects[name]
            ref_alpha = _sklearn_choose_alpha(
                train_x[fit_idx],
                train_x[val_idx],
                tr_avg[fit_idx],
                tr_avg[val_idx],
                window_mask,
                ALPHA_GRID,
            )
            ref_r = _sklearn_eeg_score(train_x, test_x, tr_avg, te_avg, window_mask, ref_alpha)
            ref_shuf = _sklearn_eeg_score(
                train_x[shuffled_idx], test_x, tr_avg, te_avg, window_mask, ref_alpha
            )
            assert batched[name]["alpha"] == ref_alpha
            assert abs(batched[name]["eeg_r"] - ref_r) <= 1e-5
            assert abs(batched[name]["shuffled_eeg_r"] - ref_shuf) <= 1e-5

        ref_avg_alpha = _sklearn_choose_alpha(
            train_x[fit_idx],
            train_x[val_idx],
            avg_tr[fit_idx],
            avg_tr[val_idx],
            window_mask,
            ALPHA_GRID,
        )
        ref_avg_r = _sklearn_eeg_score(train_x, test_x, avg_tr, avg_te, window_mask, ref_avg_alpha)
        assert batched["average"]["alpha"] == ref_avg_alpha
        assert abs(batched["average"]["eeg_r"] - ref_avg_r) <= 1e-5


def test_fast_ridge_standardizer_is_strictly_train_only():
    train_x, test_x, subjects, window_mask = _synthetic_eeg_problem(
        seed=301, n_train=80, n_test=16, n_features=16, n_subjects=1
    )
    tr_avg, te_avg = subjects["sub-01"]
    solver = PrecomputedRidge.fit(train_x, eval_x=test_x, device="cpu")
    pred_a = solver.predict_alphas(
        tr_avg[:, :, window_mask].reshape(len(tr_avg), -1), [10.0, 100.0]
    )
    # Perturbing test_avg cannot affect predictions from train_x/tr_avg.
    te_shifted = te_avg * 1000.0 + 5000.0
    score_a = solver.score_eeg_alphas(tr_avg, te_avg, window_mask, [10.0])[10.0]
    score_b = solver.score_eeg_alphas(tr_avg, te_shifted, window_mask, [10.0])[10.0]
    assert abs(score_a - score_b) <= 1e-12
    assert pred_a[10.0].shape == (len(test_x), tr_avg.shape[1] * int(window_mask.sum()))
    assert mean_window_pearson_r(te_avg[:1, :, window_mask], te_avg[:1, :, window_mask]) == 0.0
    solver.close()


def test_score_feature_grid_parallel_matches_sequential():
    train_x1, test_x1, subjects, window_mask = _synthetic_eeg_problem(
        seed=401, n_train=90, n_test=18, n_features=16, n_subjects=2
    )
    rng = np.random.default_rng(402)
    train_x2 = rng.normal(size=train_x1.shape).astype(np.float32)
    test_x2 = rng.normal(size=test_x1.shape).astype(np.float32)
    fit_idx = np.arange(0, 70)
    val_idx = np.arange(70, 90)
    targets = [
        make_eeg_target(name, subjects[name][0], subjects[name][1], window_mask)
        for name in subjects
    ]
    pairs = [("enc_a", train_x1, test_x1), ("enc_b", train_x2, test_x2)]
    seq = score_feature_grid(
        pairs, targets, fit_idx, val_idx, ALPHA_GRID, device="cpu", max_workers=1
    )
    par = score_feature_grid(
        pairs, targets, fit_idx, val_idx, ALPHA_GRID, device="cpu", max_workers=2
    )
    assert json.dumps(seq, sort_keys=True) == json.dumps(par, sort_keys=True)


def test_checkpoint_interrupt_resume_bit_for_bit_and_single_spike_load(tmp_path, monkeypatch):
    rng = np.random.default_rng(505)
    n_train, n_test = 100, 20
    n_channels, n_times = 4, 16
    window_mask = np.zeros(n_times, dtype=bool)
    window_mask[3:9] = True
    fit_idx = np.arange(0, 80, dtype=np.int64)
    val_idx = np.arange(80, 100, dtype=np.int64)

    encoders = ("dino", "vae")
    loaded_subjects = ["sub-01", "sub-02", "sub-03"]
    wirings = [0, 1]
    noises = [11, 22]

    # Build synthetic subject EEG and noise ceilings.
    full_train_eeg = {}
    full_test_eeg = {}
    train_windows = {}
    test_windows = {}
    ceilings = {}
    base_signal_tr = rng.normal(size=(n_train, 12))
    base_signal_te = rng.normal(size=(n_test, 12))
    for idx, subject in enumerate(loaded_subjects):
        w = rng.normal(scale=0.3, size=(12, n_channels * n_times))
        tr = (base_signal_tr @ w + rng.normal(scale=0.7, size=(n_train, n_channels * n_times))).reshape(
            n_train, n_channels, n_times
        )
        te = (base_signal_te @ w + rng.normal(scale=0.7, size=(n_test, n_channels * n_times))).reshape(
            n_test, n_channels, n_times
        )
        full_train_eeg[subject] = tr
        full_test_eeg[subject] = te
        train_windows[subject] = np.ascontiguousarray(tr[:, :, window_mask])
        test_windows[subject] = np.ascontiguousarray(te[:, :, window_mask])
        ceilings[subject] = {"ceiling": 0.7 + 0.05 * idx}

    # Build synthetic pulses + on-disk .npy spike files.
    spike_dir = tmp_path / "spikes"
    spike_dir.mkdir()
    settings = {}
    for setting in ("full", "matched"):
        pulse_map = {}
        records = []
        for enc in encoders:
            proj = rng.normal(scale=0.5, size=(12, 16))
            tr_p = (base_signal_tr @ proj + rng.normal(scale=0.4, size=(n_train, 16))).reshape(
                n_train, 4, 4
            ).astype(np.float32)
            te_p = (base_signal_te @ proj + rng.normal(scale=0.4, size=(n_test, 16))).reshape(
                n_test, 4, 4
            ).astype(np.float32)
            pulse_map[enc] = (tr_p, te_p)
            for condition in ("connections_on", "connections_off"):
                for wiring in wirings:
                    for noise_seed in noises:
                        stem = f"{setting}_{condition}_{enc}_w{wiring}_n{noise_seed}"
                        tr_path = spike_dir / f"{stem}_train.npy"
                        te_path = spike_dir / f"{stem}_test.npy"
                        sp_proj = rng.normal(scale=0.3, size=(12, 24))
                        tr_sp = (
                            base_signal_tr @ sp_proj + rng.normal(scale=0.6, size=(n_train, 24))
                        ).reshape(n_train, 3, 8).astype(np.float16)
                        te_sp = (
                            base_signal_te @ sp_proj + rng.normal(scale=0.6, size=(n_test, 24))
                        ).reshape(n_test, 3, 8).astype(np.float16)
                        np.save(tr_path, tr_sp)
                        np.save(te_path, te_sp)
                        records.append(
                            {
                                "setting": setting,
                                "condition": condition,
                                "encoder": enc,
                                "wiring_seed": wiring,
                                "noise_seed": noise_seed,
                                "train_path": str(tr_path),
                                "test_path": str(te_path),
                            }
                        )
        settings[setting] = (pulse_map, records)

    config = {
        "seed": 0,
        "ridge": {"alpha": 100.0, "alpha_grid": ALPHA_GRID},
    }

    # Count spike .npy loads during a clean run: each spike file must be loaded exactly once.
    import scripts.run_round1_subjects as r1_mod

    load_counts: dict[str, int] = {}
    orig_flat = r1_mod._flat_from_path

    def counting_flat(path):
        key = str(path)
        load_counts[key] = load_counts.get(key, 0) + 1
        return orig_flat(path)

    monkeypatch.setattr(r1_mod, "_flat_from_path", counting_flat)

    clean_commits: list[str] = []
    clean_store = CheckpointStore(
        tmp_path / "clean_ckpts",
        progress_path=tmp_path / "clean_progress.md",
        title="Clean test run",
        on_checkpoint=lambda key, _p: clean_commits.append(key),
    )
    clean_result = score_round1_blocks(
        loaded_subjects=loaded_subjects,
        train_windows=train_windows,
        test_windows=test_windows,
        ceilings=ceilings,
        settings=settings,
        fit_idx=fit_idx,
        val_idx=val_idx,
        config=config,
        checkpoint_store=clean_store,
        encoders=encoders,
        device="cpu",
    )
    clean_store.finish()

    # 2 settings x 2 conditions x 2 encoders x 2 wirings x 2 noises = 32 train + 32 test files, each loaded once.
    assert len(load_counts) == 64
    assert all(count == 1 for count in load_counts.values())
    # 2 settings x (2 no_dish + 2 conditions x 2 encoders x 2 wirings) = 20 checkpoints + 1 __complete__.
    assert len(clean_commits) == 21
    assert clean_commits[-1] == "__complete__"
    progress_text = (tmp_path / "clean_progress.md").read_text(encoding="utf-8")
    assert "**completed**" in progress_text
    assert "`20/20`" in progress_text

    # Verify parity of clean_result against brute-force sklearn Ridge on a sample of blocks.
    per_subject_clean, _, avg_clean, loso_clean = clean_result
    tr_p0, te_p0 = settings["full"][0]["dino"]
    tr_x0 = tr_p0.reshape(n_train, -1)
    te_x0 = te_p0.reshape(n_test, -1)
    for subject in loaded_subjects:
        ref_a = _sklearn_choose_alpha(
            tr_x0[fit_idx],
            tr_x0[val_idx],
            full_train_eeg[subject][fit_idx],
            full_train_eeg[subject][val_idx],
            window_mask,
            ALPHA_GRID,
        )
        ref_r = _sklearn_eeg_score(
            tr_x0, te_x0, full_train_eeg[subject], full_test_eeg[subject], window_mask, ref_a
        )
        got = per_subject_clean[subject]["full"]["dino"]
        assert got["no_dish_alpha"] == ref_a
        assert abs(got["no_dish_eeg_r"] - ref_r) <= 1e-5

    avg_tr_full = np.mean([full_train_eeg[s] for s in loaded_subjects], axis=0)
    avg_te_full = np.mean([full_test_eeg[s] for s in loaded_subjects], axis=0)
    ref_avg_a = _sklearn_choose_alpha(
        tr_x0[fit_idx], tr_x0[val_idx], avg_tr_full[fit_idx], avg_tr_full[val_idx], window_mask, ALPHA_GRID
    )
    ref_avg_r = _sklearn_eeg_score(tr_x0, te_x0, avg_tr_full, avg_te_full, window_mask, ref_avg_a)
    assert abs(avg_clean["full"]["dino"]["no_dish_eeg_r"] - ref_avg_r) <= 1e-5

    others_tr = np.mean([full_train_eeg[s] for s in loaded_subjects if s != "sub-01"], axis=0)
    ref_loso_a = _sklearn_choose_alpha(
        tr_x0[fit_idx], tr_x0[val_idx], others_tr[fit_idx], others_tr[val_idx], window_mask, ALPHA_GRID
    )
    ref_loso_r = _sklearn_eeg_score(
        tr_x0, te_x0, others_tr, full_test_eeg["sub-01"], window_mask, ref_loso_a
    )
    assert abs(loso_clean["full"]["sub-01"]["dino"]["no_dish_eeg_r"] - ref_loso_r) <= 1e-5

    # Simulate a preemption after 7 checkpoints, then resume on the same directory.
    class SimulatedPreemption(RuntimeError):
        pass

    resume_dir = tmp_path / "resume_ckpts"
    resume_progress = tmp_path / "resume_progress.md"
    first_pass_commits: list[str] = []

    def interrupt_after_7(key: str, _path: Path) -> None:
        first_pass_commits.append(key)
        if len(first_pass_commits) == 7:
            raise SimulatedPreemption("preempted after 7 checkpoints")

    load_counts.clear()
    store_pass1 = CheckpointStore(
        resume_dir,
        progress_path=resume_progress,
        title="Interruptible run",
        on_checkpoint=interrupt_after_7,
    )
    try:
        score_round1_blocks(
            loaded_subjects=loaded_subjects,
            train_windows=train_windows,
            test_windows=test_windows,
            ceilings=ceilings,
            settings=settings,
            fit_idx=fit_idx,
            val_idx=val_idx,
            config=config,
            checkpoint_store=store_pass1,
            encoders=encoders,
            device="cpu",
        )
    except SimulatedPreemption:
        pass
    else:
        raise AssertionError("Expected SimulatedPreemption")

    assert len(first_pass_commits) == 7
    assert resume_progress.is_file()
    assert "`7/20`" in resume_progress.read_text(encoding="utf-8")

    # Resume pass must NOT reload spikes from already-completed blocks and must match bit-for-bit.
    second_pass_commits: list[str] = []
    store_pass2 = CheckpointStore(
        resume_dir,
        progress_path=resume_progress,
        title="Interruptible run",
        on_checkpoint=lambda key, _p: second_pass_commits.append(key),
    )
    resumed_result = score_round1_blocks(
        loaded_subjects=loaded_subjects,
        train_windows=train_windows,
        test_windows=test_windows,
        ceilings=ceilings,
        settings=settings,
        fit_idx=fit_idx,
        val_idx=val_idx,
        config=config,
        checkpoint_store=store_pass2,
        encoders=encoders,
        device="cpu",
    )
    store_pass2.finish()

    assert len(second_pass_commits) == (20 - 7) + 1
    assert "resumed checkpoints: `7` | computed this run: `13`" in resume_progress.read_text(
        encoding="utf-8"
    )
    # Every spike file loaded at most once across pass1 + pass2 combined.
    assert len(load_counts) == 64
    assert all(count == 1 for count in load_counts.values())
    # Bit-for-bit identical output across clean vs interrupted+resumed runs.
    assert json.dumps(resumed_result, sort_keys=True) == json.dumps(clean_result, sort_keys=True)


def test_modal_app_commits_volume_on_every_checkpoint():
    modal_source = (ROOT / "scripts" / "modal_app.py").read_text(encoding="utf-8")
    assert "def _commit_on_checkpoint(" in modal_source
    assert "volume.commit()" in modal_source.split("def _commit_on_checkpoint(")[1].split("def _run_round1_stage(")[0]
    assert "on_checkpoint=_commit_on_checkpoint" in modal_source


def test_checkpoint_env_hook_invoked(tmp_path, monkeypatch):
    marker = tmp_path / "hook_log.txt"
    monkeypatch.setenv(
        "DISH_CHECKPOINT_HOOK_CMD",
        f'printf "%s\\n" "$DISH_CHECKPOINT_KEY" >> "{marker}"',
    )
    store = CheckpointStore(
        tmp_path / "ckpts",
        progress_path=tmp_path / "progress.md",
        total_units=2,
    )
    store.save("block_a", {"r": 0.42}, progress_summary="r=0.4200")
    store.save("block_b", {"r": 0.45}, progress_summary="r=0.4500")
    assert marker.read_text(encoding="utf-8").splitlines() == ["block_a", "block_b"]
    assert store.load("block_a") == {"r": 0.42}
    assert fast_eeg_score.__name__ == "fast_eeg_score"
    assert fast_choose_eeg_alpha.__name__ == "fast_choose_eeg_alpha"


def test_torch_ridge_helpers_match_cpu_numpy():
    import torch
    from src.fast_ridge import _torch_mean_window_pearson_r

    rng = np.random.default_rng(777)
    for n_train, n_features in ((60, 16), (24, 48)):
        train_x, test_x, subjects, window_mask = _synthetic_eeg_problem(
            seed=700 + n_features,
            n_train=n_train,
            n_test=15,
            n_features=n_features,
            n_subjects=1,
        )
        tr_avg, te_avg = subjects["sub-01"]
        dev = torch.device("cpu")
        x_t = torch.as_tensor(train_x, device=dev, dtype=torch.float64)
        xm = x_t.mean(dim=0)
        xc = x_t - xm
        mode = "primal" if n_features <= n_train else "dual"
        gram = xc.T @ xc if mode == "primal" else xc @ xc.T
        eigvals, eigvecs = torch.linalg.eigh(gram)
        eigvals = torch.clamp(eigvals, min=0.0)
        z_eval = PrecomputedRidge._project_eval_torch(test_x, xm, xc, eigvecs, mode, dev)

        tr_win = tr_avg[:, :, window_mask]
        te_win = te_avg[:, :, window_mask]
        tr_flat = tr_win.reshape(n_train, -1)
        te_flat = te_win.reshape(len(test_x), -1)
        std = fit_standardizer_on_training(tr_flat)
        y_t = torch.as_tensor(std.transform(tr_flat), device=dev, dtype=torch.float64)
        ym = y_t.mean(dim=0)
        yc = y_t - ym
        proj = eigvecs.T @ (xc.T @ yc) if mode == "primal" else eigvecs.T @ yc
        scale_t = torch.as_tensor(std.scale_, device=dev, dtype=torch.float64)
        mean_t = torch.as_tensor(std.mean_, device=dev, dtype=torch.float64)
        te_t = torch.as_tensor(te_flat, device=dev, dtype=torch.float64)

        for alpha in ALPHA_GRID:
            inv = PrecomputedRidge._inv_reg_torch(eigvals, alpha)
            pred = (z_eval @ (proj * inv[:, None]) + ym) * scale_t + mean_t
            r_torch = _torch_mean_window_pearson_r(pred, te_t, tr_win.shape[1], tr_win.shape[2])
            r_ref = _sklearn_eeg_score(train_x, test_x, tr_avg, te_avg, window_mask, alpha)
            assert abs(r_torch - r_ref) <= 1e-5
