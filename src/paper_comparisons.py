"""Score the dish against published THINGS-EEG2 and DAVIS numbers.

Looks only at local data. Does not download. PCA, scalers, and ridge
readouts fit on training photographs or DAVIS training sequences only.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from src.paper_metrics import (
    average_repeats,
    encoding_correlation_over_time,
    flatten_window,
    mean_j_and_f,
    nway_topk_accuracy,
    pairwise_decoding_accuracy,
    peak_score,
    pixcorr,
    score_at_time,
    select_train_features,
    ssim_batch,
    window_indices,
    zero_shot_identification,
)
from src.readout import fit_ridge


FORBIDDEN = ("mnist", "digits", "sklearn.datasets", "load_digits")


def guard_no_standins(config: dict[str, Any]) -> None:
    dataset_name = str(config["dataset"]["name"]).lower()
    for name in FORBIDDEN:
        if name in dataset_name:
            raise ValueError(f"Stand-in dataset is forbidden: {name}")
    if config["dataset"]["name"] != "things-eeg2":
        raise ValueError("THINGS-EEG2 comparisons must keep dataset name things-eeg2")
    paper = config["paper_comparisons"]
    if paper.get("download"):
        raise ValueError("paper_comparisons.download must stay false")
    if paper.get("launch_modal"):
        raise ValueError("paper_comparisons.launch_modal must stay false")


def local_data_status(config: dict[str, Any]) -> dict[str, Any]:
    root = Path(config["_root"])
    extracted = root / config["paths"]["extracted_dir"]
    raw = root / config["paths"]["raw_dir"]
    ds = config["dataset"]
    subject = ds["subject"]
    things = {
        "metadata": (raw / ds["metadata_filename"]).is_file(),
        "train_images": (extracted / ds["training_images_dirname"]).is_dir(),
        "test_images": (extracted / ds["test_images_dirname"]).is_dir(),
        "train_eeg": (extracted / subject / ds["eeg_train_filename"]).is_file(),
        "test_eeg": (extracted / subject / ds["eeg_test_filename"]).is_file(),
    }
    davis_root = root / config["paths"]["davis_dir"]
    image_set = config["paper_comparisons"]["davis_image_set"]
    davis = {
        "root": davis_root.is_dir(),
        "images": (davis_root / "JPEGImages" / image_set).is_dir(),
        "masks": (davis_root / "Annotations" / image_set).is_dir(),
        "split": (davis_root / "ImageSets" / "2017" / f"{config['paper_comparisons']['davis_split']}.txt").is_file()
        or (davis_root / "ImageSets" / "2017" / "train.txt").is_file(),
    }
    return {
        "things_eeg2": things,
        "things_eeg2_ready": all(things.values()),
        "davis": davis,
        "davis_ready": all(davis.values()),
        "download": False,
        "launch_modal": False,
    }


def fit_feature_to_eeg(
    train_x: np.ndarray,
    train_eeg: np.ndarray,
    config: dict[str, Any],
) -> Ridge:
    """Map train features to flattened train EEG. Fit on training only."""
    target = np.asarray(train_eeg, dtype=np.float64)
    if target.ndim == 3:
        target = target.reshape(target.shape[0], -1)
    model = fit_ridge(np.asarray(train_x, dtype=np.float64), target, config)
    if model.fit_split_ != "train":
        raise RuntimeError("EEG ridge was not fit on the training split")
    return model.model


def predict_eeg(model: Ridge, features: np.ndarray, n_channels: int, n_times: int) -> np.ndarray:
    flat = model.predict(np.asarray(features, dtype=np.float64))
    return flat.reshape(flat.shape[0], n_channels, n_times)


def score_gifford(
    train_x: np.ndarray,
    train_eeg: np.ndarray,
    test_x: np.ndarray,
    test_eeg: np.ndarray,
    times_s: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    train_avg = average_repeats(train_eeg) if train_eeg.ndim == 4 else np.asarray(train_eeg)
    test_avg = average_repeats(test_eeg) if test_eeg.ndim == 4 else np.asarray(test_eeg)
    n_channels = train_avg.shape[1]
    n_times = train_avg.shape[2]
    model = fit_feature_to_eeg(train_x, train_avg, config)
    train_pred = predict_eeg(model, train_x, n_channels, n_times)
    test_pred = predict_eeg(model, test_x, n_channels, n_times)
    times_ms = _times_to_ms(times_s, config)
    encoding = encoding_correlation_over_time(test_pred, test_avg)
    peak = peak_score(encoding, times_ms)
    window = window_indices(
        times_ms,
        float(config["eeg"]["window_start_ms"]),
        float(config["eeg"]["window_end_ms"]),
    )
    peak_ms = float(config["eeg"]["gifford_peak_ms"])
    peak_index = int(np.argmin(np.abs(times_ms - peak_ms)))
    train_window = flatten_window(train_avg, window)
    test_window_pred = flatten_window(test_pred, window)
    test_window_real = flatten_window(test_avg, window)
    max_pairs = int(config["paper_comparisons"].get("pairwise_max_pairs") or 0)
    pairwise_window = pairwise_decoding_accuracy(
        test_window_real,
        test_window_pred,
        max_pairs=max_pairs,
        seed=int(config["seed"]),
    )
    pairwise_peak = pairwise_decoding_accuracy(
        test_avg[:, :, peak_index],
        test_pred[:, :, peak_index],
        max_pairs=max_pairs,
        seed=int(config["seed"]),
    )
    n_features = int(config["paper_comparisons"]["gifford_feature_count"])
    train_flat_pred = train_pred.reshape(train_pred.shape[0], -1)
    train_flat_real = train_avg.reshape(train_avg.shape[0], -1)
    chosen = select_train_features(train_flat_pred, train_flat_real, n_features)
    identification = zero_shot_identification(
        test_avg.reshape(test_avg.shape[0], -1)[:, chosen],
        test_pred.reshape(test_pred.shape[0], -1)[:, chosen],
    )
    return {
        "encoding_peak_r": peak["peak_value"],
        "encoding_peak_time_ms": peak["peak_time_ms"],
        "encoding_r_at_110ms": score_at_time(encoding, times_ms, peak_ms),
        "encoding_window_mean_r": float(np.mean(encoding[window])),
        "pairwise_window_accuracy": pairwise_window,
        "pairwise_110ms_accuracy": pairwise_peak,
        "zero_shot_200way": identification,
        "n_test_images": int(test_avg.shape[0]),
        "fit_split": "train",
        "published": {
            "encoding_peak_r_alexnet": 0.67,
            "pairwise_peak_alexnet": 0.9031,
            "zero_shot_200way_alexnet": 0.7475,
            "chance_encoding": 0.0,
            "chance_pairwise": 0.5,
            "chance_zero_shot": 0.005,
        },
    }


def score_song(
    train_x: np.ndarray,
    train_gallery: np.ndarray,
    test_x: np.ndarray,
    test_gallery: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    """200-way retrieval. Ridge from dish/features to image gallery, fit on train."""
    model = fit_ridge(
        np.asarray(train_x, dtype=np.float64),
        np.asarray(train_gallery, dtype=np.float64),
        config,
    )
    predicted = model.predict(np.asarray(test_x, dtype=np.float64))
    ks = tuple(int(k) for k in config["paper_comparisons"]["song_top_k"])
    scores = nway_topk_accuracy(predicted, np.asarray(test_gallery, dtype=np.float64), ks)
    scores.update(
        {
            "n_way": int(test_gallery.shape[0]),
            "fit_split": model.fit_split_,
            "published": {
                "nice_top1": 0.138,
                "nice_top5": 0.395,
                "nice_ga_top1": 0.156,
                "nice_ga_top5": 0.428,
                "chance_top1": 0.005,
            },
        }
    )
    return scores


def fit_pixel_reconstructor(
    train_x: np.ndarray,
    train_images: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    pixels = np.asarray(train_images, dtype=np.float64)
    flat = pixels.reshape(pixels.shape[0], -1)
    n_components = min(
        int(config["paper_comparisons"]["reconstruction_pca_dim"]),
        flat.shape[0],
        flat.shape[1],
    )
    pca = PCA(n_components=n_components, random_state=int(config["seed"]))
    codes = pca.fit_transform(flat)
    ridge = Ridge(
        alpha=float(config["ridge"]["alpha"]),
        fit_intercept=bool(config["ridge"]["fit_intercept"]),
        random_state=int(config["seed"]),
    )
    ridge.fit(np.asarray(train_x, dtype=np.float64), codes)
    return {
        "pca": pca,
        "ridge": ridge,
        "image_shape": pixels.shape[1:],
        "fit_split": "train",
        "n_samples_fit": int(train_x.shape[0]),
    }


def reconstruct_images(bundle: dict[str, Any], features: np.ndarray) -> np.ndarray:
    codes = bundle["ridge"].predict(np.asarray(features, dtype=np.float64))
    flat = bundle["pca"].inverse_transform(codes)
    images = flat.reshape((flat.shape[0],) + tuple(bundle["image_shape"]))
    return np.clip(images, 0.0, 1.0)


def score_li(
    train_x: np.ndarray,
    train_images: np.ndarray,
    test_x: np.ndarray,
    test_images: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    bundle = fit_pixel_reconstructor(train_x, train_images, config)
    reconstructed = reconstruct_images(bundle, test_x)
    return {
        "pixcorr": pixcorr(reconstructed, test_images),
        "ssim": ssim_batch(reconstructed, test_images),
        "n_test_images": int(test_images.shape[0]),
        "fit_split": bundle["fit_split"],
        "generator": "train_only_pixel_pca_ridge",
        "published": {
            "subject8_pixcorr": 0.160,
            "subject8_ssim": 0.345,
        },
    }


def load_davis_split(davis_root: Path, split: str) -> list[str]:
    split_path = davis_root / "ImageSets" / "2017" / f"{split}.txt"
    if not split_path.is_file():
        raise FileNotFoundError(f"DAVIS split file missing: {split_path}")
    names = [
        line.strip()
        for line in split_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not names:
        raise ValueError(f"DAVIS split {split} is empty")
    return names


def load_davis_masks(
    davis_root: Path,
    sequence: str,
    image_set: str,
) -> list[np.ndarray]:
    folder = davis_root / "Annotations" / image_set / sequence
    if not folder.is_dir():
        raise FileNotFoundError(f"DAVIS masks missing: {folder}")
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".png")
    masks = []
    for path in paths:
        mask = np.array(Image.open(path))
        masks.append(mask > 0)
    if not masks:
        raise ValueError(f"No DAVIS masks in {folder}")
    return masks


def copy_first_mask_baseline(masks: list[np.ndarray]) -> list[np.ndarray]:
    first = np.asarray(masks[0]).astype(bool)
    return [first.copy() for _ in masks]


def score_davis_sequence(
    gt_masks: list[np.ndarray],
    pred_masks: list[np.ndarray],
) -> dict[str, float]:
    if not pred_masks:
        raise ValueError("No predicted masks")
    scored = [np.asarray(pred_masks[0]).astype(bool)]
    scored.extend(np.asarray(mask).astype(bool) for mask in pred_masks[1:])
    # Semi-supervised: the first frame is the given mask.
    scored[0] = np.asarray(gt_masks[0]).astype(bool)
    return mean_j_and_f(gt_masks, scored, skip_first=True)


def score_davis_copy_baseline(
    davis_root: Path,
    sequences: list[str],
    image_set: str,
) -> dict[str, Any]:
    rows = []
    for name in sequences:
        masks = load_davis_masks(davis_root, name, image_set)
        pred = copy_first_mask_baseline(masks)
        row = score_davis_sequence(masks, pred)
        row["sequence"] = name
        rows.append(row)
    return {
        "method": "copy_first_mask",
        "n_sequences": len(rows),
        "J": float(np.mean([row["J"] for row in rows])),
        "F": float(np.mean([row["F"] for row in rows])),
        "J_and_F": float(np.mean([row["J_and_F"] for row in rows])),
        "sequences": rows,
        "published": {
            "test_challenge_winner_j_and_f": 69.9,
            "osvos_j_and_f": 49.0,
        },
    }


def fit_mask_readout(
    train_x: np.ndarray,
    train_masks: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    masks = np.asarray(train_masks, dtype=np.float64)
    flat = masks.reshape(masks.shape[0], -1)
    ridge = Ridge(
        alpha=float(config["ridge"]["alpha"]),
        fit_intercept=bool(config["ridge"]["fit_intercept"]),
        random_state=int(config["seed"]),
    )
    ridge.fit(np.asarray(train_x, dtype=np.float64), flat)
    return {
        "ridge": ridge,
        "mask_shape": masks.shape[1:],
        "fit_split": "train",
    }


def predict_masks(bundle: dict[str, Any], features: np.ndarray) -> np.ndarray:
    flat = bundle["ridge"].predict(np.asarray(features, dtype=np.float64))
    masks = flat.reshape((flat.shape[0],) + tuple(bundle["mask_shape"]))
    return masks >= 0.5


def resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    image = Image.fromarray(np.asarray(mask).astype(np.uint8) * 255)
    resized = image.resize((size, size), resample=Image.NEAREST)
    return np.array(resized) > 127


def load_grayscale_images(paths: list[Path], size: int) -> np.ndarray:
    frames = []
    for path in paths:
        image = Image.open(path).convert("L").resize((size, size), resample=Image.BILINEAR)
        frames.append(np.asarray(image, dtype=np.float64) / 255.0)
    return np.stack(frames, axis=0)


def things_paths_ready(status: dict[str, Any]) -> bool:
    return bool(status["things_eeg2_ready"])


def davis_paths_ready(status: dict[str, Any]) -> bool:
    return bool(status["davis_ready"])


def _times_to_ms(times_s: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    times = np.asarray(times_s, dtype=np.float64)
    threshold = float(config["eeg"]["time_unit_seconds_if_max_abs_below"])
    if np.max(np.abs(times)) < threshold:
        return times * 1000.0
    return times


def identity_gallery(features: np.ndarray) -> np.ndarray:
    return np.asarray(features, dtype=np.float64)


def reconstruction_targets_from_records(records: list[Any], size: int) -> np.ndarray:
    return load_grayscale_images([Path(record.path) for record in records], size)


def maps_as_4d(maps: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    values = np.asarray(maps)
    rows = int(config["stimulus"]["pool_rows"])
    cols = int(config["stimulus"]["pool_cols"])
    dim = int(config["encoder"]["feature_dim"])
    if values.ndim == 4:
        return values
    if values.ndim == 3 and values.shape[1] == rows * cols:
        return values.reshape(values.shape[0], rows, cols, values.shape[2])
    if values.ndim == 2:
        return values.reshape(values.shape[0], rows, cols, dim)
    raise ValueError(f"Cannot reshape maps {values.shape} to a site grid")


def flatten_spikes(spikes: np.ndarray) -> np.ndarray:
    values = np.asarray(spikes, dtype=np.float64)
    return values.reshape(values.shape[0], -1)


def dish_config_for_condition(config: dict[str, Any], condition: str) -> dict[str, Any]:
    if condition not in {"connections_off", "scale_1.00"}:
        raise ValueError(f"Unknown dish condition {condition}")
    cfg = copy.deepcopy(config)
    cfg["dish"] = dict(config["dish"])
    if condition == "connections_off":
        cfg["dish"]["recurrent"] = False
        cfg["dish"]["recurrent_scale"] = 1.0
    else:
        cfg["dish"]["recurrent"] = True
        cfg["dish"]["recurrent_scale"] = 1.0
    return cfg


def simulate_condition_spikes(
    config: dict[str, Any],
    pulses: np.ndarray,
    condition: str,
) -> tuple[np.ndarray, float]:
    from src.round3a import simulate_dish_binned

    spikes, fire = simulate_dish_binned(
        dish_config_for_condition(config, condition),
        np.asarray(pulses, dtype=np.float32),
        list(config["stimulus"]["stim_pad_indices"]),
        record_mode=str(config["dish"].get("record_mode", "both")),
        device=str(config["encoder"].get("device", "auto")),
    )
    return flatten_spikes(spikes), float(fire)


def load_davis_frames(
    davis_root: Path,
    sequence: str,
    image_set: str,
) -> list[Path]:
    folder = davis_root / "JPEGImages" / image_set / sequence
    if not folder.is_dir():
        raise FileNotFoundError(f"DAVIS frames missing: {folder}")
    paths = sorted(
        p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not paths:
        raise ValueError(f"No DAVIS frames in {folder}")
    return paths


def upsample_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray(np.asarray(mask).astype(np.uint8) * 255)
    resized = image.resize((shape[1], shape[0]), resample=Image.NEAREST)
    return np.array(resized) > 127


def score_davis_readout_sequence(
    gt_masks: list[np.ndarray],
    pred_small: np.ndarray,
) -> dict[str, float]:
    pred_masks = [np.asarray(gt_masks[0]).astype(bool)]
    for index in range(1, len(gt_masks)):
        pred_masks.append(upsample_mask(pred_small[index], gt_masks[index].shape))
    return score_davis_sequence(gt_masks, pred_masks)


def mean_davis_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "J": float(np.mean([row["J"] for row in rows])),
        "F": float(np.mean([row["F"] for row in rows])),
        "J_and_F": float(np.mean([row["J_and_F"] for row in rows])),
        "n_sequences": len(rows),
    }
