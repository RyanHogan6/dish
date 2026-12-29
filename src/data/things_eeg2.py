"""Load THINGS-EEG2 images metadata and person-level preprocessed EEG."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class ImageRecord:
    image_id: str
    concept: str
    category: str
    filename: str
    path: Path
    split: str
    index: int


@dataclass
class EEGSplit:
    data: np.ndarray  # images x repeats x channels x time
    ch_names: list[str]
    times_s: np.ndarray


@dataclass
class ThingsEEG2:
    train_images: list[ImageRecord]
    test_images: list[ImageRecord]
    train_eeg: EEGSplit
    test_eeg: EEGSplit
    metadata: dict[str, Any]


def _sorted_image_paths(images_root: Path) -> list[Path]:
    concept_dirs = sorted(p for p in images_root.iterdir() if p.is_dir())
    paths: list[Path] = []
    for concept_dir in concept_dirs:
        files = sorted(
            p
            for p in concept_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        paths.extend(files)
    return paths


def _records_from_metadata(
    split: str,
    concepts: list[str],
    filenames: list[str],
    images_root: Path,
) -> list[ImageRecord]:
    disk_paths = _sorted_image_paths(images_root)
    if len(disk_paths) != len(filenames):
        raise ValueError(
            f"{split} image count on disk ({len(disk_paths)}) "
            f"does not match metadata ({len(filenames)})"
        )
    records: list[ImageRecord] = []
    for index, (concept, filename, path) in enumerate(
        zip(concepts, filenames, disk_paths, strict=True)
    ):
        if path.name != filename:
            raise ValueError(
                f"{split} image order mismatch at {index}: "
                f"disk {path.name} vs metadata {filename}"
            )
        if path.parent.name != concept:
            raise ValueError(
                f"{split} concept folder mismatch at {index}: "
                f"disk {path.parent.name} vs metadata {concept}"
            )
        records.append(
            ImageRecord(
                image_id=f"{split}-{index:05d}",
                concept=concept,
                category=concept.split("_", 1)[-1],
                filename=filename,
                path=path,
                split=split,
                index=index,
            )
        )
    return records


def _load_eeg_dict(path: Path) -> EEGSplit:
    payload = np.load(path, allow_pickle=True)
    if isinstance(payload, np.ndarray) and payload.dtype == object and payload.shape == ():
        payload = payload.item()
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a dict in {path}, got {type(payload)}")
    data = np.asarray(payload["preprocessed_eeg_data"])
    ch_names = [str(name) for name in payload["ch_names"]]
    times_s = np.asarray(payload["times"], dtype=np.float64)
    return EEGSplit(data=data, ch_names=ch_names, times_s=times_s)


def load_metadata(metadata_path: Path) -> dict[str, Any]:
    metadata = np.load(metadata_path, allow_pickle=True).item()
    if not isinstance(metadata, dict):
        raise ValueError("image_metadata.npy must contain a dict")
    return metadata


def load_things_eeg2(config: dict[str, Any]) -> ThingsEEG2:
    extracted = Path(config["_root"]) / config["paths"]["extracted_dir"]
    raw = Path(config["_root"]) / config["paths"]["raw_dir"]
    ds = config["dataset"]

    metadata = load_metadata(raw / ds["metadata_filename"])
    train_root = extracted / ds["training_images_dirname"]
    test_root = extracted / ds["test_images_dirname"]
    eeg_dir = extracted / ds["subject"]

    train_images = _records_from_metadata(
        "train",
        list(metadata["train_img_concepts"]),
        list(metadata["train_img_files"]),
        train_root,
    )
    test_images = _records_from_metadata(
        "test",
        list(metadata["test_img_concepts"]),
        list(metadata["test_img_files"]),
        test_root,
    )
    train_eeg = _load_eeg_dict(eeg_dir / ds["eeg_train_filename"])
    test_eeg = _load_eeg_dict(eeg_dir / ds["eeg_test_filename"])

    _validate_shapes(config, train_images, test_images, train_eeg, test_eeg)
    return ThingsEEG2(
        train_images=train_images,
        test_images=test_images,
        train_eeg=train_eeg,
        test_eeg=test_eeg,
        metadata=metadata,
    )


def _validate_shapes(
    config: dict[str, Any],
    train_images: list[ImageRecord],
    test_images: list[ImageRecord],
    train_eeg: EEGSplit,
    test_eeg: EEGSplit,
) -> None:
    ds = config["dataset"]
    if len(train_images) != ds["n_train_images"]:
        raise ValueError("Unexpected number of training images")
    if len(test_images) != ds["n_test_images"]:
        raise ValueError("Unexpected number of test images")
    expected_train = (
        ds["n_train_images"],
        ds["train_repeats"],
        ds["n_channels"],
        ds["n_timepoints"],
    )
    expected_test = (
        ds["n_test_images"],
        ds["test_repeats"],
        ds["n_channels"],
        ds["n_timepoints"],
    )
    if tuple(train_eeg.data.shape) != expected_train:
        raise ValueError(
            f"Train EEG shape {train_eeg.data.shape} != {expected_train}. "
            "Use the 17-channel sub-01.zip, not the 63-channel archive."
        )
    if tuple(test_eeg.data.shape) != expected_test:
        raise ValueError(f"Test EEG shape {test_eeg.data.shape} != {expected_test}")
    if train_eeg.data.shape[0] != len(train_images):
        raise ValueError("Train EEG image axis does not match training images")
    if test_eeg.data.shape[0] != len(test_images):
        raise ValueError("Test EEG image axis does not match test images")
    if len(train_eeg.ch_names) != ds["n_channels"]:
        raise ValueError("Train EEG channel count is not 17")
    if len(test_eeg.ch_names) != ds["n_channels"]:
        raise ValueError("Test EEG channel count is not 17")
