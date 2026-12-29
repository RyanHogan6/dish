"""Pair each photo with the EEG recorded for that same photo."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.things_eeg2 import EEGSplit, ImageRecord, ThingsEEG2


@dataclass
class PairedSplit:
    images: list[ImageRecord]
    eeg: EEGSplit


@dataclass
class PairedDataset:
    train: PairedSplit
    test: PairedSplit


def pair_images_with_eeg(dataset: ThingsEEG2) -> PairedDataset:
    """Index i of the image list is the same condition as index i of the EEG."""
    if len(dataset.train_images) != dataset.train_eeg.data.shape[0]:
        raise ValueError("Training photos and EEG conditions are not aligned")
    if len(dataset.test_images) != dataset.test_eeg.data.shape[0]:
        raise ValueError("Test photos and EEG conditions are not aligned")
    for split_name, images in (
        ("train", dataset.train_images),
        ("test", dataset.test_images),
    ):
        for expected, record in enumerate(images):
            if record.index != expected:
                raise ValueError(
                    f"{split_name} image index {record.index} is out of order "
                    f"at position {expected}"
                )
    return PairedDataset(
        train=PairedSplit(images=dataset.train_images, eeg=dataset.train_eeg),
        test=PairedSplit(images=dataset.test_images, eeg=dataset.test_eeg),
    )


def averaged_eeg(eeg: EEGSplit) -> np.ndarray:
    """Average repeats: images x channels x time."""
    return np.mean(eeg.data, axis=1)
