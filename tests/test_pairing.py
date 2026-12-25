"""Image order and EEG order must match."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data.pairing import pair_images_with_eeg
from src.data.splits import assert_held_out_by_concept
from src.data.things_eeg2 import load_metadata, load_things_eeg2


CONFIG = load_config(ROOT / "configs" / "milestone1.yaml")
RAW = resolve_path(CONFIG, "raw_dir")
EXTRACTED = resolve_path(CONFIG, "extracted_dir")
DATA_READY = (
    (RAW / "image_metadata.npy").exists()
    and (EXTRACTED / "training_images").is_dir()
    and (EXTRACTED / "test_images").is_dir()
    and (EXTRACTED / "sub-01" / "preprocessed_eeg_training.npy").exists()
)


def test_metadata_training_order_is_concept_then_filename():
    metadata_path = RAW / "image_metadata.npy"
    if not metadata_path.exists():
        pytest.skip("metadata not downloaded")
    metadata = load_metadata(metadata_path)
    concepts = metadata["train_img_concepts"]
    files = metadata["train_img_files"]
    assert concepts[0] == "00001_aardvark"
    assert files[0] == "aardvark_01b.jpg"
    assert concepts[1] == "00001_aardvark"
    assert files[1] == "aardvark_02s.jpg"
    assert concepts[10] == "00002_abacus"
    paired = list(zip(concepts, files, strict=True))
    assert paired == sorted(paired, key=lambda item: (item[0], item[1]))


@pytest.mark.skipif(not DATA_READY, reason="THINGS-EEG2 extract not ready")
def test_image_and_eeg_order_match():
    dataset = load_things_eeg2(CONFIG)
    paired = pair_images_with_eeg(dataset)
    assert len(paired.train.images) == paired.train.eeg.data.shape[0]
    assert len(paired.test.images) == paired.test.eeg.data.shape[0]
    assert paired.train.images[0].filename == "aardvark_01b.jpg"
    assert paired.train.images[0].concept == "00001_aardvark"
    assert paired.train.images[10].concept == "00002_abacus"
    assert paired.test.images[0].filename == "aircraft_carrier_06s.jpg"
    for index, record in enumerate(paired.train.images):
        assert record.index == index
        assert record.path.name == dataset.metadata["train_img_files"][index]
        assert record.concept == dataset.metadata["train_img_concepts"][index]
    for index, record in enumerate(paired.test.images):
        assert record.index == index
        assert record.path.name == dataset.metadata["test_img_files"][index]
        assert record.concept == dataset.metadata["test_img_concepts"][index]
    # EEG arrays are stored in the same condition order as the image lists.
    assert paired.train.eeg.data.shape[0] == len(dataset.metadata["train_img_files"])
    assert paired.test.eeg.data.shape[0] == len(dataset.metadata["test_img_files"])
    assert paired.train.eeg.data.shape[2] == CONFIG["dataset"]["n_channels"]
    assert_held_out_by_concept(paired.train.images, paired.test.images)


@pytest.mark.skipif(not DATA_READY, reason="THINGS-EEG2 extract not ready")
def test_time_axis_comes_from_the_file():
    dataset = load_things_eeg2(CONFIG)
    times = dataset.train_eeg.times_s
    assert times.shape == (CONFIG["dataset"]["n_timepoints"],)
    assert times[0] < 0
    assert times[-1] > 0
    # File stores seconds; values around stimulus onset stay well below 10.
    assert np.max(np.abs(times)) < CONFIG["eeg"]["time_unit_seconds_if_max_abs_below"]
