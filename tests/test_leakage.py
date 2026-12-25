"""Scalers, PCA, and ridge must be fit on training data only."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.readout import fit_ridge
from src.stimulus import fit_image_transform
from src.targets import fit_standardizer_on_training
from src.data.splits import held_out_concepts_from_training
from src.data.things_eeg2 import ImageRecord


CONFIG = load_config(ROOT / "configs" / "milestone1.yaml")


def _toy_records() -> list[ImageRecord]:
    records = []
    index = 0
    for concept_i in range(6):
        concept = f"{concept_i:05d}_concept"
        for _ in range(3):
            records.append(
                ImageRecord(
                    image_id=f"train-{index:05d}",
                    concept=concept,
                    category=concept,
                    filename=f"{index}.jpg",
                    path=Path(f"{index}.jpg"),
                    split="train",
                    index=index,
                )
            )
            index += 1
    return records


def test_concept_split_keeps_all_images_of_a_concept_together():
    records = _toy_records()
    held = {"00001_concept", "00004_concept"}
    train_idx, held_idx = held_out_concepts_from_training(records, held)
    train_concepts = {records[i].concept for i in train_idx}
    held_concepts = {records[i].concept for i in held_idx}
    assert train_concepts.isdisjoint(held_concepts)
    assert held_concepts == held
    assert len(held_idx) == 6


def test_image_pca_and_scaler_fit_on_training_only():
    rng = np.random.default_rng(CONFIG["seed"])
    train = rng.normal(size=(40, 12))
    held = rng.normal(loc=8.0, size=(10, 12))
    transform = fit_image_transform(
        train,
        pca_dim=4,
        scale_min=CONFIG["image_features"]["scale_min"],
        scale_max=CONFIG["image_features"]["scale_max"],
        seed=CONFIG["seed"],
    )
    assert transform.fit_split_ == "train"
    assert transform.n_samples_fit_ == train.shape[0]
    assert transform.pca.n_samples_ == train.shape[0]
    assert transform.scaler.n_samples_fit_ == train.shape[0]
    assert transform.scaler.fit_split_ == "train"

    leaked = PCA(n_components=4, random_state=CONFIG["seed"]).fit(
        np.vstack([train, held])
    )
    assert not np.allclose(transform.pca.components_, leaked.components_)

    train_reduced = transform.pca.transform(train)
    np.testing.assert_allclose(transform.scaler.min_, train_reduced.min(axis=0))
    np.testing.assert_allclose(transform.scaler.max_, train_reduced.max(axis=0))
    held_scaled = transform.transform(held)
    # Held-out values may fall outside 0-1 before clipping; the scaler itself
    # must still be the training min/max, not a min/max that includes held-out.
    leaked_min = np.vstack([train_reduced, transform.pca.transform(held)]).min(axis=0)
    assert not np.allclose(transform.scaler.min_, leaked_min)


def test_eeg_standardizer_uses_training_statistics_only():
    rng = np.random.default_rng(CONFIG["seed"])
    train = rng.normal(loc=0.0, scale=1.0, size=(30, 8))
    held = rng.normal(loc=5.0, scale=3.0, size=(7, 8))
    scaler = fit_standardizer_on_training(train)
    assert scaler.fit_split_ == "train"
    assert scaler.n_samples_fit_ == train.shape[0]
    np.testing.assert_allclose(scaler.mean_, train.mean(axis=0))
    leaked_mean = np.vstack([train, held]).mean(axis=0)
    assert not np.allclose(scaler.mean_, leaked_mean)
    transformed_train = scaler.transform(train)
    np.testing.assert_allclose(transformed_train.mean(axis=0), 0.0, atol=1e-7)


def test_ridge_is_fit_on_training_only():
    rng = np.random.default_rng(CONFIG["seed"])
    train_x = rng.normal(size=(50, 6))
    train_y = train_x @ rng.normal(size=(6, 3)) + 0.01 * rng.normal(size=(50, 3))
    held_x = rng.normal(size=(12, 6))
    held_y = rng.normal(size=(12, 3))
    fitted = fit_ridge(train_x, train_y, CONFIG)
    assert fitted.fit_split_ == "train"
    assert fitted.n_samples_fit_ == train_x.shape[0]
    leaked = fit_ridge(
        np.vstack([train_x, held_x]),
        np.vstack([train_y, held_y]),
        CONFIG,
    )
    assert not np.allclose(fitted.model.coef_, leaked.model.coef_)
    pred = fitted.predict(held_x)
    assert pred.shape == held_y.shape
