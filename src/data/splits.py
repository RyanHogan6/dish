"""Held-out photos are held out by concept, never by individual image."""

from __future__ import annotations

from src.data.things_eeg2 import ImageRecord, ThingsEEG2


def concept_set(images: list[ImageRecord]) -> set[str]:
    return {record.concept for record in images}


def official_split(dataset: ThingsEEG2) -> tuple[list[ImageRecord], list[ImageRecord]]:
    """THINGS-EEG2 test concepts are disjoint from training concepts."""
    assert_held_out_by_concept(dataset.train_images, dataset.test_images)
    return dataset.train_images, dataset.test_images


def assert_held_out_by_concept(
    train_images: list[ImageRecord],
    held_out_images: list[ImageRecord],
) -> None:
    train_concepts = concept_set(train_images)
    held_out_concepts = concept_set(held_out_images)
    overlap = train_concepts & held_out_concepts
    if overlap:
        sample = ", ".join(sorted(overlap)[:8])
        raise ValueError(
            "Held-out photos share concepts with training photos: " + sample
        )
    if not held_out_concepts:
        raise ValueError("Held-out split is empty")


def held_out_concepts_from_training(
    train_images: list[ImageRecord],
    held_out_concepts: set[str],
) -> tuple[list[int], list[int]]:
    """Split training indices so every image of a held-out concept stays out."""
    train_idx: list[int] = []
    held_idx: list[int] = []
    for record in train_images:
        if record.concept in held_out_concepts:
            held_idx.append(record.index)
        else:
            train_idx.append(record.index)
    if not train_idx or not held_idx:
        raise ValueError("Concept split produced an empty partition")
    train_concepts = {train_images[i].concept for i in train_idx}
    held_concepts = {train_images[i].concept for i in held_idx}
    if train_concepts & held_concepts:
        raise ValueError("Concept leaked across the training split")
    return train_idx, held_idx
