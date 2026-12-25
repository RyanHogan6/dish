"""Shuffled-pairing baseline for Experiment 0."""

from __future__ import annotations

import numpy as np

from src.readout import shuffle_pairing


def shuffled_training_targets(train_y: np.ndarray, seed: int) -> np.ndarray:
    return shuffle_pairing(train_y, seed)
