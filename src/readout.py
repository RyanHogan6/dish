"""Ridge regression from 64 image numbers to EEG. Fit on training only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge


@dataclass
class FittedRidge:
    model: Ridge
    n_samples_fit_: int
    fit_split_: str

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        return self.model.predict(inputs)


def fit_ridge(
    train_x: np.ndarray,
    train_y: np.ndarray,
    config: dict[str, Any],
) -> FittedRidge:
    model = Ridge(
        alpha=float(config["ridge"]["alpha"]),
        fit_intercept=bool(config["ridge"]["fit_intercept"]),
        random_state=int(config["seed"]),
    )
    model.fit(train_x, train_y)
    return FittedRidge(
        model=model,
        n_samples_fit_=int(train_x.shape[0]),
        fit_split_="train",
    )


def shuffle_pairing(values: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    order = rng.permutation(values.shape[0])
    return values[order]
