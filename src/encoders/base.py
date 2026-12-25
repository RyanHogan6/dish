"""Shared encoder interface so DINOv2 can be swapped for DINOv3 later."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class ImageEncoder(ABC):
    name: str
    model_id: str
    feature_dim: int

    @abstractmethod
    def encode_paths(self, paths: list[Path]) -> np.ndarray:
        """Return an array of shape (n_images, feature_dim)."""
