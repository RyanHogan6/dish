"""Raw pixel encoder kept for later baselines. Not used in milestone 1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.encoders.base import ImageEncoder


class PixelEncoder(ImageEncoder):
    def __init__(self, config: dict[str, Any]) -> None:
        enc = config["encoder"]
        self.name = "pixels"
        self.model_id = "pixels"
        self.image_size = int(enc["image_size"])
        self.feature_dim = self.image_size * self.image_size * 3

    def encode_paths(self, paths: list[Path]) -> np.ndarray:
        rows = []
        for path in paths:
            image = Image.open(path).convert("RGB").resize(
                (self.image_size, self.image_size)
            )
            rows.append(np.asarray(image, dtype=np.float32).reshape(-1) / 255.0)
            image.close()
        return np.stack(rows, axis=0)
