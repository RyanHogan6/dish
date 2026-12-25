from __future__ import annotations

from typing import Any

from src.encoders.base import ImageEncoder
from src.encoders.dinov2 import DinoV2Encoder
from src.encoders.dinov3 import DinoV3Encoder
from src.encoders.pixels import PixelEncoder


def build_encoder(config: dict[str, Any]) -> ImageEncoder:
    name = str(config["encoder"]["name"]).lower()
    if name == "dinov2":
        return DinoV2Encoder(config)
    if name == "dinov3":
        return DinoV3Encoder(config)
    if name == "pixels":
        return PixelEncoder(config)
    raise ValueError(f"Unknown encoder {name}")
