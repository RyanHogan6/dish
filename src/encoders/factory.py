from __future__ import annotations

from typing import Any

from src.encoders.base import ImageEncoder
from src.encoders.clip_enc import ClipVisionEncoder
from src.encoders.dinov2 import DinoV2Encoder
from src.encoders.dinov3 import DinoV3Encoder
from src.encoders.pixels import PixelEncoder
from src.encoders.resnet50 import ResNet50Encoder
from src.encoders.sd_vae import SdVaeEncoder


def build_encoder(config: dict[str, Any]) -> ImageEncoder:
    name = str(config["encoder"]["name"]).lower()
    if name == "dinov2":
        return DinoV2Encoder(config)
    if name == "dinov3":
        return DinoV3Encoder(config)
    if name == "pixels":
        return PixelEncoder(config)
    if name == "clip":
        return ClipVisionEncoder(config)
    if name == "resnet50":
        return ResNet50Encoder(config)
    if name == "sd_vae":
        return SdVaeEncoder(config)
    raise ValueError(f"Unknown encoder {name}")
