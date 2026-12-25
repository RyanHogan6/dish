"""DINOv2 encoder. Uses the class token. Never hard-codes a Hugging Face token."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.encoders.base import ImageEncoder


def resolve_device(requested: str) -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def optional_hub_token(config: dict[str, Any]) -> str | None:
    for key in config["encoder"]["token_env_vars"]:
        value = os.environ.get(key)
        if value:
            return value
    return None


class DinoV2Encoder(ImageEncoder):
    def __init__(self, config: dict[str, Any]) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModel

        enc = config["encoder"]
        self.name = "dinov2"
        self.model_id = str(enc["model_id"])
        self.feature_dim = int(enc["feature_dim"])
        self.batch_size = int(enc["batch_size"])
        self.image_size = int(enc["image_size"])
        self.device = resolve_device(str(enc["device"]))
        token = optional_hub_token(config)
        processor_kwargs = {}
        model_kwargs = {}
        if token:
            processor_kwargs["token"] = token
            model_kwargs["token"] = token
        self.processor = AutoImageProcessor.from_pretrained(
            self.model_id, **processor_kwargs
        )
        self.model = AutoModel.from_pretrained(self.model_id, **model_kwargs)
        self.model.to(self.device)
        self.model.eval()
        self._torch = torch

    def encode_paths(self, paths: list[Path]) -> np.ndarray:
        torch = self._torch
        features: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(paths), self.batch_size):
                batch_paths = paths[start : start + self.batch_size]
                images = [Image.open(path).convert("RGB") for path in batch_paths]
                inputs = self.processor(images=images, return_tensors="pt")
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                outputs = self.model(**inputs)
                cls = outputs.last_hidden_state[:, 0, :]
                features.append(cls.detach().cpu().numpy().astype(np.float32))
                for image in images:
                    image.close()
        stacked = np.concatenate(features, axis=0)
        if stacked.shape != (len(paths), self.feature_dim):
            raise ValueError(
                f"DINOv2 features shape {stacked.shape} != "
                f"({len(paths)}, {self.feature_dim})"
            )
        return stacked
