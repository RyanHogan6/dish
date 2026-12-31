"""CLIP ViT visual encoder (openai/clip-vit-base-patch32). Never hard-codes a token."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.encoders.base import ImageEncoder
from src.encoders.dinov2 import resolve_device


DEFAULT_MODEL_ID = "openai/clip-vit-base-patch32"
DEFAULT_TOKEN_ENV_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def _optional_hub_token(config: dict[str, Any]) -> str | None:
    env_vars = config.get("encoder", {}).get("token_env_vars", DEFAULT_TOKEN_ENV_VARS)
    for key in env_vars:
        value = os.environ.get(str(key))
        if value:
            return value
    return None


class ClipVisionEncoder(ImageEncoder):
    """Smallest standard CLIP ViT visual trunk (ViT-B/32, 768-d pooler or layer CLS)."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        model: Any | None = None,
        processor: Any | None = None,
    ) -> None:
        import torch

        enc = config["encoder"]
        self.name = "clip"
        self.model_id = str(enc.get("model_id", DEFAULT_MODEL_ID))
        self.feature_dim = int(enc.get("feature_dim", 768))
        self.batch_size = int(enc.get("batch_size", 32))
        self.image_size = int(enc.get("image_size", 224))
        self.feature = str(enc.get("feature", "pooler"))
        raw_layer = enc.get("layer_index")
        self.layer_index: int | None = None if raw_layer is None else int(raw_layer)
        self.device = resolve_device(str(enc.get("device", "auto")))
        self._torch = torch

        if model is None or processor is None:
            from transformers import CLIPImageProcessor, CLIPVisionModel

            token = _optional_hub_token(config)
            kwargs: dict[str, Any] = {}
            if token:
                kwargs["token"] = token
            if processor is None:
                processor = CLIPImageProcessor.from_pretrained(self.model_id, **kwargs)
            if model is None:
                model = CLIPVisionModel.from_pretrained(self.model_id, **kwargs)

        self.processor = processor
        self.model = model
        self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    def encode_paths(self, paths: list[Path]) -> np.ndarray:
        if not paths:
            raise ValueError("paths must be non-empty")
        torch = self._torch
        features: list[np.ndarray] = []
        need_hidden = self.layer_index is not None
        with torch.inference_mode():
            for start in range(0, len(paths), self.batch_size):
                batch_paths = paths[start : start + self.batch_size]
                images = []
                for path in batch_paths:
                    with Image.open(path) as img:
                        images.append(img.convert("RGB"))
                inputs = self.processor(images=images, return_tensors="pt")
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                outputs = self.model(
                    **inputs,
                    output_hidden_states=need_hidden,
                )
                if self.layer_index is not None:
                    hidden = outputs.hidden_states[self.layer_index]
                    if self.feature == "mean_patch":
                        vec = hidden[:, 1:, :].mean(dim=1)
                    else:
                        vec = hidden[:, 0, :]
                elif self.feature == "mean_patch":
                    vec = outputs.last_hidden_state[:, 1:, :].mean(dim=1)
                else:
                    vec = outputs.pooler_output
                features.append(vec.detach().cpu().numpy().astype(np.float32))
        stacked = np.concatenate(features, axis=0)
        if stacked.shape != (len(paths), self.feature_dim):
            raise ValueError(
                f"CLIP features shape {stacked.shape} != "
                f"({len(paths)}, {self.feature_dim})"
            )
        return stacked
