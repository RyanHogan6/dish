"""Stable Diffusion VAE encoder-only (stabilityai/sd-vae-ft-mse). Never hard-codes a token."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.encoders.base import ImageEncoder
from src.encoders.dinov2 import resolve_device


DEFAULT_MODEL_ID = "stabilityai/sd-vae-ft-mse"
DEFAULT_TOKEN_ENV_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def _optional_hub_token(config: dict[str, Any]) -> str | None:
    env_vars = config.get("encoder", {}).get("token_env_vars", DEFAULT_TOKEN_ENV_VARS)
    for key in env_vars:
        value = os.environ.get(str(key))
        if value:
            return value
    return None


class SdVaeEncoder(ImageEncoder):
    """Frozen Stable Diffusion AutoencoderKL encoder-only posterior mean mu.

    Pools the 4-channel latent mean map onto a small spatial grid (default 16x16 ->
    1024-d) so downstream PCA sweeps up to k=256+ retain spatial structure.
    """

    def __init__(
        self,
        config: dict[str, Any],
        *,
        model: Any | None = None,
    ) -> None:
        import torch
        from torchvision import transforms

        enc = config["encoder"]
        self.name = "sd_vae"
        self.model_id = str(enc.get("model_id", DEFAULT_MODEL_ID))
        self.batch_size = int(enc.get("batch_size", 32))
        self.image_size = int(enc.get("image_size", 256))
        self.latent_channels = int(enc.get("latent_channels", 4))
        self.pool_rows = int(enc.get("pool_rows", 16))
        self.pool_cols = int(enc.get("pool_cols", 16))
        self.feature_dim = int(
            enc.get("feature_dim", self.latent_channels * self.pool_rows * self.pool_cols)
        )
        self.device = resolve_device(str(enc.get("device", "auto")))
        self._torch = torch

        if model is None:
            from diffusers import AutoencoderKL

            token = _optional_hub_token(config)
            kwargs: dict[str, Any] = {}
            if token:
                kwargs["token"] = token
            model = AutoencoderKL.from_pretrained(self.model_id, **kwargs)
            # Drop decoder weights so only the ~34M encoder stays on device.
            if hasattr(model, "decoder"):
                model.decoder = None
            if hasattr(model, "post_quant_conv"):
                model.post_quant_conv = None

        self.model = model
        self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        self._transform = transforms.Compose(
            [
                transforms.Resize(
                    self.image_size,
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )

    def encode_paths(self, paths: list[Path]) -> np.ndarray:
        if not paths:
            raise ValueError("paths must be non-empty")
        torch = self._torch
        features: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(paths), self.batch_size):
                batch_paths = paths[start : start + self.batch_size]
                tensors = []
                for path in batch_paths:
                    with Image.open(path) as img:
                        tensors.append(self._transform(img.convert("RGB")))
                batch = torch.stack(tensors, dim=0).to(self.device)
                encoded = self.model.encode(batch)
                mu = encoded.latent_dist.mean
                pooled = torch.nn.functional.adaptive_avg_pool2d(
                    mu, (self.pool_rows, self.pool_cols)
                )
                flat = torch.flatten(pooled, 1)
                features.append(flat.detach().cpu().numpy().astype(np.float32))
        stacked = np.concatenate(features, axis=0)
        if stacked.shape != (len(paths), self.feature_dim):
            raise ValueError(
                f"SD-VAE features shape {stacked.shape} != "
                f"({len(paths)}, {self.feature_dim})"
            )
        return stacked
