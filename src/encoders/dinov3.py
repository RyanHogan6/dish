"""DINOv3 ViT-S encoder. Loads a local checkpoint. Never hard-codes a token."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.encoders.base import ImageEncoder
from src.encoders.dinov2 import resolve_device


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def find_checkpoint(config: dict[str, Any]) -> Path:
    enc = config["encoder"]
    candidates: list[Path] = []
    configured = enc.get("checkpoint_path")
    if configured:
        candidates.append(Path(str(configured)).expanduser())
    env_key = enc.get("checkpoint_env_var")
    if env_key and os.environ.get(str(env_key)):
        candidates.append(Path(os.environ[str(env_key)]).expanduser())
    filename = str(enc.get("checkpoint_filename", ""))
    search_dirs = [
        Path(config["_root"]) / "data" / "weights",
        Path(config["_root"]) / "data",
        Path.home() / "Downloads",
        Path("/agent/dish/data/weights"),
    ]
    if filename:
        for folder in search_dirs:
            candidates.append(folder / filename)
    for path in candidates:
        if path.is_file():
            return path.resolve()
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "DINOv3 checkpoint not found. Place "
        f"{filename or 'the .pth file'} under data/weights or set "
        f"encoder.checkpoint_path. Searched: {searched}"
    )


class DinoV3Encoder(ImageEncoder):
    def __init__(self, config: dict[str, Any], *, model: Any | None = None) -> None:
        import torch
        from torchvision import transforms

        enc = config["encoder"]
        self.name = "dinov3"
        self.model_id = str(enc["model_id"])
        self.feature_dim = int(enc["feature_dim"])
        self.batch_size = int(enc["batch_size"])
        self.image_size = int(enc["image_size"])
        self.device = resolve_device(str(enc["device"]))

        if model is None:
            self.checkpoint_path = find_checkpoint(config)
            repo = Path(str(enc["repo_dir"]))
            if not repo.is_absolute():
                repo = Path(config["_root"]) / repo
            if not repo.is_dir():
                raise FileNotFoundError(f"DINOv3 code repo not found at {repo}")
            sys.path.insert(0, str(repo))

            model = torch.hub.load(
                str(repo),
                str(enc["hub_name"]),
                source="local",
                weights=str(self.checkpoint_path),
            )
        else:
            self.checkpoint_path = None

        self.model = model
        self.model.to(self.device)
        self.model.eval()
        self._torch = torch
        self._transform = transforms.Compose(
            [
                transforms.Resize(
                    self.image_size,
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def encode_paths(self, paths: list[Path]) -> np.ndarray:
        torch = self._torch
        features: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(paths), self.batch_size):
                batch_paths = paths[start : start + self.batch_size]
                tensors = []
                for path in batch_paths:
                    image = Image.open(path).convert("RGB")
                    tensors.append(self._transform(image))
                    image.close()
                batch = torch.stack(tensors, dim=0).to(self.device)
                out = self.model.forward_features(batch)
                cls = out["x_norm_clstoken"]
                features.append(cls.detach().cpu().numpy().astype(np.float32))
        stacked = np.concatenate(features, axis=0)
        if stacked.shape != (len(paths), self.feature_dim):
            raise ValueError(
                f"DINOv3 features shape {stacked.shape} != "
                f"({len(paths)}, {self.feature_dim})"
            )
        return stacked

    def encode_mid_patch_maps(
        self,
        paths: list[Path],
        layer_index: int,
        pool_rows: int,
        pool_cols: int,
    ) -> np.ndarray:
        """Return mid-layer spatial maps pooled onto a small spatial grid.

        Supports both ViT and ConvNeXt DINOv3 backbones by requesting
        ``reshape=True`` from ``get_intermediate_layers`` so every backbone
        returns ``(B, C, H, W)`` directly.

        Shape: (n_images, pool_rows, pool_cols, channels).
        """
        if not paths:
            raise ValueError("paths must be non-empty")
        torch = self._torch
        maps: list[np.ndarray] = []
        channels: int | None = None
        with torch.inference_mode():
            for start in range(0, len(paths), self.batch_size):
                batch_paths = paths[start : start + self.batch_size]
                tensors = []
                for path in batch_paths:
                    with Image.open(path) as image:
                        tensors.append(self._transform(image.convert("RGB")))
                batch = torch.stack(tensors, dim=0).to(self.device)
                layers = self.model.get_intermediate_layers(
                    batch,
                    n=[int(layer_index)],
                    reshape=True,
                    return_class_token=False,
                    norm=True,
                )
                grid = layers[0]
                if grid.ndim != 4:
                    raise ValueError(
                        f"Expected 4D spatial map (B, C, H, W) from "
                        f"get_intermediate_layers(reshape=True), got {tuple(grid.shape)}"
                    )
                if channels is None:
                    channels = int(grid.shape[1])
                elif int(grid.shape[1]) != channels:
                    raise ValueError(
                        f"Inconsistent channel count {int(grid.shape[1])} != {channels}"
                    )
                pooled = torch.nn.functional.adaptive_avg_pool2d(
                    grid, (int(pool_rows), int(pool_cols))
                )
                pooled = pooled.permute(0, 2, 3, 1).contiguous()
                maps.append(pooled.detach().cpu().numpy().astype(np.float32))
        stacked = np.concatenate(maps, axis=0)
        expected = (len(paths), int(pool_rows), int(pool_cols), int(channels))
        if stacked.shape != expected:
            raise ValueError(f"DINOv3 patch maps shape {stacked.shape} != {expected}")
        return stacked

    def encode_mid_patch_maps_from_images(
        self,
        images: list[Image.Image],
        layer_index: int,
        pool_rows: int,
        pool_cols: int,
    ) -> np.ndarray:
        """Encode in-memory PIL images to pooled mid-layer spatial patch maps.

        Shape: (n_images, pool_rows, pool_cols, channels).
        """
        if not images:
            raise ValueError("images must be non-empty")
        torch = self._torch
        maps: list[np.ndarray] = []
        channels: int | None = None
        with torch.inference_mode():
            for start in range(0, len(images), self.batch_size):
                batch_imgs = images[start : start + self.batch_size]
                tensors = [self._transform(img.convert("RGB")) for img in batch_imgs]
                batch = torch.stack(tensors, dim=0).to(self.device)
                layers = self.model.get_intermediate_layers(
                    batch,
                    n=[int(layer_index)],
                    reshape=True,
                    return_class_token=False,
                    norm=True,
                )
                grid = layers[0]
                if grid.ndim != 4:
                    raise ValueError(
                        f"Expected 4D spatial map (B, C, H, W) from "
                        f"get_intermediate_layers(reshape=True), got {tuple(grid.shape)}"
                    )
                if channels is None:
                    channels = int(grid.shape[1])
                elif int(grid.shape[1]) != channels:
                    raise ValueError(
                        f"Inconsistent channel count {int(grid.shape[1])} != {channels}"
                    )
                pooled = torch.nn.functional.adaptive_avg_pool2d(
                    grid, (int(pool_rows), int(pool_cols))
                )
                pooled = pooled.permute(0, 2, 3, 1).contiguous()
                maps.append(pooled.detach().cpu().numpy().astype(np.float32))
        stacked = np.concatenate(maps, axis=0)
        expected = (len(images), int(pool_rows), int(pool_cols), int(channels))
        if stacked.shape != expected:
            raise ValueError(f"DINOv3 patch maps shape {stacked.shape} != {expected}")
        return stacked
