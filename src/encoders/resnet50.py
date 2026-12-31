"""ResNet-50 ImageNet-1K V2 visual encoder (pooled layer4/avgpool features)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.encoders.base import ImageEncoder
from src.encoders.dinov2 import resolve_device


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_MODEL_ID = "torchvision/resnet50_imagenet1k_v2"


class ResNet50Encoder(ImageEncoder):
    """ImageNet-pretrained ResNet-50 (~25.6M params), 2048-d pooled layer4/avgpool."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        model: Any | None = None,
        transform: Any | None = None,
    ) -> None:
        import torch
        from torchvision import models, transforms

        enc = config["encoder"]
        self.name = "resnet50"
        self.model_id = str(enc.get("model_id", DEFAULT_MODEL_ID))
        self.feature_dim = int(enc.get("feature_dim", 2048))
        self.batch_size = int(enc.get("batch_size", 32))
        self.image_size = int(enc.get("image_size", 224))
        self.weights_name = str(enc.get("weights", "IMAGENET1K_V2"))
        self.device = resolve_device(str(enc.get("device", "auto")))
        self._torch = torch

        weights_enum = None
        if model is None:
            if self.weights_name.lower() in {"none", "null", ""}:
                weights_enum = None
            else:
                weights_enum = getattr(models.ResNet50_Weights, self.weights_name)
            model = models.resnet50(weights=weights_enum)
            model.fc = torch.nn.Identity()

        if transform is None:
            if weights_enum is not None:
                transform = weights_enum.transforms()
            else:
                resize_size = int(enc.get("resize_size", 232))
                transform = transforms.Compose(
                    [
                        transforms.Resize(
                            resize_size,
                            interpolation=transforms.InterpolationMode.BILINEAR,
                        ),
                        transforms.CenterCrop(self.image_size),
                        transforms.ToTensor(),
                        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                    ]
                )

        self.model = model
        self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self._transform = transform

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
                out = self.model(batch)
                if out.ndim > 2:
                    out = torch.flatten(out, 1)
                features.append(out.detach().cpu().numpy().astype(np.float32))
        stacked = np.concatenate(features, axis=0)
        if stacked.shape != (len(paths), self.feature_dim):
            raise ValueError(
                f"ResNet-50 features shape {stacked.shape} != "
                f"({len(paths)}, {self.feature_dim})"
            )
        return stacked
