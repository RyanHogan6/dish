"""Load DAVIS 2017 sequences from the desktop data folder.

This loader never downloads. Frames and masks stay on disk and out of git.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

VOID_LABEL = 255
DIRECTIONS = ("left", "right", "up", "down")
QUADRANTS = ("nw", "ne", "sw", "se")


@dataclass(frozen=True)
class DavisSequence:
    name: str
    split: str
    frame_paths: tuple[Path, ...]
    mask_paths: tuple[Path, ...]


def davis_root(config: dict[str, Any]) -> Path:
    root = Path(config["_root"])
    configured = Path(config["paths"].get("davis_dir", "data/davis"))
    base = configured if configured.is_absolute() else (root / configured)
    candidates = [base / "DAVIS", base]
    for candidate in candidates:
        if (candidate / "JPEGImages").is_dir() and (candidate / "Annotations").is_dir():
            return candidate
    raise FileNotFoundError(
        f"DAVIS 2017 was not found under {base}. "
        "On the desktop, run: python scripts/download_davis.py"
    )


def _split_names(root: Path, split: str, year: str) -> list[str]:
    path = root / "ImageSets" / year / f"{split}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing DAVIS split file: {path}")
    names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not names:
        raise ValueError(f"DAVIS split {split} is empty")
    return names


def load_split(config: dict[str, Any], split: str) -> list[DavisSequence]:
    root = davis_root(config)
    year = str(config["dataset"].get("year", "2017"))
    resolution = str(config["dataset"].get("resolution", "480p"))
    sequences: list[DavisSequence] = []
    for name in _split_names(root, split, year):
        frame_dir = root / "JPEGImages" / resolution / name
        mask_dir = root / "Annotations" / resolution / name
        frames = tuple(sorted(frame_dir.glob("*.jpg")))
        masks = tuple(sorted(mask_dir.glob("*.png")))
        if not frames or not masks:
            raise FileNotFoundError(f"DAVIS sequence {name} is missing frames or masks")
        if len(frames) != len(masks):
            raise ValueError(f"DAVIS sequence {name} frame/mask count mismatch")
        sequences.append(
            DavisSequence(name=name, split=split, frame_paths=frames, mask_paths=masks)
        )
    return sequences


def sample_frame_indices(n_frames: int, n_stream: int) -> np.ndarray:
    if n_frames < 2:
        raise ValueError("A DAVIS clip needs at least 2 frames")
    if n_stream < 2:
        raise ValueError("n_stream_frames must be >= 2")
    count = min(int(n_stream), int(n_frames))
    return np.linspace(0, n_frames - 1, count).round().astype(np.int64)


def _mask_array(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image)


def primary_object_id(mask: np.ndarray) -> int | None:
    labels, counts = np.unique(mask, return_counts=True)
    best_id = None
    best_count = 0
    for label, count in zip(labels.tolist(), counts.tolist()):
        if int(label) in {0, VOID_LABEL}:
            continue
        if int(count) > best_count:
            best_id = int(label)
            best_count = int(count)
    return best_id


def object_centroid(mask: np.ndarray, object_id: int) -> tuple[float, float] | None:
    ys, xs = np.nonzero(mask == int(object_id))
    if xs.size == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def direction_label(start: tuple[float, float], end: tuple[float, float]) -> int:
    dx = float(end[0] - start[0])
    dy = float(end[1] - start[1])
    if abs(dx) >= abs(dy):
        return 1 if dx >= 0 else 0
    return 3 if dy >= 0 else 2


def quadrant_label(point: tuple[float, float], width: int, height: int) -> int:
    east = point[0] >= (width / 2.0)
    south = point[1] >= (height / 2.0)
    if not south and not east:
        return 0
    if not south and east:
        return 1
    if south and not east:
        return 2
    return 3


def sequence_labels(sequence: DavisSequence, frame_indices: np.ndarray) -> dict[str, int] | None:
    first_mask = _mask_array(sequence.mask_paths[int(frame_indices[0])])
    last_mask = _mask_array(sequence.mask_paths[int(frame_indices[-1])])
    object_id = primary_object_id(first_mask)
    if object_id is None:
        return None
    start = object_centroid(first_mask, object_id)
    end = object_centroid(last_mask, object_id)
    if start is None or end is None:
        return None
    height, width = last_mask.shape[:2]
    return {
        "direction": direction_label(start, end),
        "quadrant": quadrant_label(end, width, height),
        "object_id": int(object_id),
    }
