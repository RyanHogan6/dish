#!/usr/bin/env python3
"""Report whether a local Dish install can run the main experiments."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "data" / "weights" / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
DINOV3 = ROOT / "third_party" / "dinov3"
RAW = ROOT / "data" / "raw"
EXTRACTED = ROOT / "data" / "extracted"


def status(ok: bool) -> str:
    return "ok" if ok else "missing"


def main() -> int:
    checks = [
        ("Python packages", _imports_ok()),
        ("DINOv3 code", DINOV3.is_dir()),
        ("DINOv3 weights", WEIGHTS.is_file()),
        ("THINGS-EEG2 metadata", (RAW / "image_metadata.npy").is_file()),
        ("THINGS-EEG2 photos", (EXTRACTED / "training_images").is_dir()),
        (
            "THINGS-EEG2 EEG",
            (EXTRACTED / "sub-01" / "preprocessed_eeg_training.npy").is_file(),
        ),
        ("Whitepaper PDF", (ROOT / "paper" / "dish-whitepaper.pdf").is_file()),
    ]
    print("Dish setup check")
    missing = 0
    for name, ok in checks:
        print(f"  {status(ok):7}  {name}")
        if not ok:
            missing += 1
    if missing:
        print(
            "\nThe unit tests can run without data or weights. "
            "Full experiments need the missing items above."
        )
        return 0
    print("\nReady for full experiments.")
    return 0


def _imports_ok() -> bool:
    try:
        import matplotlib  # noqa: F401
        import numpy  # noqa: F401
        import PIL  # noqa: F401
        import sklearn  # noqa: F401
        import torch  # noqa: F401
        import yaml  # noqa: F401
    except ImportError:
        return False
    return True


if __name__ == "__main__":
    sys.exit(main())
