#!/usr/bin/env python3
"""Download DAVIS 2017 train/val 480p for the continuous video experiment.

Desktop only. Do not run this in the cloud. Frames stay out of git.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path


def file_size(path: Path) -> int:
    return path.stat().st_size


def download_file(url: str, dest: Path, expected_bytes: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and file_size(dest) == expected_bytes:
        print(f"already present {dest.name} ({expected_bytes} bytes)")
        return
    partial = dest.with_suffix(dest.suffix + ".partial")
    print(f"downloading {dest.name} from {url}")
    urllib.request.urlretrieve(url, partial)
    actual = file_size(partial)
    if actual != expected_bytes:
        raise RuntimeError(f"{dest.name} size {actual} != expected {expected_bytes}")
    partial.replace(dest)
    print(f"saved {dest.name} ({actual} bytes)")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download DAVIS 2017 train/val 480p into the desktop data folder."
    )
    parser.add_argument("--config", default=str(ROOT / "configs" / "davis_continuous.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    if str(config["dataset"]["name"]) != "davis-2017":
        raise RuntimeError("download_davis.py only fetches DAVIS 2017")

    raw = resolve_path(config, "raw_dir") / "davis"
    dest_root = resolve_path(config, "davis_dir")
    raw.mkdir(parents=True, exist_ok=True)
    dest_root.mkdir(parents=True, exist_ok=True)

    zip_name = str(config["dataset"]["zip_name"])
    zip_path = raw / zip_name
    download_file(
        str(config["dataset"]["zip_url"]),
        zip_path,
        int(config["dataset"]["zip_bytes"]),
    )
    print(f"  sha256 {zip_path.name} {sha256(zip_path)}")

    marker = dest_root / ".extracted-davis-2017-trainval-480p"
    if marker.exists() and (dest_root / "DAVIS" / "JPEGImages").is_dir():
        print(f"already extracted under {dest_root}")
        return
    print(f"extracting {zip_path.name} to {dest_root}")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(dest_root)
    if not (dest_root / "DAVIS" / "JPEGImages").is_dir():
        raise FileNotFoundError(f"Expected {dest_root / 'DAVIS' / 'JPEGImages'} after extract")
    marker.write_text(zip_name + "\n", encoding="utf-8")
    print("extract complete")
    print("DAVIS 2017 is for the continuous video experiment only. EEG claims stay on THINGS-EEG2.")


if __name__ == "__main__":
    main()
