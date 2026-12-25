#!/usr/bin/env python3
"""Download approved THINGS-EEG2 files and extract them. Keep data out of git."""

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
        raise RuntimeError(
            f"{dest.name} size {actual} != expected {expected_bytes}"
        )
    partial.replace(dest)
    print(f"saved {dest.name} ({actual} bytes)")


def extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    marker = dest_dir / f".extracted-{zip_path.stem}"
    if marker.exists():
        print(f"already extracted {zip_path.name}")
        return
    print(f"extracting {zip_path.name}")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(dest_dir)
    marker.write_text(zip_path.name + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "milestone1.yaml"),
    )
    args = parser.parse_args()
    config = load_config(args.config)
    raw = resolve_path(config, "raw_dir")
    extracted = resolve_path(config, "extracted_dir")
    raw.mkdir(parents=True, exist_ok=True)

    total = 0
    for item in config["download"]["files"]:
        dest = raw / item["name"]
        download_file(item["url"], dest, int(item["bytes"]))
        total += file_size(dest)
        print(f"  sha256 {dest.name} {sha256(dest)}")

    expected_total = int(config["download"]["expected_total_bytes"])
    if total != expected_total:
        raise RuntimeError(f"Download total {total} != {expected_total}")
    print(f"download total {total} bytes")

    extract_zip(raw / "training_images.zip", extracted)
    extract_zip(raw / "test_images.zip", extracted)
    extract_zip(raw / config["dataset"]["eeg_zip_filename"], extracted)

    # Some archives unpack with a nested folder. Normalize expected names.
    _ensure_dir(extracted, config["dataset"]["training_images_dirname"])
    _ensure_dir(extracted, config["dataset"]["test_images_dirname"])
    _ensure_eeg_dir(extracted, config["dataset"]["subject"], config["dataset"])
    print("extract complete")


def _ensure_dir(extracted: Path, dirname: str) -> None:
    target = extracted / dirname
    if target.is_dir():
        return
    matches = list(extracted.rglob(dirname))
    dirs = [p for p in matches if p.is_dir()]
    if len(dirs) == 1:
        dirs[0].rename(target)
        return
    raise FileNotFoundError(f"Could not find extracted directory {dirname}")


def _ensure_eeg_dir(extracted: Path, subject: str, ds: dict) -> None:
    target = extracted / subject
    train_name = ds["eeg_train_filename"]
    test_name = ds["eeg_test_filename"]
    if (target / train_name).exists() and (target / test_name).exists():
        return
    found_train = list(extracted.rglob(train_name))
    found_test = list(extracted.rglob(test_name))
    if len(found_train) == 1 and len(found_test) == 1:
        target.mkdir(parents=True, exist_ok=True)
        found_train[0].replace(target / train_name)
        found_test[0].replace(target / test_name)
        return
    raise FileNotFoundError("Could not find 17-channel preprocessed EEG files")


if __name__ == "__main__":
    main()
