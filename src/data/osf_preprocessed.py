"""Discover THINGS-EEG2 preprocessed EEG files by name on OSF component anp5v."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from typing import Any


OSF_COMPONENT = "anp5v"
OSF_LIST_URL = "https://api.osf.io/v2/nodes/anp5v/files/osfstorage/"
SUBJECT_ZIP = re.compile(r"^sub-(\d{2})\.zip$")


def _get_json(url: str) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(url) as handle:
            return json.load(handle)
    except Exception:
        payload = subprocess.check_output(["curl", "-fsSL", url], text=True)
        return json.loads(payload)


def list_component_files(list_url: str = OSF_LIST_URL) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    url: str | None = list_url
    while url:
        payload = _get_json(url)
        for item in payload.get("data", []):
            attrs = item.get("attributes") or {}
            files.append(
                {
                    "name": str(attrs.get("name", "")),
                    "size": int(attrs.get("size") or 0),
                    "osf_id": str(item.get("id", "")),
                    "download_url": str((item.get("links") or {}).get("download") or ""),
                }
            )
        url = (payload.get("links") or {}).get("next")
    return files


def discover_subject_archives(
    expected_subjects: list[str],
    list_url: str = OSF_LIST_URL,
) -> dict[str, dict[str, Any]]:
    files = list_component_files(list_url)
    found: dict[str, dict[str, Any]] = {}
    for item in files:
        match = SUBJECT_ZIP.match(item["name"])
        if not match:
            continue
        subject = f"sub-{match.group(1)}"
        if subject in found:
            raise RuntimeError(f"Duplicate OSF archive for {subject}: {item['name']}")
        if not item["download_url"]:
            raise RuntimeError(f"OSF listing for {item['name']} has no download URL")
        found[subject] = item
    missing = [subject for subject in expected_subjects if subject not in found]
    if missing:
        names = ", ".join(sorted(item["name"] for item in files))
        raise FileNotFoundError(
            "OSF component anp5v is missing subject archives named "
            + ", ".join(missing)
            + f". Files seen: {names}"
        )
    return {subject: found[subject] for subject in expected_subjects}


def download_discovered_file(item: dict[str, Any], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = int(item["size"])
    if dest.exists() and dest.stat().st_size == expected:
        print(f"already present {dest.name} ({expected} bytes)", flush=True)
        return
    partial = dest.with_suffix(dest.suffix + ".partial")
    print(
        f"downloading {item['name']} id={item['osf_id']} size={expected} "
        f"from discovered URL",
        flush=True,
    )
    try:
        urllib.request.urlretrieve(item["download_url"], partial)
    except Exception:
        subprocess.check_call(["curl", "-fL", item["download_url"], "-o", str(partial)])
    actual = partial.stat().st_size
    if actual != expected:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"{item['name']} size {actual} != discovered size {expected}")
    partial.replace(dest)


def extract_subject_zip(zip_path: Path, extracted_dir: Path, subject: str) -> Path:
    target = extracted_dir / subject
    train = target / "preprocessed_eeg_training.npy"
    test = target / "preprocessed_eeg_test.npy"
    if train.is_file() and test.is_file():
        print(f"already extracted {subject}", flush=True)
        return target
    scratch = extracted_dir / f".extract-{subject}"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(scratch)
    found_train = list(scratch.rglob("preprocessed_eeg_training.npy"))
    found_test = list(scratch.rglob("preprocessed_eeg_test.npy"))
    if len(found_train) != 1 or len(found_test) != 1:
        raise FileNotFoundError(f"{zip_path.name} did not contain the two EEG arrays")
    target.mkdir(parents=True, exist_ok=True)
    found_train[0].replace(train)
    found_test[0].replace(test)
    shutil.rmtree(scratch)
    return target
