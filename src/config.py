"""Load a YAML config and resolve paths relative to the project root."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config at {config_path} must be a mapping")
    root = Path(config["paths"]["project_root"])
    if not root.is_absolute():
        root = (config_path.parent.parent / root).resolve()
    config["_config_path"] = str(config_path)
    config["_root"] = str(root)
    return config


def resolve_path(config: dict[str, Any], key: str) -> Path:
    root = Path(config["_root"])
    value = Path(config["paths"][key])
    if value.is_absolute():
        return value
    return (root / value).resolve()
