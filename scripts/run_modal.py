#!/usr/bin/env python3
"""Local wrapper that uploads dish data and runs milestones on Modal A10."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _modal_bin() -> str:
    candidates = [
        ROOT / ".venv" / "bin" / "modal",
        ROOT / ".venv" / "Scripts" / "modal.exe",
        ROOT / ".venv" / "Scripts" / "modal",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    found = shutil.which("modal")
    if found:
        return found
    raise FileNotFoundError(
        "modal is not installed. Run: python3 -m pip install -r requirements.txt"
    )


def _ensure_auth() -> None:
    token_id = os.environ.get("MODAL_TOKEN_ID")
    token_secret = os.environ.get("MODAL_TOKEN_SECRET")
    modal_toml = Path.home() / ".modal.toml"
    if token_id and token_secret:
        return
    if modal_toml.exists():
        return
    raise RuntimeError(
        "Modal is not authenticated. Run `modal setup`, or export "
        "MODAL_TOKEN_ID and MODAL_TOKEN_SECRET. App id can be passed as "
        "--app-id or MODAL_APP_ID."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=[
            "upload",
            "download",
            "smoke",
            "milestone1",
            "milestone2",
            "milestone3",
            "spatiotemporal",
            "preservation",
            "preservation_teach",
            "noise_wiring",
            "noise_split",
            "input_fix",
            "teach_baselines",
            "distill",
            "distill_pilot",
            "distill_diagnose",
            "adapter_stage1",
            "adapter_stage1_repair",
            "noise_audit",
            "adapter_stage2",
            "adapter_stage3",
            "side_carry",
            "compress",
            "vae_baseline",
            "vae_repair_score",
            "dino_trim_control",
            "vae_trim_control",
            "round1_upload",
            "round1",
            "phase0_parity",
            "round2",
            "round3a",
            "round3a_2x2",
            "round3_memory",
            "video_benchmark",
            "davis_upload",
            "davis_features_upload",
            "davis_continuous",
            "all",
        ],
        help="upload data, pull results, or run a milestone on Modal A10",
    )
    parser.add_argument("--app-id", default=os.environ.get("MODAL_APP_ID", ""))
    parser.add_argument("--app-name", default=os.environ.get("MODAL_APP_NAME", ""))
    parser.add_argument(
        "--limit",
        type=int,
        default=64,
        help="Debug training-photo limit. Ignored with --full. Must be >= 64.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run the complete 16,540-photo training set on the A10.",
    )
    args = parser.parse_args()
    _ensure_auth()

    env = os.environ.copy()
    if args.app_id:
        env["MODAL_APP_ID"] = args.app_id
    if args.app_name:
        env["MODAL_APP_NAME"] = args.app_name
    if args.action in {"video_benchmark", "davis_continuous"}:
        try:
            sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT,
                text=True,
            ).strip()
        except Exception:
            sha = ""
        if sha:
            env["DISH_GIT_COMMIT"] = sha

    command = [
        _modal_bin(),
        "run",
        str(ROOT / "scripts" / "modal_app.py"),
        "--action",
        args.action,
        "--limit",
        str(args.limit),
    ]
    if args.action in {"round1", "phase0_parity", "round2", "round3a", "round3a_2x2", "round3_memory", "video_benchmark", "davis_continuous"}:
        command.insert(2, "--detach")
    if args.full:
        command.append("--full")
    print(" ".join(command))
    subprocess.run(command, check=True, cwd=ROOT, env=env)


if __name__ == "__main__":
    main()
