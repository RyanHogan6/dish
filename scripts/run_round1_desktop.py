#!/usr/bin/env python3
"""Run Round 1 on a desktop: reproduce sub-01, then score the loaded subjects."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_round1_subjects.py"
CONFIG = ROOT / "configs" / "round1_subjects.yaml"


def _run(stage: str) -> None:
    command = [sys.executable, str(SCRIPT), "--config", str(CONFIG), "--stage", stage]
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=ROOT)


def main() -> None:
    _run("sub01")
    _run("full")
    print("Round 1 finished. Read results/round1/GATE1.md. Do not start Round 2 from this script.")


if __name__ == "__main__":
    main()
