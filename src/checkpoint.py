"""Reusable incremental JSON checkpointing and live progress reporting.

Used by Round 1, Round 2, and Round 3 runners so preemptions resume cleanly
without losing completed scores and users can monitor live progress.md output.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

CheckpointCallback = Callable[[str, Path], None]

_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def safe_checkpoint_filename(key: str) -> str:
    cleaned = _SAFE_KEY_RE.sub("_", key.strip()).strip("._")
    if not cleaned:
        raise ValueError(f"Checkpoint key {key!r} produced an empty filename")
    return f"{cleaned}.json"


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    with tmp_path.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def atomic_write_json(path: Path, payload: Any) -> None:
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    atomic_write_text(path, text)


def _env_hook_callback() -> CheckpointCallback | None:
    cmd = os.environ.get("DISH_CHECKPOINT_HOOK_CMD", "").strip()
    if not cmd:
        return None

    def _run_hook(key: str, path: Path) -> None:
        env = os.environ.copy()
        env["DISH_CHECKPOINT_KEY"] = key
        env["DISH_CHECKPOINT_PATH"] = str(path)
        subprocess.run(cmd, shell=True, check=True, env=env)

    return _run_hook


class CheckpointStore:
    """Atomic per-block JSON checkpoints with live progress.md and commit hooks."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        progress_path: str | Path | None = None,
        title: str = "Run progress",
        total_units: int = 0,
        on_checkpoint: CheckpointCallback | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.progress_path = Path(progress_path) if progress_path is not None else None
        self.title = title
        self.total_units = int(total_units)
        self.on_checkpoint = on_checkpoint if on_checkpoint is not None else _env_hook_callback()
        self.metadata = dict(metadata) if metadata else {}

        self._started_monotonic = time.monotonic()
        self._started_utc = _utc_now_iso()
        self._completed_keys: set[str] = set()
        self._session_completed: int = 0
        self._resumed_count: int = 0
        self._history: list[dict[str, Any]] = []
        self._running_scores: dict[str, str] = {}

    def path_for(self, key: str) -> Path:
        return self.checkpoint_dir / safe_checkpoint_filename(key)

    def has(self, key: str) -> bool:
        path = self.path_for(key)
        if not path.is_file():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return isinstance(data, dict) and data.get("key") == key and "payload" in data

    def load(self, key: str) -> Any | None:
        path = self.path_for(key)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if isinstance(data, dict) and data.get("key") == key and "payload" in data:
            return data["payload"]
        return None

    def set_total(self, total_units: int) -> None:
        self.total_units = int(total_units)

    def is_recorded(self, key: str) -> bool:
        return key in self._completed_keys

    def update_running_score(self, label: str, value: str) -> None:
        self._running_scores[label] = value

    def _elapsed_s(self) -> float:
        return max(0.0, time.monotonic() - self._started_monotonic)

    def _eta_s(self) -> float | None:
        if self.total_units <= 0:
            return None
        remaining = max(0, self.total_units - len(self._completed_keys))
        if remaining == 0:
            return 0.0
        if self._session_completed <= 0:
            return None
        rate = self._elapsed_s() / self._session_completed
        return rate * remaining

    def _record_progress(
        self,
        key: str,
        *,
        resumed: bool,
        progress_summary: str | None,
        metrics: dict[str, Any] | None,
        advance: bool,
    ) -> None:
        if advance and key not in self._completed_keys:
            self._completed_keys.add(key)
            if resumed:
                self._resumed_count += 1
            else:
                self._session_completed += 1
        self._history.append(
            {
                "key": key,
                "status": "resumed" if resumed else "saved",
                "time_utc": _utc_now_iso(),
                "summary": progress_summary or "",
                "metrics": metrics or {},
            }
        )

    def _format_stdout_line(self, key: str, *, resumed: bool, progress_summary: str | None) -> str:
        done = len(self._completed_keys)
        total_str = str(self.total_units) if self.total_units > 0 else "?"
        elapsed_str = format_duration(self._elapsed_s())
        eta_val = self._eta_s()
        eta_str = format_duration(eta_val) if eta_val is not None else "--:--"
        tag = "resume" if resumed else "done"
        parts = [f"[{done}/{total_str}] {tag} {key}", f"elapsed {elapsed_str}", f"ETA {eta_str}"]
        if progress_summary:
            parts.append(progress_summary)
        return " | ".join(parts)

    def render_progress_markdown(
        self,
        *,
        status: str = "running",
        extra_sections: list[str] | None = None,
    ) -> str:
        done = len(self._completed_keys)
        total = self.total_units
        pct = (100.0 * done / total) if total > 0 else 0.0
        elapsed_str = format_duration(self._elapsed_s())
        eta_val = self._eta_s()
        eta_str = format_duration(eta_val) if eta_val is not None else "n/a"

        lines = [
            f"# {self.title}",
            "",
            f"- status: **{status}**",
            f"- progress: `{done}/{total}` ({pct:.1f}%)",
            f"- resumed checkpoints: `{self._resumed_count}` | computed this run: `{self._session_completed}`",
            f"- elapsed: `{elapsed_str}` | ETA: `{eta_str}`",
            f"- started (UTC): `{self._started_utc}` | updated (UTC): `{_utc_now_iso()}`",
        ]
        for k, v in self.metadata.items():
            lines.append(f"- {k}: `{v}`")

        if self._running_scores:
            lines.extend(["", "## Running scores", "", "| block | summary |", "| --- | --- |"])
            for label, val in self._running_scores.items():
                lines.append(f"| {label} | {val} |")

        if self._history:
            lines.extend(["", "## Completed blocks", "", "| # | block | mode | time (UTC) | summary |", "| --- | --- | --- | --- | --- |"])
            for idx, item in enumerate(self._history, start=1):
                lines.append(
                    f"| {idx} | `{item['key']}` | {item['status']} | {item['time_utc']} | {item['summary']} |"
                )

        if extra_sections:
            lines.extend(["", *extra_sections])

        return "\n".join(lines) + "\n"

    def write_progress(
        self,
        *,
        status: str = "running",
        extra_sections: list[str] | None = None,
    ) -> None:
        if self.progress_path is None:
            return
        atomic_write_text(
            self.progress_path,
            self.render_progress_markdown(status=status, extra_sections=extra_sections),
        )

    def save(
        self,
        key: str,
        payload: Any,
        *,
        progress_summary: str | None = None,
        metrics: dict[str, Any] | None = None,
        advance: bool = True,
        commit: bool = True,
    ) -> Path:
        path = self.path_for(key)
        record = {
            "key": key,
            "saved_at_utc": _utc_now_iso(),
            "payload": payload,
        }
        atomic_write_json(path, record)
        self._record_progress(
            key,
            resumed=False,
            progress_summary=progress_summary,
            metrics=metrics,
            advance=advance,
        )
        self.write_progress(status="running")
        print(
            self._format_stdout_line(key, resumed=False, progress_summary=progress_summary),
            flush=True,
        )
        if commit and self.on_checkpoint is not None:
            self.on_checkpoint(key, path)
        return path

    def mark_resumed(
        self,
        key: str,
        *,
        progress_summary: str | None = None,
        metrics: dict[str, Any] | None = None,
        advance: bool = True,
    ) -> None:
        self._record_progress(
            key,
            resumed=True,
            progress_summary=progress_summary,
            metrics=metrics,
            advance=advance,
        )
        self.write_progress(status="running")
        print(
            self._format_stdout_line(key, resumed=True, progress_summary=progress_summary),
            flush=True,
        )

    def finish(
        self,
        *,
        extra_sections: list[str] | None = None,
        commit: bool = True,
    ) -> None:
        self.write_progress(status="completed", extra_sections=extra_sections)
        if commit and self.on_checkpoint is not None:
            target = self.progress_path or self.checkpoint_dir
            self.on_checkpoint("__complete__", target)
