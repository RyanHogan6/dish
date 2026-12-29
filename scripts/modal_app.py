#!/usr/bin/env python3
"""Run dish milestones on a Modal A10. Photos and EEG stay on a private Volume."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal
import yaml

def _project_root() -> Path:
    here = Path(__file__).resolve()
    candidates = [
        here.parent.parent,  # local: scripts/modal_app.py
        Path("/root/dish"),  # remote worker mount
        here.parent,
    ]
    for candidate in candidates:
        if (candidate / "configs" / "modal.yaml").is_file():
            return candidate
    raise FileNotFoundError(
        "Could not find configs/modal.yaml next to the dish project root"
    )


ROOT = _project_root()
sys.path.insert(0, str(ROOT))


def _load_modal_config() -> dict:
    path = ROOT / "configs" / "modal.yaml"
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    app_id = os.environ.get("MODAL_APP_ID", "").strip()
    app_name = os.environ.get("MODAL_APP_NAME", "").strip()
    if app_id:
        config["app_id"] = app_id
    if app_name:
        config["app_name"] = app_name
    elif config.get("app_id"):
        # An existing Modal app id is not a lookup key; keep the configured name.
        pass
    return config


MODAL_CFG = _load_modal_config()
REMOTE_ROOT = str(MODAL_CFG["remote_root"])
VOLUME_MOUNT = str(MODAL_CFG["volume_mount"])

app = modal.App(str(MODAL_CFG["app_name"]))
volume = modal.Volume.from_name(
    str(MODAL_CFG["volume_name"]),
    create_if_missing=True,
    version=int(MODAL_CFG["volume_version"]),
)

image = (
    modal.Image.debian_slim(python_version=str(MODAL_CFG["python_version"]))
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .add_local_dir(str(ROOT / "src"), remote_path=f"{REMOTE_ROOT}/src")
    .add_local_dir(str(ROOT / "scripts"), remote_path=f"{REMOTE_ROOT}/scripts")
    .add_local_dir(str(ROOT / "configs"), remote_path=f"{REMOTE_ROOT}/configs")
    .add_local_dir(
        str(ROOT / "third_party" / "dinov3"),
        remote_path=f"{REMOTE_ROOT}/third_party/dinov3",
    )
)


def _link_volume() -> None:
    root = Path(REMOTE_ROOT)
    data_src = Path(VOLUME_MOUNT) / "data"
    results_src = Path(VOLUME_MOUNT) / "results"
    data_src.mkdir(parents=True, exist_ok=True)
    results_src.mkdir(parents=True, exist_ok=True)
    data_dst = root / "data"
    results_dst = root / "results"
    if data_dst.is_symlink() or data_dst.exists():
        if data_dst.is_symlink() or data_dst.is_file():
            data_dst.unlink()
        elif data_dst.is_dir() and not any(data_dst.iterdir()):
            data_dst.rmdir()
    if results_dst.is_symlink() or results_dst.exists():
        if results_dst.is_symlink() or results_dst.is_file():
            results_dst.unlink()
        elif results_dst.is_dir() and not any(results_dst.iterdir()):
            results_dst.rmdir()
    if not data_dst.exists():
        data_dst.symlink_to(data_src)
    if not results_dst.exists():
        results_dst.symlink_to(results_src)


def _require_remote_data() -> None:
    extracted = Path(VOLUME_MOUNT) / "data" / "extracted"
    raw = Path(VOLUME_MOUNT) / "data" / "raw"
    weights = Path(VOLUME_MOUNT) / "data" / "weights"
    needed = [
        extracted / "training_images",
        extracted / "test_images",
        extracted / "sub-01" / "preprocessed_eeg_training.npy",
        extracted / "sub-01" / "preprocessed_eeg_test.npy",
        raw / "image_metadata.npy",
        weights / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
    ]
    missing = [str(path) for path in needed if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Modal volume is missing THINGS-EEG2 files. "
            "Run: python3 scripts/run_modal.py upload\n"
            + "\n".join(missing)
        )


def _runtime_config(config_name: str) -> Path:
    source = Path(REMOTE_ROOT) / "configs" / config_name
    with source.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["encoder"]["device"] = "cuda"
    config["encoder"]["batch_size"] = int(MODAL_CFG["encoder_batch_size"])
    config["paths"]["project_root"] = REMOTE_ROOT
    dest = Path("/tmp") / f"runtime_{config_name}"
    dest.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return dest


def _run_script(script: str, config_name: str, limit: int | None) -> None:
    command = [
        sys.executable,
        str(Path(REMOTE_ROOT) / "scripts" / script),
        "--config",
        str(_runtime_config(config_name)),
    ]
    if limit is not None:
        command.extend(["--limit", str(limit)])
    env = os.environ.copy()
    env["PYTHONPATH"] = REMOTE_ROOT
    subprocess.run(command, check=True, cwd=REMOTE_ROOT, env=env)


@app.function(
    image=image,
    gpu=str(MODAL_CFG["gpu"]),
    volumes={VOLUME_MOUNT: volume},
    timeout=int(MODAL_CFG["timeout_s"]),
    cpu=float(MODAL_CFG["cpu"]),
    memory=int(MODAL_CFG["memory_mb"]),
)
def gpu_smoke() -> dict:
    import torch

    _link_volume()
    volume.reload()
    _require_remote_data()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this Modal worker")
    return {
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "app_name": MODAL_CFG["app_name"],
        "app_id": MODAL_CFG.get("app_id", ""),
    }


@app.function(
    image=image,
    gpu=str(MODAL_CFG["gpu"]),
    volumes={VOLUME_MOUNT: volume},
    timeout=int(MODAL_CFG["timeout_s"]),
    cpu=float(MODAL_CFG["cpu"]),
    memory=int(MODAL_CFG["memory_mb"]),
)
def run_milestone(milestone: int, limit: int | None = None) -> dict:
    import torch

    _link_volume()
    volume.reload()
    _require_remote_data()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this Modal worker")

    if milestone == 1:
        _run_script("run_milestone1.py", "milestone1.yaml", limit)
        summary_name = "experiment0_summary.json"
    elif milestone == 2:
        _run_script("run_milestone2.py", "milestone2.yaml", limit)
        summary_name = "milestone2_summary.json"
    elif milestone == 3:
        _run_script("run_milestone3.py", "milestone3.yaml", limit)
        summary_name = "milestone3_summary.json"
    elif milestone == 4:
        _run_script("run_spatiotemporal.py", "spatiotemporal.yaml", limit)
        summary_name = "spatiotemporal_summary.json"
    elif milestone == 5:
        _run_script("run_preservation.py", "preservation.yaml", limit)
        summary_name = "preservation_summary.json"
    elif milestone == 6:
        _run_script("run_preservation_teach.py", "preservation.yaml", limit)
        summary_name = "preservation_teach_summary.json"
    elif milestone == 7:
        _run_script("run_noise_wiring.py", "noise_wiring.yaml", limit)
        summary_name = "noise_wiring_summary.json"
    elif milestone == 8:
        _run_script("run_noise_split.py", "noise_split.yaml", limit)
        summary_name = "noise_split_summary.json"
    elif milestone == 9:
        _run_script("run_input_fix.py", "input_fix.yaml", limit)
        summary_name = "input_fix_summary.json"
    elif milestone == 10:
        _run_script("run_teach_baselines.py", "teach_baselines.yaml", limit)
        summary_name = "teach_baselines_summary.json"
    elif milestone == 11:
        _run_script("run_distill_baseline.py", "distill.yaml", limit)
        summary_name = "distill_baseline_summary.json"
    elif milestone == 12:
        _run_script("run_distill_teach_pilot.py", "distill.yaml", limit)
        summary_name = "distill_teach_pilot_summary.json"
    elif milestone == 13:
        _run_script("run_distill_teach_diagnose.py", "distill.yaml", limit)
        summary_name = "distill_teach_diagnose_summary.json"
    elif milestone == 14:
        _run_script("run_adapter_stage1.py", "adapter.yaml", limit)
        summary_name = "adapter_stage1_summary.json"
    elif milestone == 15:
        _run_script("run_adapter_stage1_repair.py", "adapter.yaml", limit)
        summary_name = "adapter_stage1_repair_summary.json"
    elif milestone == 16:
        _run_script("run_noise_audit.py", "adapter.yaml", limit)
        summary_name = "noise_audit_summary.json"
    elif milestone == 17:
        _run_script("run_adapter_stage2.py", "adapter.yaml", limit)
        summary_name = "adapter_stage2_summary.json"
    elif milestone == 18:
        _run_script("run_adapter_stage3.py", "adapter.yaml", limit)
        summary_name = "adapter_stage3_summary.json"
    elif milestone == 19:
        _run_script("run_side_carry.py", "adapter.yaml", limit)
        summary_name = "side_carry_summary.json"
    elif milestone == 20:
        _run_script("run_compress.py", "adapter.yaml", limit)
        summary_name = "compress_summary.json"
    elif milestone == 21:
        _run_script("run_vae_baseline.py", "adapter.yaml", limit)
        summary_name = "vae_baseline_summary.json"
    elif milestone == 22:
        _run_script("run_vae_repair_score.py", "adapter.yaml", limit)
        summary_name = "vae_repair_score_summary.json"
    elif milestone == 23:
        _run_script("run_dino_trim_control.py", "adapter.yaml", limit)
        summary_name = "dino_trim_control_summary.json"
    elif milestone == 24:
        _run_script("run_vae_trim_control.py", "adapter.yaml", limit)
        summary_name = "vae_trim_control_summary.json"
    else:
        raise ValueError(f"Unknown milestone {milestone}")

    volume.commit()
    summary_path = Path(REMOTE_ROOT) / "results" / summary_name
    summary_text = summary_path.read_text(encoding="utf-8") if summary_path.exists() else ""
    figures = sorted(
        path.name for path in (Path(REMOTE_ROOT) / "results" / "figures").glob("*.png")
    )
    return {
        "milestone": milestone,
        "limit": limit,
        "gpu": torch.cuda.get_device_name(0),
        "summary_name": summary_name,
        "summary": summary_text,
        "figures": figures,
    }


def upload_local_data() -> None:
    data = ROOT / "data"
    required = [
        data / "extracted" / "training_images",
        data / "extracted" / "test_images",
        data / "extracted" / "sub-01",
        data / "raw" / "image_metadata.npy",
        data / "weights" / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Local data is incomplete. Download and extract first.\n"
            + "\n".join(missing)
        )
    print(f"uploading local data/ to volume {MODAL_CFG['volume_name']}")
    with volume.batch_upload(force=True) as batch:
        batch.put_directory(str(data / "extracted"), "/data/extracted")
        batch.put_directory(str(data / "raw"), "/data/raw")
        batch.put_directory(str(data / "weights"), "/data/weights")
        cache = data / "cache"
        if cache.is_dir():
            batch.put_directory(str(cache), "/data/cache")
    print("upload complete")


def download_results() -> None:
    local_results = ROOT / "results"
    local_results.mkdir(parents=True, exist_ok=True)
    figures = local_results / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "data" / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    def _pull_dir(remote_dir: str, local_dir: Path) -> None:
        try:
            entries = volume.listdir(remote_dir, recursive=True)
        except Exception as exc:  # noqa: BLE001
            print(f"skip {remote_dir}: {exc}")
            return
        remote_prefix = remote_dir.strip("/")
        for entry in entries:
            entry_type = getattr(entry, "type", None)
            if entry_type is not None and str(entry_type).endswith("DIRECTORY"):
                continue
            remote_path = str(entry.path).lstrip("/")
            if remote_path.endswith("/"):
                continue
            if remote_path == remote_prefix:
                relative = Path(remote_path).name
            elif remote_path.startswith(remote_prefix + "/"):
                relative = remote_path[len(remote_prefix) + 1 :]
            else:
                continue
            target = local_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = b"".join(volume.read_file(remote_path))
            target.write_bytes(payload)
            print(f"pulled {remote_path} -> {target}")

    _pull_dir("/results", local_results)
    _pull_dir("/data/cache", cache)


@app.local_entrypoint()
def main(
    action: str = "smoke",
    milestone: int = 2,
    limit: int = 64,
    full: bool = False,
) -> None:
    print(
        f"Modal app name={MODAL_CFG['app_name']} "
        f"app_id={MODAL_CFG.get('app_id') or '(not set)'} "
        f"gpu={MODAL_CFG['gpu']}"
    )
    if action == "upload":
        upload_local_data()
        return
    if action == "download":
        download_results()
        return
    if action == "smoke":
        print(gpu_smoke.remote())
        result = run_milestone.remote(2, None if full else int(limit))
        print(result["summary"] or result)
        download_results()
        return
    if action in {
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
        "all",
    }:
        run_limit = None if full or limit <= 0 else int(limit)
        if action in {"milestone1", "all"}:
            result = run_milestone.remote(1, run_limit)
            print(result["summary"] or result)
        if action in {"milestone2", "all"}:
            result = run_milestone.remote(2, run_limit)
            print(result["summary"] or result)
        if action in {"milestone3", "all"}:
            result = run_milestone.remote(3, run_limit)
            print(result["summary"] or result)
        if action == "spatiotemporal":
            result = run_milestone.remote(4, run_limit)
            print(result["summary"] or result)
        if action == "preservation":
            result = run_milestone.remote(5, run_limit)
            print(result["summary"] or result)
        if action == "preservation_teach":
            result = run_milestone.remote(6, run_limit)
            print(result["summary"] or result)
        if action == "noise_wiring":
            result = run_milestone.remote(7, run_limit)
            print(result["summary"] or result)
        if action == "noise_split":
            result = run_milestone.remote(8, run_limit)
            print(result["summary"] or result)
        if action == "input_fix":
            result = run_milestone.remote(9, run_limit)
            print(result["summary"] or result)
        if action == "teach_baselines":
            result = run_milestone.remote(10, run_limit)
            print(result["summary"] or result)
        if action == "distill":
            result = run_milestone.remote(11, run_limit)
            print(result["summary"] or result)
        if action == "distill_pilot":
            result = run_milestone.remote(12, run_limit)
            print(result["summary"] or result)
        if action == "distill_diagnose":
            result = run_milestone.remote(13, run_limit)
            print(result["summary"] or result)
        if action == "adapter_stage1":
            result = run_milestone.remote(14, run_limit)
            print(result["summary"] or result)
        if action == "adapter_stage1_repair":
            result = run_milestone.remote(15, run_limit)
            print(result["summary"] or result)
        if action == "noise_audit":
            result = run_milestone.remote(16, run_limit)
            print(result["summary"] or result)
        if action == "adapter_stage2":
            result = run_milestone.remote(17, run_limit)
            print(result["summary"] or result)
        if action == "adapter_stage3":
            result = run_milestone.remote(18, run_limit)
            print(result["summary"] or result)
        if action == "side_carry":
            result = run_milestone.remote(19, run_limit)
            print(result["summary"] or result)
        if action == "compress":
            result = run_milestone.remote(20, run_limit)
            print(result["summary"] or result)
        if action == "vae_baseline":
            result = run_milestone.remote(21, run_limit)
            print(result["summary"] or result)
        if action == "vae_repair_score":
            result = run_milestone.remote(22, run_limit)
            print(result["summary"] or result)
        if action == "dino_trim_control":
            result = run_milestone.remote(23, run_limit)
            print(result["summary"] or result)
            local_results = ROOT / "results"
            local_results.mkdir(parents=True, exist_ok=True)
            remote_path = "results/dino_trim_control_summary.json"
            target = local_results / "dino_trim_control_summary.json"
            payload = b"".join(volume.read_file(remote_path))
            target.write_bytes(payload)
            print(f"pulled {remote_path} -> {target}")
            return
        if action == "vae_trim_control":
            result = run_milestone.remote(24, run_limit)
            print(result["summary"] or result)
            local_results = ROOT / "results"
            local_results.mkdir(parents=True, exist_ok=True)
            remote_path = "results/vae_trim_control_summary.json"
            target = local_results / "vae_trim_control_summary.json"
            payload = b"".join(volume.read_file(remote_path))
            target.write_bytes(payload)
            print(f"pulled {remote_path} -> {target}")
            return
        download_results()
        return
    raise ValueError(f"Unknown action {action}")
