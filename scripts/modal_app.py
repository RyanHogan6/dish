#!/usr/bin/env python3
"""Run dish milestones on a Modal A10. Photos and EEG stay on a private Volume."""

from __future__ import annotations

import json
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


def _require_round1_data() -> None:
    _require_remote_data()
    vae_weights = Path(VOLUME_MOUNT) / "results" / "vae_repaired.pt"
    if not vae_weights.is_file():
        raise FileNotFoundError(
            "Modal volume is missing the repaired VAE checkpoint. "
            "Run: python scripts/run_modal.py round1_upload\n"
            + str(vae_weights)
        )


def _commit_on_checkpoint(key: str, _path: Path) -> None:
    print(f"modal volume.commit() after checkpoint {key}", flush=True)
    volume.commit()


def _run_round1_stage(stage: str) -> None:
    from scripts.run_round1_subjects import run_round1 as run_round1_script

    runtime_cfg = _runtime_config("round1_subjects.yaml")
    prev_cwd = os.getcwd()
    try:
        os.chdir(REMOTE_ROOT)
        run_round1_script(
            config_path=runtime_cfg,
            stage=stage,
            on_checkpoint=_commit_on_checkpoint,
            device="auto",
        )
    finally:
        os.chdir(prev_cwd)


def _read_json_if_present(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _volume_entry_names(remote_dir: str) -> set[str]:
    try:
        entries = volume.listdir(remote_dir)
    except Exception:
        return set()
    names: set[str] = set()
    for entry in entries:
        remote_path = str(getattr(entry, "path", entry)).replace("\\", "/").rstrip("/")
        names.add(remote_path.split("/")[-1])
    return names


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


@app.function(
    image=image,
    gpu=str(MODAL_CFG["gpu"]),
    volumes={VOLUME_MOUNT: volume},
    timeout=int(MODAL_CFG.get("round1_timeout_s", MODAL_CFG["timeout_s"])),
    cpu=float(MODAL_CFG["cpu"]),
    memory=int(MODAL_CFG.get("round1_memory_mb", MODAL_CFG["memory_mb"])),
)
def run_round1() -> dict:
    import torch

    _link_volume()
    volume.reload()
    _require_round1_data()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this Modal worker")

    results_dir = Path(REMOTE_ROOT) / "results" / "round1"
    results_dir.mkdir(parents=True, exist_ok=True)
    print("Round 1 stage sub01: reproduce subject 1", flush=True)
    _run_round1_stage("sub01")
    volume.commit()

    repro = _read_json_if_present(results_dir / "sub01_reproduction.json")
    if not repro or not repro.get("passed"):
        print("sub-01 reproduction did not pass; stopping before the ten-subject stage", flush=True)
        return {
            "gpu": torch.cuda.get_device_name(0),
            "stage": "sub01",
            "reproduction_passed": False,
            "full_started": False,
            "round2_started": False,
            "gate1_written": False,
        }

    print("sub-01 reproduction passed; starting the ten-subject stage", flush=True)
    _run_round1_stage("full")
    volume.commit()
    gate_path = results_dir / "GATE1.md"
    print("Round 1 stopped after Gate 1. Round 2 was not started.", flush=True)
    return {
        "gpu": torch.cuda.get_device_name(0),
        "stage": "full",
        "reproduction_passed": True,
        "full_started": True,
        "round2_started": False,
        "gate1_written": gate_path.is_file(),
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


def upload_round1_data() -> dict:
    data = ROOT / "data"
    results = ROOT / "results"
    subjects = [f"sub-{index:02d}" for index in range(1, 11)]
    required = [
        data / "extracted" / "training_images",
        data / "extracted" / "test_images",
        data / "raw" / "image_metadata.npy",
        data / "weights" / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
        results / "vae_repaired.pt",
    ]
    for subject in subjects:
        required.extend(
            [
                data / "extracted" / subject / "preprocessed_eeg_training.npy",
                data / "extracted" / subject / "preprocessed_eeg_test.npy",
            ]
        )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Local Round 1 data is incomplete.\n" + "\n".join(missing)
        )

    uploaded: list[str] = []
    skipped: list[str] = []

    def _need_dir(remote_dir: str, marker: str) -> bool:
        return marker not in _volume_entry_names(remote_dir)

    def _need_file(remote_dir: str, filename: str) -> bool:
        return filename not in _volume_entry_names(remote_dir)

    with volume.batch_upload(force=True) as batch:
        if _need_dir("/data/extracted", "training_images"):
            batch.put_directory(str(data / "extracted" / "training_images"), "/data/extracted/training_images")
            uploaded.append("data/extracted/training_images")
        else:
            skipped.append("data/extracted/training_images (already on volume)")
        if _need_dir("/data/extracted", "test_images"):
            batch.put_directory(str(data / "extracted" / "test_images"), "/data/extracted/test_images")
            uploaded.append("data/extracted/test_images")
        else:
            skipped.append("data/extracted/test_images (already on volume)")
        if _need_file("/data/raw", "image_metadata.npy"):
            batch.put_file(str(data / "raw" / "image_metadata.npy"), "/data/raw/image_metadata.npy")
            uploaded.append("data/raw/image_metadata.npy")
        else:
            skipped.append("data/raw/image_metadata.npy (already on volume)")
        weight_name = "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
        if _need_file("/data/weights", weight_name):
            batch.put_file(str(data / "weights" / weight_name), f"/data/weights/{weight_name}")
            uploaded.append(f"data/weights/{weight_name}")
        else:
            skipped.append(f"data/weights/{weight_name} (already on volume)")
        if _need_file("/results", "vae_repaired.pt"):
            batch.put_file(str(results / "vae_repaired.pt"), "/results/vae_repaired.pt")
            uploaded.append("results/vae_repaired.pt")
        else:
            skipped.append("results/vae_repaired.pt (already on volume)")

        cache = data / "cache"
        train_maps = cache / "train_dinov3_vits16_mid7_pool2x4.npy"
        test_maps = cache / "test_dinov3_vits16_mid7_pool2x4.npy"
        if train_maps.is_file() and _need_file("/data/cache", train_maps.name):
            batch.put_file(str(train_maps), f"/data/cache/{train_maps.name}")
            uploaded.append(f"data/cache/{train_maps.name}")
        elif train_maps.is_file():
            skipped.append(f"data/cache/{train_maps.name} (already on volume)")
        if test_maps.is_file() and _need_file("/data/cache", test_maps.name):
            batch.put_file(str(test_maps), f"/data/cache/{test_maps.name}")
            uploaded.append(f"data/cache/{test_maps.name}")
        elif test_maps.is_file():
            skipped.append(f"data/cache/{test_maps.name} (already on volume)")

        vae_cache = results / "vae_cache"
        for cache_name in ("train_64.npy", "test_64.npy"):
            local_cache = vae_cache / cache_name
            if local_cache.is_file() and _need_file("/results/vae_cache", cache_name):
                batch.put_file(str(local_cache), f"/results/vae_cache/{cache_name}")
                uploaded.append(f"results/vae_cache/{cache_name}")
            elif local_cache.is_file():
                skipped.append(f"results/vae_cache/{cache_name} (already on volume)")

        for subject in subjects:
            local_subject = data / "extracted" / subject
            remote_subject = f"/data/extracted/{subject}"
            if _need_file(remote_subject, "preprocessed_eeg_training.npy") or _need_file(
                remote_subject, "preprocessed_eeg_test.npy"
            ):
                batch.put_directory(str(local_subject), remote_subject)
                uploaded.append(f"data/extracted/{subject}")
            else:
                skipped.append(f"data/extracted/{subject} (already on volume)")

    report = {"uploaded": uploaded, "skipped": skipped}
    print(json.dumps(report, indent=2))
    print("Round 1 upload complete. Zip archives, spikes, and unused caches were left on the desktop.")
    return report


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
    if action == "round1_upload":
        upload_round1_data()
        return
    if action == "download":
        download_results()
        return
    if action == "round1":
        upload_round1_data()
        call = run_round1.spawn()
        call_id = getattr(call, "object_id", None) or getattr(call, "function_call_id", "")
        print(
            json.dumps(
                {
                    "app_name": MODAL_CFG["app_name"],
                    "function": "run_round1",
                    "call_id": call_id,
                    "status": "spawned",
                    "progress": "modal app logs dish",
                },
                indent=2,
            )
        )
        print("Round 1 is running on Modal. Follow logs with: modal app logs dish")
        print("Round 2 will not start from this job.")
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
