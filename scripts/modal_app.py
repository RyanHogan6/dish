#!/usr/bin/env python3
"""Run dish milestones on a Modal A10. Photos and EEG stay on a private Volume."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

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
    .env(
        {
            "HF_HOME": f"{VOLUME_MOUNT}/data/hf_cache",
            "TORCH_HOME": f"{VOLUME_MOUNT}/data/hf_cache/torch",
        }
    )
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


def _configure_model_cache() -> dict[str, str]:
    hf_cache = Path(VOLUME_MOUNT) / "data" / "hf_cache"
    torch_cache = hf_cache / "torch"
    hf_cache.mkdir(parents=True, exist_ok=True)
    torch_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["TORCH_HOME"] = str(torch_cache)
    return {"HF_HOME": str(hf_cache), "TORCH_HOME": str(torch_cache)}


def _make_checkpoint_committer(prefix: str) -> Callable[[dict[str, Any] | None], None]:
    def _commit(info: dict[str, Any] | None = None) -> None:
        detail = ""
        if isinstance(info, dict):
            parts = []
            for key in (
                "key",
                "stage",
                "encoder",
                "k",
                "stimulus_type",
                "condition",
                "delay_ms",
                "wiring_seed",
            ):
                if key in info and info[key] is not None:
                    parts.append(f"{key}={info[key]}")
            if "completed" in info and "total" in info:
                parts.append(f"{info['completed']}/{info['total']}")
            if parts:
                detail = " (" + ", ".join(parts) + ")"
        print(f"modal volume.commit() after {prefix}{detail}", flush=True)
        volume.commit()

    return _commit


def _require_phase0_parity_data() -> None:
    _require_remote_data()
    round1_dir = Path(VOLUME_MOUNT) / "results" / "round1"
    needed = [
        round1_dir / "sub01_reproduction.json",
        round1_dir / "spikes",
    ]
    missing = [str(path) for path in needed if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Modal volume is missing cached Round 1 artifacts for Phase 0 parity:\n"
            + "\n".join(missing)
        )


def _require_round2_data() -> None:
    _require_round1_data()
    vol = Path(VOLUME_MOUNT)
    extracted = vol / "data" / "extracted"
    weights = vol / "data" / "weights"
    needed = [
        weights / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
        weights / "dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth",
        vol / "results" / "vae_repaired.pt",
    ]
    for index in range(1, 11):
        subject = f"sub-{index:02d}"
        needed.append(extracted / subject / "preprocessed_eeg_training.npy")
        needed.append(extracted / subject / "preprocessed_eeg_test.npy")
    missing = [str(path) for path in needed if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Modal volume is missing required Round 2 files:\n" + "\n".join(missing)
        )


def _require_round3_memory_data() -> dict[str, bool]:
    _require_remote_data()
    cache_dir = Path(VOLUME_MOUNT) / "data" / "cache"
    train_maps = cache_dir / "train_dinov3_vits16_mid7_pool2x4.npy"
    test_maps = cache_dir / "test_dinov3_vits16_mid7_pool2x4.npy"
    return {
        "train_maps_cached": train_maps.is_file(),
        "test_maps_cached": test_maps.is_file(),
    }


def _require_round3a_data() -> dict[str, bool]:
    _require_remote_data()
    vol = Path(VOLUME_MOUNT)
    extracted = vol / "data" / "extracted"
    cache_dir = vol / "data" / "cache"
    weights = vol / "data" / "weights"
    needed: list[Path] = []
    for index in range(1, 11):
        subject = f"sub-{index:02d}"
        needed.append(extracted / subject / "preprocessed_eeg_training.npy")
        needed.append(extracted / subject / "preprocessed_eeg_test.npy")

    vits_tr = cache_dir / "train_dinov3_vits16_mid7_pool2x4.npy"
    vits_te = cache_dir / "test_dinov3_vits16_mid7_pool2x4.npy"
    vits_cached = vits_tr.is_file() and vits_te.is_file()

    conv_tr = cache_dir / "train_dinov3_convnext_tiny_stage2_pool2x4.npy"
    conv_te = cache_dir / "test_dinov3_convnext_tiny_stage2_pool2x4.npy"
    conv_cached = conv_tr.is_file() and conv_te.is_file()
    conv_weights = weights / "dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"
    if not conv_cached:
        needed.append(conv_weights)

    missing = [str(path) for path in needed if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Modal volume is missing required Round 3a files:\n" + "\n".join(missing)
        )

    r1_spikes = vol / "results" / "round1" / "spikes"
    r1_summary = vol / "results" / "round1" / "round1_subjects.json"
    return {
        "vits_maps_cached": vits_cached,
        "convnext_maps_cached": conv_cached,
        "round1_spikes_dir_present": r1_spikes.is_dir(),
        "round1_summary_present": r1_summary.is_file(),
    }


def _require_category_benchmark_data() -> dict[str, bool]:
    extracted = Path(VOLUME_MOUNT) / "data" / "extracted"
    raw = Path(VOLUME_MOUNT) / "data" / "raw"
    weights = Path(VOLUME_MOUNT) / "data" / "weights"
    cache_dir = Path(VOLUME_MOUNT) / "data" / "cache"
    results_dir = Path(VOLUME_MOUNT) / "results"
    needed = [
        extracted / "training_images",
        raw / "image_metadata.npy",
        weights / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
    ]
    missing = [str(path) for path in needed if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Modal volume is missing THINGS-EEG2 files required for the category benchmark. "
            "Run: python3 scripts/run_modal.py upload\n"
            + "\n".join(missing)
        )
    train_maps = cache_dir / "train_dinov3_vits16_mid7_pool2x4.npy"
    pixel_cache = results_dir / "vae_cache" / "train_64.npy"
    return {
        "vits_maps_cached": train_maps.is_file(),
        "pixel_64_cached": pixel_cache.is_file(),
    }


def _require_recurrence_study_data() -> dict[str, bool]:
    _require_remote_data()
    vol = Path(VOLUME_MOUNT)
    extracted = vol / "data" / "extracted"
    needed: list[Path] = []
    for index in range(1, 11):
        subject = f"sub-{index:02d}"
        needed.append(extracted / subject / "preprocessed_eeg_training.npy")
        needed.append(extracted / subject / "preprocessed_eeg_test.npy")
    missing = [str(path) for path in needed if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Modal volume is missing required recurrence-study EEG files:\n"
            + "\n".join(missing)
        )
    cache_dir = vol / "data" / "cache"
    train_maps = cache_dir / "train_dinov3_vits16_mid7_pool2x4.npy"
    test_maps = cache_dir / "test_dinov3_vits16_mid7_pool2x4.npy"
    r1_spikes = vol / "results" / "round1" / "spikes"
    r3a_spikes = vol / "results" / "round3" / "round3a_spikes"
    return {
        "vits_maps_cached": train_maps.is_file() and test_maps.is_file(),
        "round1_spikes_dir_present": r1_spikes.is_dir(),
        "round3a_spikes_dir_present": r3a_spikes.is_dir(),
    }


def _require_round3a_2x2_data() -> dict[str, bool]:
    status = _require_round3a_data()
    carry_path = Path(VOLUME_MOUNT) / "results" / "round3" / "round3a_carry.json"
    if not carry_path.is_file():
        raise FileNotFoundError(
            "Modal volume is missing results/round3/round3a_carry.json required to reuse "
            "the 2 completed k=64 cells for Round 3a 2x2:\n"
            + str(carry_path)
        )
    status["round3a_carry_present"] = True
    return status


def _require_round4_packaging_data() -> dict[str, bool]:
    status = _require_round3a_data()
    vol = Path(VOLUME_MOUNT)
    status["round3a_spikes_dir_present"] = (
        vol / "results" / "round3" / "round3a_spikes"
    ).is_dir()
    status["round3a_2x2_spikes_dir_present"] = (
        vol / "results" / "round3" / "round3a_2x2_spikes"
    ).is_dir()
    return status


def verify_phase0_parity(
    *,
    spike_dir: Path,
    target: Any,
    fit_idx: Any,
    val_idx: Any,
    alpha_grid: Sequence[float],
    default_alpha: float,
    sub01_reproduction_path: Path,
    output_path: Path,
    round1_subjects_path: Path | None = None,
    pulses: dict[str, tuple[Any, Any]] | None = None,
    tolerance: float = 1e-5,
    device: str = "auto",
    on_checkpoint: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Re-score cached Round 1 sub-01 full-setting spikes with fast Ridge and verify parity.

    Strictly read-only with respect to sub01_reproduction.json, round1_subjects.json,
    and GATE1.md. Writes diagnostic results to output_path (results/round1/phase0_parity.json),
    commits via on_checkpoint, and raises RuntimeError if max_abs_diff > tolerance.
    """
    import numpy as np

    from src.checkpoint import atomic_write_json
    from src.fast_ridge import resolve_device, score_feature_matrix_targets

    started = time.time()
    resolved_device = resolve_device(device)
    alpha_grid_f = [float(a) for a in alpha_grid]
    default_alpha_f = float(default_alpha)
    tol = float(tolerance)

    if not sub01_reproduction_path.is_file():
        raise FileNotFoundError(
            f"Missing Round 1 sub-01 reproduction file: {sub01_reproduction_path}"
        )
    repro = json.loads(sub01_reproduction_path.read_text(encoding="utf-8"))
    dish_rows = repro.get("dish_rows") or []
    if not dish_rows:
        raise ValueError(f"{sub01_reproduction_path} contains no dish_rows to verify")

    round1_subjects: dict[str, Any] | None = None
    if round1_subjects_path is not None and round1_subjects_path.is_file():
        round1_subjects = json.loads(round1_subjects_path.read_text(encoding="utf-8"))

    def _load_flat(path: Path) -> np.ndarray:
        binned = np.load(path)
        flat = binned.reshape(binned.shape[0], -1).astype(np.float32)
        del binned
        return flat

    scored_spikes: dict[tuple[str, str, int, int], dict[str, float]] = {}
    scored_no_dish: dict[str, dict[str, float]] = {}
    per_run_diffs: list[dict[str, Any]] = []
    summary_diffs: list[dict[str, Any]] = []

    def _score_spike_pair(
        condition: str,
        encoder: str,
        wiring_seed: int,
        noise_seed: int,
        *,
        required: bool,
    ) -> dict[str, float] | None:
        key = (condition, encoder, int(wiring_seed), int(noise_seed))
        if key in scored_spikes:
            return scored_spikes[key]
        stem = f"full_{condition}_{encoder}_w{int(wiring_seed)}_n{int(noise_seed)}"
        train_path = spike_dir / f"{stem}_train.npy"
        test_path = spike_dir / f"{stem}_test.npy"
        if not (train_path.is_file() and test_path.is_file()):
            if required:
                raise FileNotFoundError(
                    f"Missing cached spike files for {stem}: {train_path}, {test_path}"
                )
            return None
        train_x = _load_flat(train_path)
        test_x = _load_flat(test_path)
        scored = score_feature_matrix_targets(
            train_x,
            test_x,
            [target],
            fit_idx,
            val_idx,
            alpha_grid_f,
            default_alpha=default_alpha_f,
            device=resolved_device,
        )[target.name]
        del train_x, test_x
        scored_spikes[key] = scored
        return scored

    def _score_no_dish_encoder(encoder: str) -> dict[str, float] | None:
        if pulses is None or encoder not in pulses:
            return None
        if encoder in scored_no_dish:
            return scored_no_dish[encoder]
        train_p, test_p = pulses[encoder]
        train_x = np.asarray(train_p).reshape(len(train_p), -1).astype(np.float32)
        test_x = np.asarray(test_p).reshape(len(test_p), -1).astype(np.float32)
        scored = score_feature_matrix_targets(
            train_x,
            test_x,
            [target],
            fit_idx,
            val_idx,
            alpha_grid_f,
            default_alpha=default_alpha_f,
            device=resolved_device,
        )[target.name]
        scored_no_dish[encoder] = scored
        return scored

    def _build_report(status: str) -> dict[str, Any]:
        all_diffs = [row["abs_diff"] for row in per_run_diffs] + [
            row["abs_diff"] for row in summary_diffs
        ]
        max_diff = float(max(all_diffs)) if all_diffs else 0.0
        return {
            "experiment": "phase0_parity",
            "status": status,
            "tolerance": tol,
            "max_abs_diff": max_diff,
            "passed": bool(all_diffs and max_diff <= tol),
            "elapsed_seconds": float(time.time() - started),
            "device": resolved_device,
            "n_spike_runs_scored": len(scored_spikes),
            "n_comparisons": len(all_diffs),
            "sub01_reproduction_checked": True,
            "round1_subjects_checked": bool(round1_subjects is not None),
            "per_run_diffs": per_run_diffs,
            "summary_diffs": summary_diffs,
        }

    # 1. Verify every run in sub01_reproduction.json (full setting, connections_on, dino).
    repro_fast_vals: list[float] = []
    for idx, row in enumerate(dish_rows, start=1):
        w = int(row["wiring_seed"])
        n = int(row["noise_seed"])
        scored = _score_spike_pair("connections_on", "dino", w, n, required=True)
        assert scored is not None
        ref_r = float(row["eeg_r"])
        fast_r = float(scored["eeg_r"])
        diff = abs(fast_r - ref_r)
        ref_alpha = float(row["alpha"]) if "alpha" in row else None
        fast_alpha = float(scored["alpha"])
        repro_fast_vals.append(fast_r)
        per_run_diffs.append(
            {
                "source": "sub01_reproduction",
                "setting": "full",
                "condition": "connections_on",
                "encoder": "dino",
                "wiring_seed": w,
                "noise_seed": n,
                "ref_eeg_r": ref_r,
                "fast_eeg_r": fast_r,
                "abs_diff": float(diff),
                "ref_alpha": ref_alpha,
                "fast_alpha": fast_alpha,
                "alpha_match": (ref_alpha == fast_alpha) if ref_alpha is not None else None,
                "passed": bool(diff <= tol),
            }
        )
        print(
            f"[phase0_parity {idx}/{len(dish_rows)}] sub01_repro dino w{w} n{n} | "
            f"ref={ref_r:.6f} fast={fast_r:.6f} diff={diff:.3e}",
            flush=True,
        )

    if "dish_eeg_r" in repro:
        ref_mean = float(repro["dish_eeg_r"])
        fast_mean = float(np.mean(repro_fast_vals))
        diff = abs(fast_mean - ref_mean)
        summary_diffs.append(
            {
                "source": "sub01_reproduction",
                "metric": "dish_eeg_r",
                "setting": "full",
                "condition": "connections_on",
                "encoder": "dino",
                "ref_eeg_r": ref_mean,
                "fast_eeg_r": fast_mean,
                "abs_diff": float(diff),
                "passed": bool(diff <= tol),
            }
        )

    if "no_dish_eeg_r" in repro:
        nd = _score_no_dish_encoder("dino")
        if nd is not None:
            ref_nd = float(repro["no_dish_eeg_r"])
            fast_nd = float(nd["eeg_r"])
            diff = abs(fast_nd - ref_nd)
            summary_diffs.append(
                {
                    "source": "sub01_reproduction",
                    "metric": "no_dish_eeg_r",
                    "setting": "full",
                    "condition": "no_dish",
                    "encoder": "dino",
                    "ref_eeg_r": ref_nd,
                    "fast_eeg_r": fast_nd,
                    "abs_diff": float(diff),
                    "passed": bool(diff <= tol),
                }
            )

    atomic_write_json(output_path, _build_report("in_progress"))
    if on_checkpoint is not None:
        on_checkpoint(
            {
                "stage": "sub01_reproduction",
                "encoder": "dino",
                "condition": "connections_on",
                "completed": len(scored_spikes),
            }
        )

    # 2. If round1_subjects.json is present, compare sub-01 full-setting runs whose spikes exist.
    sub01_full = (
        round1_subjects.get("per_subject", {}).get("sub-01", {}).get("full", {})
        if isinstance(round1_subjects, dict)
        else {}
    )
    for encoder, block in sub01_full.items():
        if not isinstance(block, dict):
            continue
        for condition, rows_key, mean_key in (
            ("connections_on", "dish_rows", "dish_eeg_r"),
            ("connections_off", "connections_off_rows", "connections_off_eeg_r"),
        ):
            rows = block.get(rows_key) or []
            if not rows:
                continue
            group_fast: list[float] = []
            all_present = True
            for row in rows:
                w = int(row["wiring_seed"])
                n = int(row["noise_seed"])
                scored = _score_spike_pair(condition, encoder, w, n, required=False)
                if scored is None:
                    all_present = False
                    continue
                ref_r = float(row["eeg_r"])
                fast_r = float(scored["eeg_r"])
                diff = abs(fast_r - ref_r)
                ref_alpha = float(row["alpha"]) if "alpha" in row else None
                fast_alpha = float(scored["alpha"])
                group_fast.append(fast_r)
                per_run_diffs.append(
                    {
                        "source": "round1_subjects",
                        "setting": "full",
                        "condition": condition,
                        "encoder": encoder,
                        "wiring_seed": w,
                        "noise_seed": n,
                        "ref_eeg_r": ref_r,
                        "fast_eeg_r": fast_r,
                        "abs_diff": float(diff),
                        "ref_alpha": ref_alpha,
                        "fast_alpha": fast_alpha,
                        "alpha_match": (ref_alpha == fast_alpha) if ref_alpha is not None else None,
                        "passed": bool(diff <= tol),
                    }
                )
            if all_present and group_fast and mean_key in block:
                ref_mean = float(block[mean_key])
                fast_mean = float(np.mean(group_fast))
                diff = abs(fast_mean - ref_mean)
                summary_diffs.append(
                    {
                        "source": "round1_subjects",
                        "metric": mean_key,
                        "setting": "full",
                        "condition": condition,
                        "encoder": encoder,
                        "ref_eeg_r": ref_mean,
                        "fast_eeg_r": fast_mean,
                        "abs_diff": float(diff),
                        "passed": bool(diff <= tol),
                    }
                )
            if group_fast:
                atomic_write_json(output_path, _build_report("in_progress"))
                if on_checkpoint is not None:
                    on_checkpoint(
                        {
                            "stage": "round1_subjects",
                            "encoder": encoder,
                            "condition": condition,
                            "completed": len(scored_spikes),
                        }
                    )

        if "no_dish_eeg_r" in block:
            nd = _score_no_dish_encoder(encoder)
            if nd is not None:
                ref_nd = float(block["no_dish_eeg_r"])
                fast_nd = float(nd["eeg_r"])
                diff = abs(fast_nd - ref_nd)
                summary_diffs.append(
                    {
                        "source": "round1_subjects",
                        "metric": "no_dish_eeg_r",
                        "setting": "full",
                        "condition": "no_dish",
                        "encoder": encoder,
                        "ref_eeg_r": ref_nd,
                        "fast_eeg_r": fast_nd,
                        "abs_diff": float(diff),
                        "passed": bool(diff <= tol),
                    }
                )

    report = _build_report("completed")
    atomic_write_json(output_path, report)
    if on_checkpoint is not None:
        on_checkpoint(
            {
                "stage": "final",
                "completed": len(scored_spikes),
                "max_abs_diff": report["max_abs_diff"],
                "passed": report["passed"],
            }
        )
    print(
        f"Phase 0 parity finished: max_abs_diff={report['max_abs_diff']:.3e} "
        f"passed={report['passed']} elapsed={report['elapsed_seconds']:.2f}s",
        flush=True,
    )
    if not report["passed"]:
        raise RuntimeError(
            f"Phase 0 parity check failed: max_abs_diff={report['max_abs_diff']:.3e} > {tol:.1e} "
            f"(details saved to {output_path})"
        )
    return report


@app.function(
    image=image,
    gpu=str(MODAL_CFG["gpu"]),
    volumes={VOLUME_MOUNT: volume},
    timeout=int(MODAL_CFG["timeout_s"]),
    cpu=float(MODAL_CFG["cpu"]),
    memory=int(MODAL_CFG["memory_mb"]),
)
def run_phase0_parity() -> dict:
    import numpy as np
    import torch

    from scripts.run_noise_wiring import _val_concepts
    from scripts.run_round1_subjects import _window
    from src.config import load_config, resolve_path
    from src.data.pairing import averaged_eeg
    from src.data.splits import held_out_concepts_from_training
    from src.data.things_eeg2 import load_things_eeg2
    from src.fast_ridge import EEGTargetSet
    from src.spatiotemporal import fit_site_pulse_transform

    volume.reload()
    _link_volume()
    _configure_model_cache()
    _require_phase0_parity_data()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this Modal worker")

    runtime_cfg = _runtime_config("round1_subjects.yaml")
    prev_cwd = os.getcwd()
    try:
        os.chdir(REMOTE_ROOT)
        config = load_config(runtime_cfg)
        print("Phase 0 parity: loading THINGS-EEG2 sub-01 EEG and split", flush=True)
        dataset = load_things_eeg2(config)
        val_concepts = _val_concepts(
            dataset.train_images, int(config["adapter"]["n_val_concepts"])
        )
        fit_idx_list, val_idx_list = held_out_concepts_from_training(
            dataset.train_images, val_concepts
        )
        fit_idx = np.asarray(fit_idx_list, dtype=np.int64)
        val_idx = np.asarray(val_idx_list, dtype=np.int64)
        window = _window(config, dataset.train_eeg.times_s)
        train_avg = averaged_eeg(dataset.train_eeg)
        test_avg = averaged_eeg(dataset.test_eeg)
        target = EEGTargetSet(
            name="sub-01",
            train_window=np.ascontiguousarray(train_avg[:, :, window]),
            test_window=np.ascontiguousarray(test_avg[:, :, window]),
        )
        del train_avg, test_avg, dataset

        pulses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        cache_dir = resolve_path(config, "cache_dir")
        train_map_path = cache_dir / f"train_{config['encoder']['cache_filename']}"
        test_map_path = cache_dir / f"test_{config['encoder']['cache_filename']}"
        if train_map_path.is_file() and test_map_path.is_file():
            print("Phase 0 parity: loading cached DINOv3 mid7 maps for no-dish check", flush=True)
            train_maps = np.load(train_map_path)
            test_maps = np.load(test_map_path)
            pulse_transform = fit_site_pulse_transform(train_maps, config)
            pulses["dino"] = (
                pulse_transform.transform(train_maps),
                pulse_transform.transform(test_maps),
            )
            del train_maps, test_maps

        results_dir = resolve_path(config, "results_dir") / "round1"
        report = verify_phase0_parity(
            spike_dir=results_dir / "spikes",
            target=target,
            fit_idx=fit_idx,
            val_idx=val_idx,
            alpha_grid=config["ridge"]["alpha_grid"],
            default_alpha=float(config["ridge"]["alpha"]),
            sub01_reproduction_path=results_dir / "sub01_reproduction.json",
            round1_subjects_path=results_dir / "round1_subjects.json",
            output_path=results_dir / "phase0_parity.json",
            pulses=pulses or None,
            tolerance=1e-5,
            device="cuda",
            on_checkpoint=_make_checkpoint_committer("phase0_parity"),
        )
    finally:
        os.chdir(prev_cwd)

    volume.commit()
    return {
        "gpu": torch.cuda.get_device_name(0),
        "max_abs_diff": report["max_abs_diff"],
        "passed": report["passed"],
        "tolerance": report["tolerance"],
        "elapsed_seconds": report["elapsed_seconds"],
        "n_spike_runs_scored": report["n_spike_runs_scored"],
        "n_comparisons": report["n_comparisons"],
        "round1_subjects_checked": report["round1_subjects_checked"],
        "output_path": "results/round1/phase0_parity.json",
    }


@app.function(
    image=image,
    gpu=str(MODAL_CFG["gpu"]),
    volumes={VOLUME_MOUNT: volume},
    timeout=int(MODAL_CFG.get("round2_timeout_s", MODAL_CFG["timeout_s"])),
    cpu=float(MODAL_CFG["cpu"]),
    memory=int(MODAL_CFG.get("round2_memory_mb", MODAL_CFG.get("round1_memory_mb", MODAL_CFG["memory_mb"]))),
)
def run_round2() -> dict:
    import torch

    from scripts.run_round2_selection import run_round2_selection

    volume.reload()
    _link_volume()
    cache_env = _configure_model_cache()
    _require_round2_data()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this Modal worker")

    print(
        f"Round 2 starting on {torch.cuda.get_device_name(0)} "
        f"(HF_HOME={cache_env['HF_HOME']}, TORCH_HOME={cache_env['TORCH_HOME']})",
        flush=True,
    )
    runtime_cfg = _runtime_config("round2_selection.yaml")
    prev_cwd = os.getcwd()
    try:
        os.chdir(REMOTE_ROOT)
        summary = run_round2_selection(
            runtime_cfg,
            on_checkpoint=_make_checkpoint_committer("round2"),
        )
    finally:
        os.chdir(prev_cwd)

    volume.commit()
    gate2 = summary.get("gate2", {})
    gate_path = Path(REMOTE_ROOT) / "results" / "round2" / "GATE2.md"
    print("Round 2 stopped after Gate 2. Round 3a was not started.", flush=True)
    return {
        "gpu": torch.cuda.get_device_name(0),
        "status": summary.get("status", "completed"),
        "decision": gate2.get("decision"),
        "round3_allowed": bool(gate2.get("round3_allowed", False)),
        "round3_started": False,
        "finalist_a": gate2.get("finalist_a"),
        "finalist_b": gate2.get("finalist_b"),
        "round3_widths": gate2.get("round3_widths", []),
        "completed_blocks": summary.get("completed_blocks", 0),
        "total_blocks": summary.get("total_blocks", 0),
        "gate2_written": gate_path.is_file(),
    }


@app.function(
    image=image,
    gpu=str(MODAL_CFG["gpu"]),
    volumes={VOLUME_MOUNT: volume},
    timeout=int(MODAL_CFG.get("round3a_timeout_s", 28800)),
    cpu=float(MODAL_CFG["cpu"]),
    memory=int(MODAL_CFG.get("round3a_memory_mb", 32768)),
)
def run_round3a() -> dict:
    import torch

    from scripts.run_round3a import run_round3a as run_round3a_script

    volume.reload()
    _link_volume()
    _configure_model_cache()
    cache_status = _require_round3a_data()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this Modal worker")

    print(
        f"Round 3a carry-through starting on {torch.cuda.get_device_name(0)} "
        f"(vits_cached={cache_status['vits_maps_cached']}, "
        f"convnext_cached={cache_status['convnext_maps_cached']}, "
        f"r1_spikes={cache_status['round1_spikes_dir_present']}, "
        f"r1_summary={cache_status['round1_summary_present']})",
        flush=True,
    )
    runtime_cfg = _runtime_config("round3a_carry.yaml")
    prev_cwd = os.getcwd()
    try:
        os.chdir(REMOTE_ROOT)
        summary = run_round3a_script(
            config_path=runtime_cfg,
            device="cuda",
            on_checkpoint=_make_checkpoint_committer("round3a"),
        )
    finally:
        os.chdir(prev_cwd)

    volume.commit()
    sanity = summary.get("sanity_check") or {}
    gate_path = Path(REMOTE_ROOT) / "results" / "round3" / "GATE3A.md"
    carry_path = Path(REMOTE_ROOT) / "results" / "round3" / "round3a_carry.json"
    print("Round 3a carry-through completed.", flush=True)
    return {
        "gpu": torch.cuda.get_device_name(0),
        "status": summary.get("status", "completed"),
        "sanity_check_passed": bool(sanity.get("passed", False)),
        "sub01_k64_on_r": sanity.get("mean_eeg_r"),
        "completed_units": summary.get("completed_units", 0),
        "total_units": summary.get("total_units", 0),
        "gate3a_written": gate_path.is_file(),
        "carry_json_written": carry_path.is_file(),
    }


@app.function(
    image=image,
    gpu=str(MODAL_CFG["gpu"]),
    volumes={VOLUME_MOUNT: volume},
    timeout=int(MODAL_CFG.get("round3a_2x2_timeout_s", 14400)),
    cpu=float(MODAL_CFG["cpu"]),
    memory=int(MODAL_CFG.get("round3a_2x2_memory_mb", 32768)),
)
def run_round3a_2x2() -> dict:
    import torch

    from scripts.run_round3a_2x2 import run_round3a_2x2 as run_round3a_2x2_script

    volume.reload()
    _link_volume()
    _configure_model_cache()
    cache_status = _require_round3a_2x2_data()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this Modal worker")

    print(
        f"Round 3a 2x2 packaging control starting on {torch.cuda.get_device_name(0)} "
        f"(vits_cached={cache_status['vits_maps_cached']}, "
        f"convnext_cached={cache_status['convnext_maps_cached']}, "
        f"r3a_carry={cache_status['round3a_carry_present']})",
        flush=True,
    )
    runtime_cfg = _runtime_config("round3a_2x2.yaml")
    prev_cwd = os.getcwd()
    try:
        os.chdir(REMOTE_ROOT)
        summary = run_round3a_2x2_script(
            config_path=runtime_cfg,
            device="cuda",
            on_checkpoint=_make_checkpoint_committer("round3a_2x2"),
        )
    finally:
        os.chdir(prev_cwd)

    volume.commit()
    verdict = summary.get("verdict") or {}
    gate_path = Path(REMOTE_ROOT) / "results" / "round3" / "GATE3A_2X2.md"
    summary_path = Path(REMOTE_ROOT) / "results" / "round3" / "round3a_2x2.json"
    print("Round 3a 2x2 packaging control completed.", flush=True)
    return {
        "gpu": torch.cuda.get_device_name(0),
        "status": summary.get("status", "completed"),
        "driver": verdict.get("driver"),
        "completed_units": summary.get("completed_units", 0),
        "total_units": summary.get("total_units", 0),
        "gate3a_2x2_written": gate_path.is_file(),
        "summary_json_written": summary_path.is_file(),
    }


@app.function(
    image=image,
    gpu=str(MODAL_CFG["gpu"]),
    volumes={VOLUME_MOUNT: volume},
    timeout=int(MODAL_CFG.get("round3a_diagnostics_timeout_s", 14400)),
    cpu=float(MODAL_CFG["cpu"]),
    memory=int(MODAL_CFG.get("round3a_diagnostics_memory_mb", 32768)),
)
def run_round3a_diagnostics() -> dict:
    import torch

    from scripts.run_round3a_diagnostics import (
        run_round3a_diagnostics as run_round3a_diagnostics_script,
    )

    volume.reload()
    _link_volume()
    _configure_model_cache()
    cache_status = _require_round3a_data()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this Modal worker")

    print(
        f"Round 3a diagnostics starting on {torch.cuda.get_device_name(0)} "
        f"(vits_cached={cache_status['vits_maps_cached']}, "
        f"convnext_cached={cache_status['convnext_maps_cached']}, "
        f"r1_spikes={cache_status['round1_spikes_dir_present']}, "
        f"r1_summary={cache_status['round1_summary_present']})",
        flush=True,
    )
    runtime_cfg = _runtime_config("round3a_diagnostics.yaml")
    prev_cwd = os.getcwd()
    try:
        os.chdir(REMOTE_ROOT)
        summary = run_round3a_diagnostics_script(
            config_path=runtime_cfg,
            device="cuda",
            on_checkpoint=_make_checkpoint_committer("round3a_diagnostics"),
        )
    finally:
        os.chdir(prev_cwd)

    volume.commit()
    report_path = Path(REMOTE_ROOT) / "results" / "round3" / "DIAGNOSTICS.md"
    json_path = Path(REMOTE_ROOT) / "results" / "round3" / "round3a_diagnostics.json"
    print("Round 3a diagnostics completed.", flush=True)
    return {
        "gpu": torch.cuda.get_device_name(0),
        "status": summary.get("status", "completed"),
        "n_conditions": len(summary.get("conditions", {})),
        "completed_units": summary.get("completed_units", 0),
        "total_units": summary.get("total_units", 0),
        "diagnostics_md_written": report_path.is_file(),
        "diagnostics_json_written": json_path.is_file(),
    }


@app.function(
    image=image,
    gpu=str(MODAL_CFG["gpu"]),
    volumes={VOLUME_MOUNT: volume},
    timeout=int(MODAL_CFG.get("category_benchmark_timeout_s", 3600)),
    cpu=float(MODAL_CFG["cpu"]),
    memory=int(MODAL_CFG.get("category_benchmark_memory_mb", 32768)),
)
def run_category_benchmark() -> dict:
    import torch

    from scripts.run_category_benchmark import (
        run_category_benchmark as run_category_benchmark_script,
    )

    volume.reload()
    _link_volume()
    _configure_model_cache()
    cache_status = _require_category_benchmark_data()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this Modal worker")

    print(
        f"Category-recognition benchmark starting on {torch.cuda.get_device_name(0)} "
        f"(vits_cached={cache_status['vits_maps_cached']}, "
        f"pixel_64_cached={cache_status['pixel_64_cached']})",
        flush=True,
    )
    runtime_cfg = _runtime_config("category_benchmark.yaml")
    prev_cwd = os.getcwd()
    try:
        os.chdir(REMOTE_ROOT)
        summary = run_category_benchmark_script(
            config_path=runtime_cfg,
            device="cuda",
            on_checkpoint=_make_checkpoint_committer("category_benchmark"),
        )
    finally:
        os.chdir(prev_cwd)

    volume.commit()
    report_path = Path(REMOTE_ROOT) / "results" / "category_benchmark" / "CATEGORY_BENCHMARK.md"
    summary_path = Path(REMOTE_ROOT) / "results" / "category_benchmark" / "category_benchmark.json"
    print("Category-recognition benchmark completed.", flush=True)
    return {
        "gpu": torch.cuda.get_device_name(0),
        "status": summary.get("status", "completed"),
        "completed_units": summary.get("completed_units", 0),
        "total_units": summary.get("total_units", 0),
        "report_written": report_path.is_file(),
        "summary_json_written": summary_path.is_file(),
        "output_dir": "results/category_benchmark",
    }


@app.function(
    image=image,
    gpu=str(MODAL_CFG["gpu"]),
    volumes={VOLUME_MOUNT: volume},
    timeout=int(MODAL_CFG.get("recurrence_study_timeout_s", 7200)),
    cpu=float(MODAL_CFG["cpu"]),
    memory=int(MODAL_CFG.get("recurrence_study_memory_mb", 32768)),
)
def run_recurrence_study() -> dict:
    import torch

    from scripts.run_recurrence_study import (
        run_recurrence_study as run_recurrence_study_script,
    )

    volume.reload()
    _link_volume()
    _configure_model_cache()
    cache_status = _require_recurrence_study_data()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this Modal worker")

    print(
        f"Dish recurrence study starting on {torch.cuda.get_device_name(0)} "
        f"(vits_cached={cache_status['vits_maps_cached']}, "
        f"r1_spikes={cache_status['round1_spikes_dir_present']}, "
        f"r3a_spikes={cache_status['round3a_spikes_dir_present']})",
        flush=True,
    )
    runtime_cfg = _runtime_config("recurrence_study.yaml")
    prev_cwd = os.getcwd()
    try:
        os.chdir(REMOTE_ROOT)
        summary = run_recurrence_study_script(
            config_path=runtime_cfg,
            device="cuda",
            on_checkpoint=_make_checkpoint_committer("recurrence_study"),
        )
    finally:
        os.chdir(prev_cwd)

    volume.commit()
    report_path = Path(REMOTE_ROOT) / "results" / "recurrence" / "RECURRENCE.md"
    summary_path = Path(REMOTE_ROOT) / "results" / "recurrence" / "recurrence_study.json"
    print("Dish recurrence study completed.", flush=True)
    strengths = summary.get("strengths") or {}
    return {
        "gpu": torch.cuda.get_device_name(0),
        "status": summary.get("status", "completed"),
        "no_dish_mean_eeg_r": summary.get("no_dish_mean_eeg_r"),
        "scale_1_00_mean_eeg_r": (strengths.get("scale_1.00") or {}).get("mean_eeg_r"),
        "connections_off_mean_eeg_r": (strengths.get("connections_off") or {}).get(
            "mean_eeg_r"
        ),
        "completed_units": summary.get("completed_units", 0),
        "total_units": summary.get("total_units", 0),
        "seconds": summary.get("seconds"),
        "gpu_cost_usd": summary.get("gpu_cost_usd"),
        "report_written": report_path.is_file(),
        "summary_json_written": summary_path.is_file(),
    }


@app.function(
    image=image,
    gpu=str(MODAL_CFG["gpu"]),
    volumes={VOLUME_MOUNT: volume},
    timeout=int(MODAL_CFG.get("round3_memory_timeout_s", MODAL_CFG["timeout_s"])),
    cpu=float(MODAL_CFG["cpu"]),
    memory=int(MODAL_CFG.get("round3_memory_memory_mb", MODAL_CFG["memory_mb"])),
)
def run_round3_memory() -> dict:
    import torch

    from scripts.run_round3_memory import run_round3_memory as run_round3_memory_script

    volume.reload()
    _link_volume()
    _configure_model_cache()
    cache_status = _require_round3_memory_data()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this Modal worker")

    print(
        f"Round 3b memory curve starting on {torch.cuda.get_device_name(0)} "
        f"(cached DINOv3 mid7 maps: train={cache_status['train_maps_cached']}, "
        f"test={cache_status['test_maps_cached']})",
        flush=True,
    )
    runtime_cfg = _runtime_config("round3_memory.yaml")
    prev_cwd = os.getcwd()
    try:
        os.chdir(REMOTE_ROOT)
        report = run_round3_memory_script(
            config_path=runtime_cfg,
            device="cuda",
            on_checkpoint=_make_checkpoint_committer("round3_memory"),
        )
    finally:
        os.chdir(prev_cwd)

    volume.commit()
    verdict = report.get("verdict") or {}
    gate_path = Path(REMOTE_ROOT) / "results" / "round3" / "GATE3B.md"
    print("Round 3b stopped after Gate 3b. Round 3c was not started.", flush=True)
    return {
        "gpu": torch.cuda.get_device_name(0),
        "status": report.get("status", "completed"),
        "decision": verdict.get("decision"),
        "round3c_allowed": bool(verdict.get("round3c_allowed", False)),
        "round3c_started": False,
        "network_level_memory": bool(verdict.get("network_level_memory", False)),
        "memory_attribution": verdict.get("memory_attribution"),
        "passing_delays_ms": verdict.get("passing_delays_ms", []),
        "completed_blocks": report.get("completed_blocks", 0),
        "total_blocks": report.get("total_blocks", 0),
        "gate3b_written": gate_path.is_file(),
    }


@app.function(
    image=image,
    gpu=str(MODAL_CFG["gpu"]),
    volumes={VOLUME_MOUNT: volume},
    timeout=int(MODAL_CFG.get("round4_packaging_timeout_s", 14400)),
    cpu=float(MODAL_CFG["cpu"]),
    memory=int(MODAL_CFG.get("round4_packaging_memory_mb", 32768)),
)
def run_round4_packaging() -> dict:
    import torch

    from scripts.run_round4_packaging import (
        run_round4_packaging as run_round4_packaging_script,
    )

    volume.reload()
    _link_volume()
    _configure_model_cache()
    cache_status = _require_round4_packaging_data()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this Modal worker")

    print(
        f"Round 4 concentrated packaging & 8x16 starting on {torch.cuda.get_device_name(0)} "
        f"(vits_cached={cache_status['vits_maps_cached']}, "
        f"convnext_cached={cache_status['convnext_maps_cached']}, "
        f"r1_spikes={cache_status['round1_spikes_dir_present']}, "
        f"r3a_spikes={cache_status['round3a_spikes_dir_present']}, "
        f"r3a_2x2_spikes={cache_status['round3a_2x2_spikes_dir_present']})",
        flush=True,
    )
    runtime_cfg = _runtime_config("round4_packaging.yaml")
    prev_cwd = os.getcwd()
    try:
        os.chdir(REMOTE_ROOT)
        summary = run_round4_packaging_script(
            config_path=runtime_cfg,
            device="cuda",
            on_checkpoint=_make_checkpoint_committer("round4_packaging"),
        )
    finally:
        os.chdir(prev_cwd)

    volume.commit()
    md_path = Path(REMOTE_ROOT) / "results" / "round4" / "ROUND4_PACKAGING.md"
    json_path = Path(REMOTE_ROOT) / "results" / "round4" / "round4_packaging.json"
    print("Round 4 concentrated packaging & 8x16 completed.", flush=True)
    return {
        "gpu": torch.cuda.get_device_name(0),
        "status": summary.get("status", "completed"),
        "n_conditions": len(summary.get("conditions") or {}),
        "completed_units": summary.get("completed_units", 0),
        "total_units": summary.get("total_units", 0),
        "round4_md_written": md_path.is_file(),
        "round4_json_written": json_path.is_file(),
    }


def _spawn_detached(
    modal_fn: Any,
    fn_name: str,
    notes: Sequence[str] = (),
) -> dict[str, Any]:
    call = modal_fn.spawn()
    call_id = getattr(call, "object_id", None) or getattr(call, "function_call_id", "")
    app_id = getattr(app, "app_id", None) or MODAL_CFG.get("app_id", "")
    payload = {
        "app_name": MODAL_CFG["app_name"],
        "app_id": app_id,
        "function": fn_name,
        "call_id": call_id,
        "status": "spawned",
        "progress": f"modal app logs {MODAL_CFG['app_name']}",
    }
    print(json.dumps(payload, indent=2), flush=True)
    for line in notes:
        print(line, flush=True)
    return payload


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
        _spawn_detached(
            run_round1,
            "run_round1",
            notes=[
                f"Round 1 is running on Modal. Follow logs with: modal app logs {MODAL_CFG['app_name']}",
                "Round 2 will not start from this job.",
            ],
        )
        return
    if action == "phase0_parity":
        _spawn_detached(
            run_phase0_parity,
            "run_phase0_parity",
            notes=[
                f"Phase 0 parity check is running on Modal. Follow logs with: modal app logs {MODAL_CFG['app_name']}",
                "Writes results/round1/phase0_parity.json without overwriting GATE1.md or round1_subjects.json.",
            ],
        )
        return
    if action == "round2":
        _spawn_detached(
            run_round2,
            "run_round2",
            notes=[
                f"Round 2 encoder/width selection is running on Modal. Follow logs with: modal app logs {MODAL_CFG['app_name']}",
                "Round 3a will not start from this job.",
            ],
        )
        return
    if action == "round3a":
        _spawn_detached(
            run_round3a,
            "run_round3a",
            notes=[
                f"Round 3a carry-through is running on Modal. Follow logs with: modal app logs {MODAL_CFG['app_name']}",
                "Writes results/round3/round3a_carry.json and results/round3/GATE3A.md.",
            ],
        )
        return
    if action == "round3a_2x2":
        _spawn_detached(
            run_round3a_2x2,
            "run_round3a_2x2",
            notes=[
                f"Round 3a 2x2 packaging control is running on Modal. Follow logs with: modal app logs {MODAL_CFG['app_name']}",
                "Reuses 2 completed k=64 cells from results/round3/round3a_carry.json and writes results/round3/round3a_2x2.json and results/round3/GATE3A_2X2.md.",
            ],
        )
        return
    if action == "round3a_diagnostics":
        _spawn_detached(
            run_round3a_diagnostics,
            "run_round3a_diagnostics",
            notes=[
                f"Round 3a diagnostics is running on Modal. Follow logs with: modal app logs {MODAL_CFG['app_name']}",
                "Writes results/round3/round3a_diagnostics.json and results/round3/DIAGNOSTICS.md.",
            ],
        )
        return
    if action == "round3_memory":
        _spawn_detached(
            run_round3_memory,
            "run_round3_memory",
            notes=[
                f"Round 3b memory curve is running on Modal. Follow logs with: modal app logs {MODAL_CFG['app_name']}",
                "Round 3c will not start from this job.",
            ],
        )
        return
    if action == "round4_packaging":
        _spawn_detached(
            run_round4_packaging,
            "run_round4_packaging",
            notes=[
                f"Round 4 concentrated packaging & 8x16 is running on Modal. Follow logs with: modal app logs {MODAL_CFG['app_name']}",
                "Writes results/round4/round4_packaging.json and results/round4/ROUND4_PACKAGING.md.",
            ],
        )
        return
    if action == "category_benchmark":
        _spawn_detached(
            run_category_benchmark,
            "run_category_benchmark",
            notes=[
                f"Category-recognition benchmark is running on Modal. Follow logs with: modal app logs {MODAL_CFG['app_name']}",
                "Writes results/category_benchmark/category_benchmark.json and results/category_benchmark/CATEGORY_BENCHMARK.md.",
            ],
        )
        return
    if action == "recurrence_study":
        _spawn_detached(
            run_recurrence_study,
            "run_recurrence_study",
            notes=[
                f"Dish recurrence study is running on Modal. Follow logs with: modal app logs {MODAL_CFG['app_name']}",
                "Writes results/recurrence/recurrence_study.json and results/recurrence/RECURRENCE.md.",
            ],
        )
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
