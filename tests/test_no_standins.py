from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config


def test_config_uses_things_eeg2_not_standins():
    config = load_config(ROOT / "configs" / "milestone1.yaml")
    assert config["dataset"]["name"] == "things-eeg2"
    assert config["encoder"]["name"] == "dinov2"
    assert config["encoder"]["model_id"] == "facebook/dinov2-small"
    assert config["encoder"]["feature"] == "class_token"
    source = (ROOT / "scripts" / "run_milestone1.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "sklearn.datasets" not in lowered
    assert "load_digits" not in lowered


def test_milestone2_config_uses_dinov3_and_things_eeg2():
    config = load_config(ROOT / "configs" / "milestone2.yaml")
    assert config["dataset"]["name"] == "things-eeg2"
    assert config["encoder"]["name"] == "dinov3"
    assert config["encoder"]["hub_name"] == "dinov3_vits16"
    assert config["encoder"]["feature"] == "class_token"
    assert config["dish"]["n_pads"] == 64
    source = (ROOT / "scripts" / "run_milestone2.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered


def test_milestone3_config_uses_dinov3_and_things_eeg2():
    config = load_config(ROOT / "configs" / "milestone3.yaml")
    assert config["dataset"]["name"] == "things-eeg2"
    assert config["encoder"]["name"] == "dinov3"
    assert config["teaching"]["dino_teacher"] == "dinov3_vits16_cls"
    assert config["teaching"]["normalize_spikes"] is True
    assert config["teaching"]["recover_photo_numbers_first"] is True
    assert int(config["teaching"]["input_epochs"]) >= 1
    assert int(config["teaching"]["epochs"]) > 8
    source = (ROOT / "scripts" / "run_milestone3.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered


def test_spatiotemporal_config_uses_dinov3_patches_and_things_eeg2():
    config = load_config(ROOT / "configs" / "spatiotemporal.yaml")
    assert config["dataset"]["name"] == "things-eeg2"
    assert config["encoder"]["name"] == "dinov3"
    assert config["encoder"]["feature"] == "mid_patch_tokens"
    assert int(config["stimulus"]["n_sites"]) < int(config["dish"]["n_pads"])
    assert int(config["stimulus"]["n_sites"]) == len(config["stimulus"]["stim_pad_indices"])
    source = (ROOT / "scripts" / "run_spatiotemporal.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered


def test_preservation_config_uses_dinov3_patches_and_things_eeg2():
    config = load_config(ROOT / "configs" / "preservation.yaml")
    assert config["dataset"]["name"] == "things-eeg2"
    assert config["encoder"]["name"] == "dinov3"
    assert config["encoder"]["feature"] == "mid_patch_tokens"
    source = (ROOT / "scripts" / "run_preservation.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered


def test_noise_wiring_config_uses_dinov3_patches_and_things_eeg2():
    config = load_config(ROOT / "configs" / "noise_wiring.yaml")
    assert config["dataset"]["name"] == "things-eeg2"
    assert config["encoder"]["name"] == "dinov3"
    assert float(config["dish"]["max_rate_hz"]) == 80
    source = (ROOT / "scripts" / "run_noise_wiring.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered


def test_noise_split_config_uses_dinov3_patches_and_things_eeg2():
    config = load_config(ROOT / "configs" / "noise_split.yaml")
    assert config["dataset"]["name"] == "things-eeg2"
    assert config["encoder"]["name"] == "dinov3"
    assert float(config["noise_split"]["pass_mark_dino_r"]) == 0.173
    source = (ROOT / "scripts" / "run_noise_split.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered


def test_input_fix_config_uses_dinov3_patches_and_things_eeg2():
    config = load_config(ROOT / "configs" / "input_fix.yaml")
    assert config["dataset"]["name"] == "things-eeg2"
    assert config["encoder"]["name"] == "dinov3"
    source = (ROOT / "scripts" / "run_input_fix.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered


def test_teach_baselines_config_uses_dinov3_patches_and_things_eeg2():
    config = load_config(ROOT / "configs" / "teach_baselines.yaml")
    assert config["dataset"]["name"] == "things-eeg2"
    assert config["encoder"]["name"] == "dinov3"
    assert config["dish"]["pulse_mode"] == "amplitude"
    source = (ROOT / "scripts" / "run_teach_baselines.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered


def test_distill_config_uses_dinov3_target_and_things_eeg2():
    config = load_config(ROOT / "configs" / "distill.yaml")
    assert config["dataset"]["name"] == "things-eeg2"
    assert config["encoder"]["name"] == "dinov3"
    source = (ROOT / "scripts" / "run_distill_baseline.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered


def test_distill_pilot_script_avoids_standins():
    source = (ROOT / "scripts" / "run_distill_teach_pilot.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered
    config = load_config(ROOT / "configs" / "distill.yaml")
    assert config["teaching"]["train_coupling"] is False
    assert config["dish"]["pulse_mode"] == "amplitude"


def test_adapter_stage1_script_avoids_standins():
    source = (ROOT / "scripts" / "run_adapter_stage1.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered
    config = load_config(ROOT / "configs" / "adapter.yaml")
    assert config["dish"]["pulse_mode"] == "amplitude"


def test_paper_comparisons_config_uses_things_eeg2_and_stays_local():
    config = load_config(ROOT / "configs" / "paper_comparisons.yaml")
    assert config["dataset"]["name"] == "things-eeg2"
    assert config["encoder"]["name"] == "dinov3"
    assert config["paper_comparisons"]["download"] is False
    assert config["paper_comparisons"]["launch_modal"] is False
    assert config["paper_comparisons"]["run_dish"] is True
    source = (ROOT / "scripts" / "run_paper_comparisons.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered


def test_modal_config_uses_a10_and_keeps_tokens_out():
    import yaml

    path = ROOT / "configs" / "modal.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["gpu"] == "A10"
    assert config["app_name"] == "dish"
    source = (ROOT / "scripts" / "modal_app.py").read_text(encoding="utf-8")
    lowered = source.lower()
    assert "mnist" not in lowered
    assert "load_digits" not in lowered
    wrapper = (ROOT / "scripts" / "run_modal.py").read_text(encoding="utf-8")
    assert "MODAL_TOKEN_SECRET" in wrapper
    assert "round1_timeout_s" in path.read_text(encoding="utf-8")
    assert "def run_round1()" in source
    assert "round1" in wrapper
