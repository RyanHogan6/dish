from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.osf_preprocessed import SUBJECT_ZIP, discover_subject_archives
from src.round1 import (
    assert_eeg_shapes,
    beats_both_on_raw_r,
    gate_count_needed,
    paired_win_fraction,
    spearman_brown,
)


def test_subject_zip_regex_ignores_other_names():
    assert SUBJECT_ZIP.match("sub-01.zip")
    assert SUBJECT_ZIP.match("sub-09.zip")
    assert SUBJECT_ZIP.match("sub-01__63_channels.zip") is None
    assert SUBJECT_ZIP.match("notes-sub-01.zip") is None


def test_shape_assertion_rejects_short_axes():
    train = np.zeros((16540, 4, 17, 100), dtype=np.float32)
    test = np.zeros((200, 80, 17, 100), dtype=np.float32)
    ok = assert_eeg_shapes(train, test, [16540, 4, 17, 100], [200, 80, 17, 100])
    assert ok["ok"] is True
    short = np.zeros((200, 40, 17, 100), dtype=np.float32)
    bad = assert_eeg_shapes(train, short, [16540, 4, 17, 100], [200, 80, 17, 100])
    assert bad["ok"] is False


def test_spearman_brown_and_paired_majority():
    assert abs(spearman_brown(0.5) - (2 * 0.5 / 1.5)) < 1e-12
    dino = [
        {"wiring_seed": 0, "noise_seed": 11, "eeg_r": 0.3},
        {"wiring_seed": 0, "noise_seed": 22, "eeg_r": 0.2},
        {"wiring_seed": 1, "noise_seed": 11, "eeg_r": 0.4},
    ]
    other = [
        {"wiring_seed": 0, "noise_seed": 11, "eeg_r": 0.1},
        {"wiring_seed": 0, "noise_seed": 22, "eeg_r": 0.25},
        {"wiring_seed": 1, "noise_seed": 11, "eeg_r": 0.2},
    ]
    result = paired_win_fraction(dino, other)
    assert result["wins"] == 2
    assert result["majority"] is True


def test_gate_count_scales_when_a_subject_is_excluded():
    assert gate_count_needed(10) == 7
    assert gate_count_needed(9) == 7
    assert gate_count_needed(8) == 6


def test_gate_1a_uses_raw_eeg_r_against_both_opponents():
    assert beats_both_on_raw_r(0.49, 0.17, 0.15) is True
    assert beats_both_on_raw_r(0.49, 0.50, 0.15) is False
    assert beats_both_on_raw_r(0.49, 0.17, 0.49) is False
    source = (ROOT / "scripts" / "run_round1_subjects.py").read_text(encoding="utf-8")
    assert "full-setting raw EEG r" in source
    assert "paired full-setting dish runs" not in source
    assert 'average_scores["full"]["dino"]["no_dish_eeg_r"]' in source
    assert 'average_scores["full"]["dino"]["dish_eeg_r"]' not in source.split("wins_1a, details_1a")[1].split("wins_1b")[0]
    assert '"train_x": _flat(train_binned)' not in source
    assert "_flat_from_path(record[\"train_path\"])" in source
    assert 'stage_encoders = ("dino",) if args.stage == "sub01" else ENCODERS' in source


def test_modal_round1_reproduces_sub01_then_stops_after_gate1():
    modal_source = (ROOT / "scripts" / "modal_app.py").read_text(encoding="utf-8")
    wrapper = (ROOT / "scripts" / "run_modal.py").read_text(encoding="utf-8")
    assert "def run_round1()" in modal_source
    assert '_run_round1_stage("sub01")' in modal_source
    assert '_run_round1_stage("full")' in modal_source
    assert "reproduction did not pass" in modal_source
    assert "Round 2 was not started" in modal_source
    round1_fn = modal_source.split("def run_round1()")[1].split("def upload_local_data")[0]
    assert "run_round2" not in round1_fn
    assert '"round1"' in wrapper
    assert '"round1_upload"' in wrapper
    upload_fn = modal_source.split("def upload_round1_data()")[1].split("def download_results")[0]
    assert "training_images.zip" not in upload_fn
    assert "sub-01.zip" not in upload_fn
    assert "results/round1/spikes" not in upload_fn
    assert 'results / "round1"' not in upload_fn


def test_discover_fails_loudly_when_a_subject_is_missing(monkeypatch):
    def fake_list(_url):
        return [
            {
                "name": "sub-01.zip",
                "size": 10,
                "osf_id": "abc",
                "download_url": "https://example.test/sub-01.zip",
            }
        ]

    monkeypatch.setattr("src.data.osf_preprocessed.list_component_files", fake_list)
    try:
        discover_subject_archives(["sub-01", "sub-02"])
    except FileNotFoundError as exc:
        assert "sub-02" in str(exc)
    else:
        raise AssertionError("expected missing subject to fail")
