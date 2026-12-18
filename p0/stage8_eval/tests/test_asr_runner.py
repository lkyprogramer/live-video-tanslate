"""Tests for T4: same-span ASR runner failure retention, collar accounting, and CLI guards."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from subtitle_service.quality_types import ASRHypothesis, AudioSpan, TokenSpan


def test_asr_runner_retains_empty_and_accounts_collar(tmp_path):
    from p0.stage8_eval.bench_asr import run_asr_units

    class StubAsr:
        def transcribe(self, pcm_f32, span: AudioSpan, options: dict) -> ASRHypothesis:
            if span.target_start == 32000:
                return ASRHypothesis(span, "", "stub-asr", "v1", [], {"total_ms": 12.0}, [])
            return ASRHypothesis(
                span,
                "はい。",
                "stub-asr",
                "v1",
                [TokenSpan(1, "はい。", span.target_start, span.target_end, "aligned")],
                {"total_ms": 20.0},
                [],
            )

    pcm = np.zeros(64000, dtype=np.float32)
    units = [
        {"unit_id": "u1", "start_sample": 0, "end_sample": 16000, "reference_ja": "はい。"},
        {"unit_id": "u2", "start_sample": 32000, "end_sample": 48000, "reference_ja": "うん。"},
    ]
    res = run_asr_units(StubAsr(), pcm, units, left_context_s=0.0, right_collar_ms=160)
    assert len(res["rows"]) == 2
    assert res["summary"]["empty_count"] == 1
    assert res["summary"]["empty_unit_count"] == 1
    assert res["summary"]["extra_collar_delay_ms"] == 160.0
    assert res["summary"]["cer_v2"]["N"] == 4  # both "はい" and "うん" kept!


def test_asr_runner_reports_per_unit_and_concat_cer_separately():
    from p0.stage8_eval.bench_asr import run_asr_units

    class SplitAsr:
        def transcribe(self, pcm_f32, span: AudioSpan, options: dict) -> ASRHypothesis:
            txt = "猫犬" if span.target_start == 0 else ""
            return ASRHypothesis(span, txt, "stub-asr", "v1", [], {"total_ms": 15.0}, [])

    pcm = np.zeros(64000, dtype=np.float32)
    units = [
        {"unit_id": "u1", "start_sample": 0, "end_sample": 16000, "reference_ja": "猫"},
        {"unit_id": "u2", "start_sample": 32000, "end_sample": 48000, "reference_ja": "犬"},
    ]
    res = run_asr_units(SplitAsr(), pcm, units)
    assert res["summary"]["cer_v2_concat"]["cer"] == 0.0
    assert res["summary"]["cer_v2_per_unit"]["cer"] == 1.0
    assert res["summary"]["empty_unit_count"] == 1


def test_asr_runner_separates_ane_error_from_ok_latency():
    from p0.stage8_eval.bench_asr import run_asr_units

    class ErrAsr:
        def transcribe(self, pcm_f32, span: AudioSpan, options: dict) -> ASRHypothesis:
            if span.target_start == 0:
                return ASRHypothesis(span, "", "stub-asr", "v1", [], {"total_ms": 1.0}, ["ane_error_2"])
            tot = 50.0 if span.target_start == 16000 else 60.0
            return ASRHypothesis(span, "はい。", "stub-asr", "v1", [], {"total_ms": tot}, [])

    pcm = np.zeros(64000, dtype=np.float32)
    units = [
        {"unit_id": "u1", "start_sample": 0, "end_sample": 16000, "reference_ja": "はい。"},
        {"unit_id": "u2", "start_sample": 16000, "end_sample": 32000, "reference_ja": "はい。"},
        {"unit_id": "u3", "start_sample": 32000, "end_sample": 48000, "reference_ja": "はい。"},
    ]
    res = run_asr_units(ErrAsr(), pcm, units)
    assert res["summary"]["failed_unit_count"] == 1
    assert res["summary"]["error_flags_count"] == {"ane_error_2": 1}
    assert res["summary"]["latency_ok_p50_ms"] == 50.0
    assert res["summary"]["latency_ok_p95_ms"] == 60.0


def test_p1b_scene_grouping_unique_assignment_and_overlap_detector():
    from p0.stage8_eval.run_p1b_vad_2x2 import (
        assign_segments_to_scenes,
        detect_unprotected_overlaps,
        group_contiguous_scenes,
    )

    cues = [
        {"cue_idx": 1, "start_s": 1.0, "end_s": 2.0, "clean_text": "あ"},
        {"cue_idx": 2, "start_s": 2.5, "end_s": 3.5, "clean_text": "い"},
        {"cue_idx": 3, "start_s": 6.0, "end_s": 7.0, "clean_text": "う"},
    ]
    scenes = group_contiguous_scenes(cues, gap_s=2.0)
    assert len(scenes) == 2
    assert scenes[0]["reference_ja"] == "あい"
    assert scenes[1]["reference_ja"] == "う"

    segs = [
        {"start_sample": 16000, "end_sample": 56000, "text_ja": "あい"},
        {"start_sample": 96000, "end_sample": 112000, "text_ja": "う"},
        {"start_sample": 200000, "end_sample": 216000, "text_ja": "孤立"},
    ]
    by_sc, orphans = assign_segments_to_scenes(segs, scenes, margin_s=0.5)
    assert len(by_sc["sc-001"]) == 1
    assert len(by_sc["sc-002"]) == 1
    assert len(orphans) == 1 and orphans[0]["text_ja"] == "孤立"

    overlaps = detect_unprotected_overlaps([
        {"start_sample": 0, "end_sample": 40000, "dedup_before_sample": 0, "cut_reason": "energy_valley"},
        {"start_sample": 34400, "end_sample": 64000, "dedup_before_sample": 40000, "cut_reason": "vad_tail"},
        {"start_sample": 50000, "end_sample": 80000, "dedup_before_sample": 0, "cut_reason": "vad_natural"},
    ])
    assert len(overlaps) == 1
    assert overlaps[0]["chunk_idx"] == 2
    assert overlaps[0]["prev_end_sample"] == 64000
    assert overlaps[0]["cut_reason"] == "vad_natural"


def test_asr_cli_rejects_manifest_mismatch(tmp_path):
    manifest_p = tmp_path / "m.json"
    manifest_p.write_text(
        json.dumps({"arm": {"arm_id": "asr-b0"}, "execution": {"output_dir": str(tmp_path / "o")}}),
        encoding="utf-8",
    )
    wt_root = Path(__file__).resolve().parents[3]
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "p0.stage8_eval.bench_asr",
            "--manifest",
            str(manifest_p),
            "--arm",
            "wrong",
            "--out",
            str(tmp_path / "o"),
        ],
        cwd=wt_root,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2


def test_asr_runner_rejects_missing_nan_and_negative_timings_and_cli_requires_flag(tmp_path):
    from p0.stage8_eval.bench_asr import run_asr_units

    class FlakyTimingAsr:
        def transcribe(self, pcm_f32, span: AudioSpan, options: dict) -> ASRHypothesis:
            if span.target_start == 0:
                return ASRHypothesis(span, "はい。", "stub-asr", "v1", [], {}, [])
            if span.target_start == 16000:
                return ASRHypothesis(span, "うん。", "stub-asr", "v1", [], {"total_ms": float("nan")}, [])
            if span.target_start == 32000:
                return ASRHypothesis(span, "", "stub-asr", "v1", [], {"total_ms": 10.0}, ["timeout"])
            return ASRHypothesis(span, "了解。", "stub-asr", "v1", [], {"total_ms": 25.0}, [])

    pcm = np.zeros(64000, dtype=np.float32)
    units = [
        {"unit_id": "u1", "start_sample": 0, "end_sample": 16000, "reference_ja": "はい。"},
        {"unit_id": "u2", "start_sample": 16000, "end_sample": 32000, "reference_ja": "うん。"},
        {"unit_id": "u3", "start_sample": 32000, "end_sample": 48000, "reference_ja": "えっ。"},
        {"unit_id": "u4", "start_sample": 48000, "end_sample": 64000, "reference_ja": "了解。"},
    ]
    res = run_asr_units(FlakyTimingAsr(), pcm, units)
    assert res["summary"]["missing_timing_count"] == 2
    assert res["summary"]["latency_complete"] is False
    assert res["summary"]["latency_p50_ms"] is None
    assert res["summary"]["latency_p95_ms"] is None
    assert res["summary"]["failed_unit_count"] == 3
    assert res["summary"]["error_flags_count"]["timing_missing"] == 2
    assert res["summary"]["error_flags_count"]["timeout"] == 1
    assert res["summary"]["latency_ok_p50_ms"] == 25.0
    assert res["summary"]["cer_v2"]["N"] == 8  # full denominator preserved
    assert res["rows"][0]["total_ms"] is None
    assert res["rows"][1]["total_ms"] is None

    # bench_asr CLI must reject bare invocation without --validate-only even when manifest matches
    manifest_p = tmp_path / "m_ok.json"
    out_dir = tmp_path / "o_ok"
    manifest_p.write_text(
        json.dumps({"arm": {"arm_id": "asr-b0"}, "execution": {"output_dir": str(out_dir)}}),
        encoding="utf-8",
    )
    wt_root = Path(__file__).resolve().parents[3]
    proc_no_flag = subprocess.run(
        [
            sys.executable,
            "-m",
            "p0.stage8_eval.bench_asr",
            "--manifest",
            str(manifest_p),
            "--arm",
            "asr-b0",
            "--out",
            str(out_dir),
        ],
        cwd=wt_root,
        capture_output=True,
        text=True,
    )
    assert proc_no_flag.returncode == 2
    proc_with_flag = subprocess.run(
        [
            sys.executable,
            "-m",
            "p0.stage8_eval.bench_asr",
            "--manifest",
            str(manifest_p),
            "--arm",
            "asr-b0",
            "--out",
            str(out_dir),
            "--validate-only",
        ],
        cwd=wt_root,
        capture_output=True,
        text=True,
    )
    assert proc_with_flag.returncode == 0


def test_b4b_diag_parity_nbest_and_beam_helpers():
    from p0.stage8_eval.run_b4b_asr_diag import (
        select_parity_cohort,
        summarize_beam_comparison,
        summarize_nbest,
        summarize_parity,
    )

    rows = [
        {"unit_id": "u0", "target_start": 300, "reference_ja": "あ", "hyp_ja": "あ", "S": 0, "D": 0, "I": 0, "N": 1, "cer_v2": 0.0},
        {"unit_id": "u1", "target_start": 100, "reference_ja": "あいう", "hyp_ja": "あえう", "S": 1, "D": 0, "I": 0, "N": 3, "cer_v2": 0.333},
        {"unit_id": "u2", "target_start": 200, "reference_ja": "かきくけ", "hyp_ja": "かきくけ", "S": 0, "D": 0, "I": 0, "N": 4, "cer_v2": 0.0},
        {"unit_id": "u3", "target_start": 50, "reference_ja": "さし", "hyp_ja": "", "S": 0, "D": 2, "I": 0, "N": 2, "cer_v2": 1.0},
    ]
    cohort = select_parity_cohort(rows, n_hard=1, n_ctrl=1)
    # Hardest unit is u3 (2 edits), largest zero-error ctrl is u2 (N=4); output sorted by target_start.
    assert [r["unit_id"] for r in cohort] == ["u3", "u2"]

    ref_rows = [
        {"unit_id": "a", "reference_ja": "あいう", "hyp_ja": "あいう", "S": 0, "D": 0, "I": 0, "N": 3},
        {"unit_id": "b", "reference_ja": "かき", "hyp_ja": "か", "S": 0, "D": 1, "I": 0, "N": 2},
    ]
    cand_rows = [
        {"unit_id": "a", "reference_ja": "あいう", "hyp_ja": "あえう", "S": 1, "D": 0, "I": 0, "N": 3},
        {"unit_id": "b", "reference_ja": "かき", "hyp_ja": "かき", "S": 0, "D": 0, "I": 0, "N": 2},
    ]
    parity = summarize_parity(ref_rows, cand_rows)
    assert parity["units"] == 2
    assert parity["exact_text_match"] == 0
    assert parity["better_units"] == 1
    assert parity["worse_units"] == 1
    assert parity["ref_ok_cand_err"] == 1
    assert parity["cand_ok_ref_err"] == 1
    assert parity["net_edit_delta"] == 0

    nbest_summary = summarize_nbest([
        {
            "unit_id": "n0",
            "reference_ja": "あいう",
            "hyp_ja": "あえう",
            "S": 1,
            "D": 0,
            "I": 0,
            "N": 3,
            "nbest": [
                {"rank": 1, "norm_score": -0.2, "text": "あえう"},
                {"rank": 2, "norm_score": -0.5, "text": "あいう"},
            ],
        },
        {
            "unit_id": "n1_empty",
            "reference_ja": "か",
            "hyp_ja": "",
            "S": 0,
            "D": 1,
            "I": 0,
            "N": 1,
            "nbest": [],
        },
    ])
    assert nbest_summary["units"] == 2
    assert nbest_summary["N"] == 4
    assert nbest_summary["top1_dist"] == 2
    assert nbest_summary["oracle_top4_dist"] == 1
    assert nbest_summary["edit_reduction"] == 1
    assert nbest_summary["recoverable_err_units"] == 1
    assert nbest_summary["exact_zero_err_recoverable_units"] == 1
    assert abs(nbest_summary["mean_top1_top2_norm_margin"] - 0.3) < 1e-6

    base = [
        {
            "unit_id": "x0",
            "reference_ja": "あ",
            "hyp_ja": "あ",
            "S": 0,
            "D": 0,
            "I": 0,
            "N": 1,
            "beam_triggered": False,
            "token_frames": [10],
            "timing": {"decode_ms": 2.0, "total_ms": 10.0},
        },
        {
            "unit_id": "x1",
            "reference_ja": "かき",
            "hyp_ja": "か",
            "S": 0,
            "D": 1,
            "I": 0,
            "N": 2,
            "beam_triggered": True,
            "token_frames": [12],
            "timing": {"decode_ms": 20.0, "total_ms": 30.0},
        },
    ]
    exp = [
        {
            "unit_id": "x0",
            "reference_ja": "あ",
            "hyp_ja": "あ",
            "S": 0,
            "D": 0,
            "I": 0,
            "N": 1,
            "beam_triggered": False,
            "token_frames": [11],
            "timing": {"decode_ms": 2.5, "total_ms": 11.0},
        },
        {
            "unit_id": "x1",
            "reference_ja": "かき",
            "hyp_ja": "かき",
            "S": 0,
            "D": 0,
            "I": 0,
            "N": 2,
            "beam_triggered": True,
            "token_frames": [12, 15],
            "timing": {"decode_ms": 24.0, "total_ms": 34.0},
        },
    ]
    all_cmp = summarize_beam_comparison(base, exp, triggered_only=False)
    trig_cmp = summarize_beam_comparison(base, exp, triggered_only=True)
    assert all_cmp["units"] == 2
    assert all_cmp["base"]["failed_units"] == 0
    assert all_cmp["base"]["empty_units"] == 0
    assert all_cmp["changed_text_units"] == 1
    assert all_cmp["same_text_diff_frames_units"] == 1
    assert trig_cmp["units"] == 1
    assert trig_cmp["better_units"] == 1
    assert trig_cmp["net_edit_delta"] == -1

    import pytest

    with pytest.raises(ValueError, match="missing unit_id"):
        summarize_parity(ref_rows, [cand_rows[0], {**cand_rows[1], "unit_id": "mismatch"}])
    with pytest.raises(ValueError, match="missing unit_id"):
        summarize_beam_comparison(base, [exp[0], {**exp[1], "unit_id": "mismatch"}])


def test_asr_runner_bgm_flag_retains_full_denominator():
    from p0.stage8_eval.bench_asr import run_asr_units
    from p0.stage8_eval.run_round1_nemotron import _summarize_layers

    class BgmAsr:
        def transcribe(self, pcm_f32, span: AudioSpan, options: dict) -> ASRHypothesis:
            if span.target_start == 0:
                return ASRHypothesis(span, "", "nemo-baseline", "hybrid-pad500", [], {"total_ms": 14.0}, ["bgm_low_speech_prob"])
            return ASRHypothesis(span, "はい。", "nemo-baseline", "hybrid-pad500", [], {"total_ms": 22.0}, [])

    pcm = np.zeros(64000, dtype=np.float32)
    units = [
        {"unit_id": "u1", "start_sample": 0, "end_sample": 32000, "reference_ja": "うん。"},
        {"unit_id": "u2", "start_sample": 32000, "end_sample": 64000, "reference_ja": "はい。"},
    ]
    res = run_asr_units(BgmAsr(), pcm, units)
    assert res["summary"]["failed_unit_count"] == 0
    assert res["summary"]["empty_unit_count"] == 1
    assert res["summary"]["error_flags_count"] == {"bgm_low_speech_prob": 1}
    assert res["summary"]["cer_v2_per_unit"]["D"] == 2
    layers = _summarize_layers(res["rows"])
    assert layers["valid_only"]["n"] == 1
    assert layers["delivered"]["n"] == 2
    assert layers["delivered"]["cer_v2_counts"]["D"] == 2


def test_nemo_ane_adapter_blocks_when_bgm_gate_vad_missing(tmp_path, monkeypatch):
    import pytest
    from p0.stage8_eval import model_adapters

    closed = []

    class DummyBridge:
        def __init__(self, *_a, **_kw):
            pass

        def close(self):
            closed.append(True)

    monkeypatch.setattr(model_adapters, "NeMoAneBridge", DummyBridge)
    with pytest.raises(RuntimeError, match="BLOCKED: silero_vad.onnx missing"):
        model_adapters.NeMoAneASRAdapter(
            tmp_path / "ane",
            tmp_path / "m.gguf",
            vad_path=tmp_path / "missing_silero.onnx",
            enable_bgm_gate=True,
        )
    assert closed == [True]


