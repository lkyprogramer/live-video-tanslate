"""Tests for Stage 8 T7 acceptance gate evaluator."""

from __future__ import annotations

import json
from pathlib import Path

from p0.stage8_eval.acceptance import evaluate_gates

THRESHOLDS = json.loads(
    (
        Path(__file__).resolve().parents[3]
        / "docs/live_video_translate_stage8_plan_20261126/templates/thresholds.proposed.json"
    ).read_text(encoding="utf-8")
)


def _passing_report() -> dict:
    return {
        "thresholds_sha256": "th123",
        "roles": {
            "subtitles_off": {
                "manifest_present": True,
                "media_sha256": "m1",
                "thresholds_sha256": "th123",
                "duration_s": 120.0,
                "current_time_s": 120.0,
                "total_frames": 3600,
                "drop_rate_pct": 4.0,
            },
            "deployed": {
                "manifest_present": True,
                "media_sha256": "m1",
                "thresholds_sha256": "th123",
                "duration_s": 120.0,
                "current_time_s": 120.0,
                "total_frames": 3600,
                "dom_events": {"total": 20, "streaming": 10, "final": 10},
                "availability": {"final_visible_rate": 0.99, "first_useful_rate": 0.96, "final_by_2000ms_rate": 0.97},
                "dom_latency": {"unit_end_to_final_dom_p95_ms": 900.0},
            },
            "candidate": {
                "manifest_present": True,
                "media_sha256": "m1",
                "thresholds_sha256": "th123",
                "duration_s": 120.0,
                "current_time_s": 120.0,
                "total_frames": 3600,
                "swap_growth_mib": 0.0,
                "resource_abort": False,
                "lifecycle": {
                    "new_disconnects": 0,
                    "new_overloads": 0,
                    "old_epoch_commits": 0,
                    "silent_final_drops": 0,
                    "out_of_order_final_accepts": 0,
                },
                "dom_events": {"total": 20, "streaming": 8, "final": 12},
                "availability": {"final_visible_rate": 0.99, "first_useful_rate": 0.97, "final_by_2000ms_rate": 0.97},
                "dom_latency": {"unit_end_to_final_dom_p95_ms": 920.0},
            },
        },
        "comparison": {"drop_rate_delta_vs_subtitles_off_pp": 0.4},
        "holdout": {
            "reuse_count": 1,
            "critical_error_relative_reduction": 0.30,
            "paired_bootstrap": {"n": 12, "mean": 0.30, "ci95_low": 0.05, "ci95_high": 0.55},
        },
        "human_review": {
            "verified": True,
            "protected_new_e4": 0,
            "protected_key_info_regressions": 0,
        },
    }


def test_passing_report_gets_pass():
    out = evaluate_gates(_passing_report(), THRESHOLDS)
    assert out["verdict"] == "PASS"
    assert out["stability_verdict"] == "PASS"


def test_short_playback_requires_all_real_inputs_and_fixed_denominator():
    def _mk() -> dict:
        r = _passing_report()
        r["expected_eligible_units"] = 26
        r["holdout"] = None
        for role, run in r["roles"].items():
            run.update(playback_media_sha256="same-remux", media_start_s=0, duration_actual_s=120.02, ended=True,
                       page_visible=True, drain_outcome="socket_closed", swap_growth_mib=0.0, resource_abort=False)
            if role != "subtitles_off":
                run["structural_dom"] = {
                    "status": "MEASURED", "structural_visible_n": 22, "eligible_n": 26,
                    "all_unit_audio_spans_captured": True,
                }
                run["lifecycle"] = dict(
                    r["roles"]["candidate"]["lifecycle"], drain_finished=True,
                    duplicate_cue_terminals=0, protocol_decode_errors=0, backend_errors=0,
                )
        return r

    rep = _mk()
    out = evaluate_gates(rep, THRESHOLDS)
    assert out["short_playback_acceptance"]["status"] == "PASS"
    assert out["verdict"] == "BLOCKED"

    # Missing resource telemetry on deployed must block short_playback_acceptance
    rep_missing_res = _mk()
    rep_missing_res["roles"]["deployed"]["swap_growth_mib"] = None
    out_missing_res = evaluate_gates(rep_missing_res, THRESHOLDS)
    assert out_missing_res["short_playback_acceptance"]["status"] == "BLOCKED"
    assert "MISSING_RESOURCE_TELEMETRY_DEPLOYED" in out_missing_res["short_playback_acceptance"]["reasons"]

    # Resource abort or swap breach on subtitles_off must FAIL short_playback_acceptance
    rep_sub_abort = _mk()
    rep_sub_abort["roles"]["subtitles_off"]["resource_abort"] = True
    out_sub_abort = evaluate_gates(rep_sub_abort, THRESHOLDS)
    assert out_sub_abort["short_playback_acceptance"]["status"] == "FAIL"
    assert "RESOURCE_LIMIT_EXCEEDED_SUBTITLES_OFF" in out_sub_abort["short_playback_acceptance"]["reasons"]

    rep_sub_swap = _mk()
    rep_sub_swap["roles"]["subtitles_off"]["swap_growth_mib"] = 300.0
    out_sub_swap = evaluate_gates(rep_sub_swap, THRESHOLDS)
    assert out_sub_swap["short_playback_acceptance"]["status"] == "FAIL"
    assert "RESOURCE_LIMIT_EXCEEDED_SUBTITLES_OFF" in out_sub_swap["short_playback_acceptance"]["reasons"]

    rep["roles"]["candidate"]["structural_dom"]["eligible_n"] = 25
    out = evaluate_gates(rep, THRESHOLDS)
    assert out["short_playback_acceptance"]["status"] == "BLOCKED"

    rep["roles"]["candidate"]["lifecycle"]["drain_finished"] = False
    out = evaluate_gates(rep, THRESHOLDS)
    assert out["short_playback_acceptance"]["status"] == "FAIL"
    assert "WEBSOCKET_DRAIN_FAILED_CANDIDATE" in out["short_playback_acceptance"]["reasons"]

    rep["roles"]["subtitles_off"]["playback_media_sha256"] = "different-remux"
    out = evaluate_gates(rep, THRESHOLDS)
    assert out["short_playback_acceptance"]["status"] == "FAIL"


def test_missing_latency_is_infinite():
    rep = _passing_report()
    rep["roles"]["candidate"]["dom_latency"]["unit_end_to_final_dom_p95_ms"] = None
    out = evaluate_gates(rep, THRESHOLDS)
    assert out["verdict"] == "FAIL"
    assert out["gates"]["g2_availability_and_latency"]["status"] == "FAIL"


def test_no_baseline_cherry_pick():
    rep = _passing_report()
    del rep["roles"]["deployed"]
    rep["roles"]["corrected"] = dict(rep["roles"]["candidate"])
    out = evaluate_gates(rep, THRESHOLDS)
    assert out["verdict"] != "PASS"
    assert out["gates"]["g0_identity_and_dom"]["status"] == "BLOCKED"


def test_holdout_used_once():
    rep = _passing_report()
    rep["holdout"]["reuse_count"] = 2
    out = evaluate_gates(rep, THRESHOLDS)
    assert out["verdict"] == "FAIL"
    assert out["gates"]["g4_quality_and_review"]["status"] == "FAIL"


def test_candidate_resource_abort_is_fail_not_blocked():
    rep = _passing_report()
    rep["roles"]["candidate"]["resource_abort"] = True
    out = evaluate_gates(rep, THRESHOLDS)
    assert out["verdict"] == "FAIL"
    assert out["gates"]["g3_resources"]["status"] == "FAIL"


def test_missing_human_review_or_holdout_or_dom_cannot_pass():
    rep_no_review = _passing_report()
    rep_no_review["human_review"] = None
    out1 = evaluate_gates(rep_no_review, THRESHOLDS)
    assert out1["verdict"] == "INCONCLUSIVE"
    assert "QUALITY_REVIEW_MISSING" in out1["gates"]["g4_quality_and_review"]["reasons"]

    rep_no_holdout = _passing_report()
    rep_no_holdout["holdout"] = None
    out2 = evaluate_gates(rep_no_holdout, THRESHOLDS)
    assert out2["verdict"] == "BLOCKED"

    rep_no_dom = _passing_report()
    rep_no_dom["roles"]["candidate"]["dom_events"] = {"total": 0, "streaming": 0, "final": 0}
    out3 = evaluate_gates(rep_no_dom, THRESHOLDS)
    assert out3["verdict"] != "PASS"
    assert out3["gates"]["g0_identity_and_dom"]["status"] == "BLOCKED"


def test_swap_or_protected_e4_fails_gate():
    rep_swap = _passing_report()
    rep_swap["roles"]["candidate"]["swap_growth_mib"] = 300.0
    assert evaluate_gates(rep_swap, THRESHOLDS)["verdict"] == "FAIL"

    rep_e4 = _passing_report()
    rep_e4["human_review"]["protected_new_e4"] = 1
    assert evaluate_gates(rep_e4, THRESHOLDS)["verdict"] == "FAIL"


def test_all_timeouts_filtered_cannot_pass():
    rep = _passing_report()
    rep["roles"]["candidate"]["dropped_timeouts"] = 2
    out = evaluate_gates(rep, THRESHOLDS)
    assert out["verdict"] == "FAIL"
    assert out["gates"]["g0_identity_and_dom"]["status"] == "FAIL"


def test_v1_v2_missing_telemetry_zero_frames_short_playback_and_empty_holdout_cannot_pass():
    # Reproduces GPT audit counterexample: missing lifecycle/swap/abort/manifest, 0.25s/120s, total_frames=0, streaming-only DOM
    counter = {
        "thresholds_sha256": "th123",
        "roles": {
            "subtitles_off": {
                "manifest_present": False,
                "duration_s": 120.0,
                "current_time_s": 120.0,
                "total_frames": 0,
                "drop_rate_pct": None,
            },
            "deployed": {
                "manifest_present": False,
                "duration_s": 120.0,
                "current_time_s": 0.25,
                "total_frames": 0,
                "dom_events": {"total": 1, "streaming": 1, "final": 0},
            },
            "candidate": {
                "manifest_present": False,
                "duration_s": 120.0,
                "current_time_s": 0.25,
                "total_frames": 0,
                "swap_growth_mib": None,
                "resource_abort": None,
                "lifecycle": None,
                "dom_events": {"total": 1, "streaming": 1, "final": 0},
            },
        },
        "comparison": {},
        "holdout": {"reuse_count": 1, "critical_error_relative_reduction": 0.5, "paired_bootstrap": {"n": 0, "ci95_low": 0.2}},
        "human_review": {"verified": True, "protected_new_e4": 0, "protected_key_info_regressions": 0},
    }
    out = evaluate_gates(counter, THRESHOLDS)
    assert out["stability_verdict"] == "BLOCKED"
    assert out["verdict"] == "BLOCKED"
    assert out["gates"]["g0_identity_and_dom"]["status"] == "BLOCKED"
    assert out["gates"]["g1_lifecycle"]["status"] == "BLOCKED"
    assert out["gates"]["g3_resources"]["status"] == "BLOCKED"
    assert out["gates"]["g4_quality_and_review"]["status"] == "BLOCKED"


def test_v1_omitted_manifest_duration_frames_and_protected_review_fields_cannot_pass():
    # Omitted manifest_present / None duration_s / None total_frames must BLOCK G0 & G3
    rep = _passing_report()
    del rep["roles"]["candidate"]["manifest_present"]
    assert evaluate_gates(rep, THRESHOLDS)["gates"]["g0_identity_and_dom"]["status"] == "BLOCKED"

    rep2 = _passing_report()
    rep2["roles"]["candidate"]["duration_s"] = None
    assert evaluate_gates(rep2, THRESHOLDS)["gates"]["g0_identity_and_dom"]["status"] == "BLOCKED"

    rep3 = _passing_report()
    rep3["roles"]["candidate"]["total_frames"] = None
    out3 = evaluate_gates(rep3, THRESHOLDS)
    assert out3["gates"]["g0_identity_and_dom"]["status"] == "BLOCKED"
    assert out3["gates"]["g3_resources"]["status"] == "BLOCKED"

    rep4 = _passing_report()
    del rep4["roles"]["subtitles_off"]["media_sha256"]
    assert evaluate_gates(rep4, THRESHOLDS)["gates"]["g0_identity_and_dom"]["status"] == "BLOCKED"

    # Missing protected fields inside human_review={verified: True} must NOT default to 0 PASS
    rep5 = _passing_report()
    rep5["human_review"] = {"verified": True}
    out5 = evaluate_gates(rep5, THRESHOLDS)
    assert out5["verdict"] == "INCONCLUSIVE"
    assert "PROTECTED_REVIEW_FIELDS_MISSING" in out5["gates"]["g4_quality_and_review"]["reasons"]
