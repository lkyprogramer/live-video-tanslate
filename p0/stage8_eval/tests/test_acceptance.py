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
                "dom_latency": {"unit_end_to_final_dom_p95_ms": 900.0, "utterance_first_useful_dom_p50_ms": 600, "utterance_first_useful_dom_p95_ms": 900},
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
                "dom_latency": {"unit_end_to_final_dom_p95_ms": 920.0, "utterance_first_useful_dom_p50_ms": 470, "utterance_first_useful_dom_p95_ms": 700},
            },
        },
        "comparison": {"drop_rate_delta_vs_subtitles_off_pp": 0.4},
        "holdout": {
            "reuse_count": 1,
            "duration_minutes": 15, "programs_or_episodes": 1,
            "critical_error_relative_reduction": 0.30,
            "paired_bootstrap": {"n": 12, "mean": 0.30, "ci95_low": 0.05, "ci95_high": 0.55},
        },
        "human_review": {
            "verified": True,
            "protected_new_e4": 0,
            "protected_key_info_regressions": 0,
            "semantic_miss_increase": 0, "semantic_flip_increase": 0,
            "critical_error_increase": 0, "withdrawal_increase": 0,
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


def test_three_promotion_tiers_have_different_latency_and_quality_rules():
    rep = _passing_report()
    rep["holdout"]["critical_error_relative_reduction"] = 0
    rep["holdout"]["paired_bootstrap"]["ci95_low"] = 0
    assert evaluate_gates(rep, THRESHOLDS, promotion_tier="default_latency")["verdict"] == "PASS"
    assert evaluate_gates(rep, THRESHOLDS)["verdict"] == "INCONCLUSIVE"
    rep["roles"]["candidate"]["dom_latency"]["utterance_first_useful_dom_p50_ms"] = 481
    assert evaluate_gates(rep, THRESHOLDS, promotion_tier="default_latency")["verdict"] == "FAIL"
    rep["holdout"]["critical_error_relative_reduction"] = .3
    rep["holdout"]["paired_bootstrap"]["ci95_low"] = .05
    rep["roles"]["candidate"]["dom_latency"]["utterance_first_useful_dom_p95_ms"] = 1050
    assert evaluate_gates(rep, THRESHOLDS)["verdict"] == "FAIL"
    assert evaluate_gates(rep, THRESHOLDS, promotion_tier="opt_in_quality")["verdict"] == "PASS"
    del rep["roles"]["candidate"]["dom_latency"]["utterance_first_useful_dom_p95_ms"]
    assert evaluate_gates(rep, THRESHOLDS, promotion_tier="opt_in_quality")["verdict"] == "BLOCKED"


def test_tiered_first_useful_and_review_edge_cases():
    # 1. default_latency fails when p95 misses 20% reduction even if p50 passes
    rep = _passing_report()
    rep["roles"]["candidate"]["dom_latency"]["utterance_first_useful_dom_p50_ms"] = 470
    rep["roles"]["candidate"]["dom_latency"]["utterance_first_useful_dom_p95_ms"] = 721
    out = evaluate_gates(rep, THRESHOLDS, promotion_tier="default_latency")
    assert out["gates"]["g2_availability_and_latency"]["status"] == "FAIL"
    assert "FIRST_USEFUL_P95_IMPROVEMENT_BELOW_MIN" in out["gates"]["g2_availability_and_latency"]["reasons"]

    # 2. default_latency returns INCONCLUSIVE when baseline first_useful p50 or p95 is None or <= 0
    for key in ("utterance_first_useful_dom_p50_ms", "utterance_first_useful_dom_p95_ms"):
        for bad_val in (None, 0, -10):
            rep_b = _passing_report()
            rep_b["roles"]["deployed"]["dom_latency"][key] = bad_val
            out_b = evaluate_gates(rep_b, THRESHOLDS, promotion_tier="default_latency")
            assert out_b["gates"]["g2_availability_and_latency"]["status"] == "INCONCLUSIVE"
            assert "FIRST_USEFUL_BASELINE_NONFINITE_OR_NONPOSITIVE" in out_b["gates"]["g2_availability_and_latency"]["reasons"]

    # 3. Candidate explicit None for first_useful p50 or p95 fails across all promotion tiers
    for tier in ("default_quality", "default_latency", "opt_in_quality"):
        for key in ("utterance_first_useful_dom_p50_ms", "utterance_first_useful_dom_p95_ms"):
            rep_n = _passing_report()
            rep_n["roles"]["candidate"]["dom_latency"][key] = None
            out_n = evaluate_gates(rep_n, THRESHOLDS, promotion_tier=tier)
            assert out_n["gates"]["g2_availability_and_latency"]["status"] == "FAIL"
            assert "FIRST_USEFUL_DOM_TREATED_AS_INFINITE" in out_n["gates"]["g2_availability_and_latency"]["reasons"]

    # 4. opt_in_quality fails when candidate first_useful p95 exceeds baseline + 300
    rep_opt = _passing_report()
    rep_opt["roles"]["candidate"]["dom_latency"]["utterance_first_useful_dom_p95_ms"] = 1201
    out_opt = evaluate_gates(rep_opt, THRESHOLDS, promotion_tier="opt_in_quality")
    assert out_opt["gates"]["g2_availability_and_latency"]["status"] == "FAIL"
    assert "FIRST_USEFUL_P95_REGRESSION" in out_opt["gates"]["g2_availability_and_latency"]["reasons"]

    # 5. default_latency fails on critical_error_increase / withdrawal_increase > 0 and blocks when missing
    for field in ("critical_error_increase", "withdrawal_increase"):
        rep_inc = _passing_report()
        rep_inc["human_review"][field] = 1
        out_inc = evaluate_gates(rep_inc, THRESHOLDS, promotion_tier="default_latency")
        assert out_inc["gates"]["g4_quality_and_review"]["status"] == "FAIL"
        assert field.upper() in out_inc["gates"]["g4_quality_and_review"]["reasons"]

        rep_miss = _passing_report()
        del rep_miss["human_review"][field]
        out_miss = evaluate_gates(rep_miss, THRESHOLDS, promotion_tier="default_latency")
        assert out_miss["gates"]["g4_quality_and_review"]["status"] == "BLOCKED"
        assert "MISSING_QUALITY_REGRESSION_METRICS" in out_miss["gates"]["g4_quality_and_review"]["reasons"]


def test_single_cohort_success_does_not_pass_formal_release(tmp_path):
    from p0.stage8_eval.aggregate import evaluate_release

    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(THRESHOLDS))
    screening = evaluate_gates(_passing_report(), THRESHOLDS)
    assert screening["scope"] == "single_cohort_screening"
    assert screening["verdict"] == "PASS"
    release = evaluate_release(_passing_report(), path)
    assert release["scope"] == "formal_release"
    assert release["cohort_screening_verdict"] == "PASS"
    assert release["verdict"] == "BLOCKED"


def test_formal_release_recomputes_soak_and_binds_independent_cohorts(tmp_path, monkeypatch):
    from p0.stage8_eval.aggregate import _bundle_identity, evaluate_release
    from p0.stage8_eval.contracts import sha256_file, sha256_path_or_dir
    from p0.stage8_eval.asset_receipt import model_receipt
    from subtitle_service import local_pipeline
    from p0.stage8_eval.tests.test_soak_analysis import (
        THRESHOLDS_PATH, _write_arm, _interactive_events, _interactive_lifecycle, _fallback_model,
    )

    candidate = _write_arm(tmp_path / "candidate")
    off = _write_arm(tmp_path / "off", role="subtitles_off")
    inter = _write_arm(tmp_path / "interactive", soak_interactive_s=600, wall_seconds=601.5,
                       lifecycle=_interactive_lifecycle(), interactive_rows=_interactive_events())
    fallback = _write_arm(tmp_path / "fallback", duration_s=60, duration_actual_s=60.05, current_time=60.05,
                          total_frames=1800, dropped_frames=18, drop_per_seg=(18, 0, 0),
                          wall_seconds=61, model_rows=_fallback_model())
    profile = tmp_path / "source.toml"
    revision = "a" * 40
    profile.write_text(f'''schema_version = 1
default_profile_id = "m1-pro-nemo-hymt3"
cache_root = "../cache"
[server]
allowed_origin = "chrome-extension://<id>"
[profiles.m1-pro-nemo-hymt3]
type = "local_pipeline"
label = "fixture"
[profiles.m1-pro-nemo-hymt3.asr]
type = "speech_cpp_nemo"
device = "ane"
model_file = "nemo.gguf"
[profiles.m1-pro-nemo-hymt3.mt]
type = "hy_mt3_mlx"
model_revision = "{revision}"
''')
    for directory in (candidate, inter, fallback):
        forced = directory == fallback
        cache = directory / "cache"
        def asset(relative, data):
            path = cache / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return {"path": str(path), "sha256": sha256_file(path)}
        vad = asset("reazonspeech-assets/silero_vad.onnx", b"fixture-vad")
        monkeypatch.setattr(local_pipeline, "VAD_SHA", vad["sha256"])
        gguf = asset("speech-cpp/nemo.gguf", b"fixture-gguf")
        speech = asset("speech-cpp/libspeech.4.dylib", b"fixture-gpu-native")
        (cache / "speech-cpp/libspeech.dylib").symlink_to("libspeech.4.dylib")
        extension_id = ("a" if directory == candidate else "b" if directory == inter else "c") * 32
        effective_profile = directory / "profiles.toml"
        effective_profile.write_text(profile.read_text().replace("../cache", str(cache)).replace("<id>", extension_id))
        roles = {"asr_primary": "nemo-gpu-fallback" if forced else "nemo-baseline", "mt": "mt"}
        roles["asr_gpu_fallback"] = roles["asr_primary"]
        asr_assets = [gguf]
        natives = [speech]
        if forced:
            asr_assets.append(vad)
        else:
            natives.insert(0, asset("nemo-ane/libnemo_ane.dylib", b"fixture-ane-native"))
            for bucket in local_pipeline.NeMoAneBridge._ANE_BUCKETS:
                asset(f"nemo-ane/{bucket}/weights/weight.bin", bucket.encode())
                path = cache / "nemo-ane" / bucket
                asr_assets.append({"path": str(path), "sha256": sha256_path_or_dir(path)})
        mt_prefix = f"hub/models--Xylolabs--Hy-MT3-1.8B-MLX-8bit/snapshots/{revision}"
        weight = asset(f"{mt_prefix}/model.safetensors", b"fixture-mt")
        tokenizer = asset(f"{mt_prefix}/tokenizer.json", b"fixture-tokenizer")
        template = asset(f"{mt_prefix}/chat_template.jinja", b"fixture-template")
        asset(f"{mt_prefix}/config.json", b"fixture-config")
        manifest = directory / "manifest.json"
        data = json.loads(manifest.read_text())
        data.update(template_only=False, run_id=directory.name, actual_repo_sha="candidate-sha", patch_sha256="clean",
                    runtime={"lock_sha256": "runtime-lock"}, roles=roles,
                    bundle={"bundle_key": directory.name, "native_sha256": natives[0]["sha256"],
                            "extension_sha256": "source-extension", "observer_sha256": "observer",
                            "profile_sha256": sha256_file(profile), "profile_path": str(profile)},
                    models=[{"key": roles["asr_primary"], "revision": "gpu" if forced else "ane",
                             "backend": "speechcpp_metal_gpu" if forced else "native_coreml_and_speechcpp_metal",
                             "repository": "nemo", "tokenizer_sha256": gguf["sha256"], "artifacts": asr_assets},
                            {"key": "mt", "revision": revision, "repository": "Xylolabs/Hy-MT3-1.8B-MLX-8bit",
                             "artifacts": [weight], "tokenizer_sha256": tokenizer["sha256"],
                             "template_sha256": template["sha256"]}])
        data["arm"]["rendered_prompt_policy_sha256"] = "prompt"
        manifest.write_text(json.dumps(data))
        receipt = model_receipt(data, effective_profile, "m1-pro-nemo-hymt3")
        assert receipt["status"] == "VERIFIED", receipt.get("reason")
        receipt_path = directory / "model_asset_receipt.json"
        receipt_path.write_text(json.dumps(receipt))
        summary_path = directory / "chrome_run_summary.json"
        summary = json.loads(summary_path.read_text())
        summary.update(run_id=directory.name, extension_id=extension_id, extension_sha256="built-extension",
                       profile_id="m1-pro-nemo-hymt3", effective_profile_sha256=sha256_file(effective_profile),
                       native_artifacts=natives, model_asset_receipt_sha256=sha256_file(receipt_path),
                       model_asset_receipt_status=receipt["status"], engine_source=receipt["engine_source"],
                       runner_sha256="a" * 64)
        summary_path.write_text(json.dumps(summary))
        model_path = directory / "model.jsonl"
        model_rows = [json.loads(line) for line in model_path.read_text().splitlines()]
        actual_sessions = set()
        for row in model_rows:
            if row.get("stage") == "asr_end":
                row.setdefault("start_sample", 0)
                actual_sessions.add(row["session_id"])
        model_path.write_text("".join(json.dumps(row) + "\n" for row in model_rows))
        cdp_rows = []
        for sid in actual_sessions:
            cdp_rows.extend([
                {"stage": "ws_received", "type": "ready", "session_id": sid,
                 "profile_id": "m1-pro-nemo-hymt3", "epoch": 1},
                {"stage": "dom_visible", "kind": "preview", "session_id": sid, "epoch": 1, "seq": 1,
                 "text_zh": "预览", "t": 100},
                {"stage": "ws_received", "type": "caption", "session_id": sid, "epoch": 1, "seq": 1,
                 "text_zh": "内容", "t": 110},
                {"stage": "dom_update", "kind": "final", "session_id": sid, "epoch": 1, "seq": 1,
                 "text_zh": "内容", "t": 120},
            ])
        (directory / "cdp_diagnostics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in cdp_rows))
        summary["result"]["diag_counts"] = {"dom_visible": len(actual_sessions), "dom_update": len(actual_sessions),
                                            "dom_removed": 0, "ws_received": len(actual_sessions) * 2}
        summary_path.write_text(json.dumps(summary))
        # Mutating an actual selected weight while leaving the manifest unchanged must block.
        weight_path = Path(weight["path"])
        original_weight = weight_path.read_bytes()
        weight_path.write_bytes(b"changed-weight")
        assert model_receipt(data, effective_profile, "m1-pro-nemo-hymt3")["status"] == "BLOCKED"
        weight_path.write_bytes(original_weight)
    off_manifest_path = off / "manifest.json"
    off_manifest = json.loads(off_manifest_path.read_text())
    candidate_manifest = json.loads((candidate / "manifest.json").read_text())
    off_manifest.update(run_id=off.name, **{key: candidate_manifest[key] for key in
                        ("actual_repo_sha", "patch_sha256", "runtime", "bundle")}, models=[])
    off_manifest_path.write_text(json.dumps(off_manifest))
    off_summary_path = off / "chrome_run_summary.json"
    off_summary = json.loads(off_summary_path.read_text())
    off_summary.update(run_id=off.name, baseline_role="subtitles_off", control_mode="subtitles_off",
                       profile_id="m1-pro-nemo-hymt3", runner_sha256="a" * 64, engine_source=json.loads(
                       (candidate / "chrome_run_summary.json").read_text())["engine_source"])
    off_summary_path.write_text(json.dumps(off_summary))
    def identity_of(directory):
        return _bundle_identity(json.loads((directory / "manifest.json").read_text()),
                                json.loads((directory / "chrome_run_summary.json").read_text()), directory)
    identity = identity_of(candidate)
    assert identity is not None and identity == identity_of(inter)
    reports = []
    for split in ("holdout", "regression", "soak"):
        report = _passing_report()
        report["thresholds_sha256"] = sha256_file(THRESHOLDS_PATH)
        report["units_sha256"] = f"{split}-units"
        for role, run in report["roles"].items():
            run["thresholds_sha256"] = report["thresholds_sha256"]
            run["run_id"] = f"{split}-{role}"
            run["dataset_identity"] = {
                "split": split, "dataset_id": "program", "episode_id": split,
                "media_sha256": split + "-media", "pcm_sha256": split + "-pcm",
            }
            run["review"] = {"status": "MEASURED"}
            run["bundle_identity"] = identity if role == "candidate" else dict(identity, actual_repo_sha="deployed-sha")
            if split == "soak":
                run.update(duration_s=0, duration_actual_s=2700, media_start_s=0, current_time_s=2700,
                           wall_seconds=2702, ended=True)
        reports.append(report)
    holdout, regression, soak = reports
    # The independent cohort gate receives synthetic raw terminal fixtures for
    # holdout/regression. They are separate directories, not real release runs.
    for split, report in (("holdout", holdout), ("regression", regression)):
        directory = tmp_path / f"{split}-terminals"
        directory.mkdir()
        for filename in ("cdp_diagnostics.jsonl", "chrome_run_summary.json"):
            (directory / filename).write_bytes((candidate / filename).read_bytes())
        report["roles"]["candidate"]["run_dir"] = str(directory)
    soak["roles"]["candidate"].update(run_dir=str(candidate), run_id=candidate.name)
    soak["roles"]["subtitles_off"].update(run_dir=str(off), run_id=off.name)
    dev_manifest = tmp_path / "dev.json"
    dev_manifest.write_text(json.dumps({"template_only": False, "data": {
        "split": "dev", "dataset_id": "program", "episode_id": "dev",
        "media_sha256": "dev-media", "pcm_sha256": "dev-pcm",
    }}))
    def final_gate():
        return evaluate_release(holdout, THRESHOLDS_PATH, regression=regression, soak=soak,
                                interaction_dir=inter, fallback_dir=fallback,
                                development_manifests=[dev_manifest])
    # The actual soak analyzer consumes its existing raw-log fixture here; cohort summaries
    # are synthetic inputs for the orchestration test, not evidence of a real-world release.
    assert final_gate()["verdict"] == "PASS"
    # Exercise the formal gate's integration: historical stable interaction
    # counters are unchanged even though four genuine visible cues lack terminals.
    interactive_cdp_path = inter / "cdp_diagnostics.jsonl"
    original_cdp = interactive_cdp_path.read_text()
    interaction_summary_path = inter / "chrome_run_summary.json"
    original_interaction_summary = json.loads(interaction_summary_path.read_text())
    reset_rows = [
        {"stage": "dom_visible", "kind": "preview", "session_id": f"reset-{index}", "epoch": index + 1, "seq": 1,
         "text_zh": "预览", "t": 100}
        for index in range(4)
    ]
    interactive_cdp_path.write_text(original_cdp + "".join(json.dumps(row) + "\n" for row in reset_rows))
    summary_with_resets = json.loads(json.dumps(original_interaction_summary))
    summary_with_resets["result"]["diag_counts"]["dom_visible"] += 4
    summary_with_resets["result"]["lifecycle"]["reset_interrupted_previews"] = 4
    interaction_summary_path.write_text(json.dumps(summary_with_resets))
    reset_result = final_gate()
    assert reset_result["verdict"] == "FAIL"
    assert len(reset_result["independent_evidence"]["visible_terminal_checks"]["interaction"]["missing_cues"]) == 4
    interactive_cdp_path.write_text(original_cdp)
    interaction_summary_path.write_text(json.dumps(original_interaction_summary))
    # Different actual runner code cannot be mixed, even if manifest observer hashes match.
    interaction_summary_path = inter / "chrome_run_summary.json"
    original_interaction_summary = json.loads(interaction_summary_path.read_text())
    interaction_summary_path.write_text(json.dumps(dict(original_interaction_summary, runner_sha256="b" * 64)))
    assert final_gate()["verdict"] == "BLOCKED"
    interaction_summary_path.write_text(json.dumps(original_interaction_summary))
    off_summary_path.write_text(json.dumps(dict(off_summary, runner_sha256="b" * 64)))
    assert final_gate()["verdict"] == "BLOCKED"
    off_summary_path.write_text(json.dumps(off_summary))
    manifest_path = inter / "manifest.json"
    original_manifest = json.loads(manifest_path.read_text())
    changed_manifest = json.loads(json.dumps(original_manifest))
    changed_manifest["arm"]["parameters"]["runner_sha256"] = "b" * 64
    manifest_path.write_text(json.dumps(changed_manifest))
    assert identity_of(inter) is None
    manifest_path.write_text(json.dumps(original_manifest))
    from p0.stage8_eval.aggregate import _matches_forced_bundle
    model_path = inter / "model.jsonl"
    original_trace = model_path.read_text()
    startup_failed = [dict(row, asr_backend="speech_cpp_gpu", fallback_reason="ane_init_failed")
                      if row.get("stage") == "asr_end" else row
                      for row in map(json.loads, original_trace.splitlines())]
    model_path.write_text("".join(json.dumps(row) + "\n" for row in startup_failed))
    assert identity_of(inter) is None
    assert final_gate()["verdict"] == "BLOCKED"
    actual_asr = next(row for row in map(json.loads, original_trace.splitlines()) if row.get("stage") == "asr_end")
    model_path.write_text(original_trace.replace(actual_asr["session_id"], "wrong-session"))
    assert identity_of(inter) is None
    # Losing ANE only after an actual ANE result does not invalidate the normal arm's identity.
    later_fallback = dict(actual_asr, asr_backend="speech_cpp_gpu", fallback_reason="ane_retired",
                          t=actual_asr["t"] + 1)
    model_path.write_text(original_trace + json.dumps(later_fallback) + "\n")
    assert identity_of(inter) == identity
    model_path.write_text(original_trace)
    off_summary_path.write_text(json.dumps(dict(off_summary, extension_id="unexpected-extension")))
    assert final_gate()["verdict"] == "BLOCKED"
    off_summary_path.write_text(json.dumps(off_summary))
    from p0.stage8_eval.aggregate import _matches_forced_bundle
    forced_identity = identity_of(fallback)
    assert _matches_forced_bundle(identity, forced_identity)
    receipt_path = inter / "model_asset_receipt.json"
    original_receipt = json.loads(receipt_path.read_text())
    receipt_path.unlink()
    assert identity_of(inter) is None
    receipt_path.write_text(json.dumps(original_receipt))
    summary_path = inter / "chrome_run_summary.json"
    original_summary = json.loads(summary_path.read_text())
    changed_receipt = dict(original_receipt, mt_files={**original_receipt["mt_files"], "config.json": "forged"})
    receipt_path.write_text(json.dumps(changed_receipt))
    summary_path.write_text(json.dumps(dict(original_summary, model_asset_receipt_sha256=sha256_file(receipt_path))))
    assert identity_of(inter) is None
    receipt_path.write_text(json.dumps(original_receipt))
    summary_path.write_text(json.dumps(original_summary))
    summary_path = inter / "chrome_run_summary.json"
    original_summary = json.loads(summary_path.read_text())
    summary_path.write_text(json.dumps({k: v for k, v in original_summary.items() if k != "native_artifacts"}))
    assert identity_of(inter) is None
    summary_path.write_text(json.dumps(original_summary))
    effective = inter / "profiles.toml"
    original_profile = effective.read_text()
    effective.write_text(original_profile + "changed = true\n")
    changed_summary = dict(original_summary, effective_profile_sha256=sha256_file(effective))
    summary_path.write_text(json.dumps(changed_summary))
    # Even a rewritten SHA cannot give an unexpected effective config the frozen identity.
    assert identity_of(inter) is None
    effective.write_text(original_profile)
    summary_path.write_text(json.dumps(original_summary))
    assert not _matches_forced_bundle(identity, dict(forced_identity, native_artifacts={"libspeech.4.dylib": "wrong"}))
    assert not _matches_forced_bundle(identity, dict(forced_identity, mt={**forced_identity["mt"], "revision": "changed"}))
    assert not _matches_forced_bundle(identity, dict(forced_identity, asr={**forced_identity["asr"], "tokenizer_sha256": "wrong"}))
    regression["roles"]["candidate"]["bundle_identity"] = dict(identity, actual_repo_sha="other-sha")
    result = final_gate()
    assert result["verdict"] == "BLOCKED"
    assert "BUNDLE_IDENTITY_UNVERIFIED_REGRESSION_CANDIDATE" in result["independent_evidence"]["reasons"]
