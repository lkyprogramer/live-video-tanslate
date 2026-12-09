"""Stage 8 T7 release gate evaluator (strict FAIL/BLOCKED/INCONCLUSIVE/PASS contract)."""

from __future__ import annotations

import math
from typing import Any


CANONICAL_VERDICTS = frozenset({"PASS", "FAIL", "INCONCLUSIVE", "BLOCKED"})
_PRECEDENCE = {"FAIL": 3, "BLOCKED": 2, "INCONCLUSIVE": 1, "PASS": 0}


def _worst_verdict(verdicts: list[str]) -> str:
    return max(verdicts, key=lambda v: _PRECEDENCE[v]) if verdicts else "BLOCKED"


def _eval_g0_identity(report: dict[str, Any]) -> tuple[str, list[str]]:
    reasons: list[str] = []
    roles = report.get("roles") or {}
    if "deployed" not in roles or "candidate" not in roles:
        reasons.append("MISSING_REQUIRED_BASELINES_DEPLOYED_OR_CANDIDATE")
        return "BLOCKED", reasons

    runs = [roles["deployed"], roles["candidate"]]
    if "subtitles_off" in roles:
        runs.append(roles["subtitles_off"])

    expected_th = report.get("thresholds_sha256")
    media_hashes = {r.get("media_sha256") for r in runs if r.get("media_sha256")}
    if len(media_hashes) > 1:
        reasons.append("MEDIA_HASH_MISMATCH")
        return "FAIL", reasons

    for role_name in ("deployed", "candidate", "subtitles_off"):
        if role_name not in roles:
            continue
        run = roles[role_name]
        if run.get("manifest_present") is not True:
            return "BLOCKED", [f"MISSING_MANIFEST_{role_name.upper()}"]
        if not run.get("media_sha256") or not run.get("thresholds_sha256"):
            return "BLOCKED", [f"MISSING_IDENTITY_HASHES_{role_name.upper()}"]

    for r in runs:
        th = r.get("thresholds_sha256")
        if th and expected_th and th != expected_th:
            reasons.append("THRESHOLDS_HASH_MISMATCH")
            return "FAIL", reasons
        if int(r.get("holdout_reuse_count", 1) or 1) > 1:
            reasons.append("HOLDOUT_REUSED_MORE_THAN_ONCE")
            return "FAIL", reasons
        if r.get("all_timeouts_filtered") or int(r.get("dropped_timeouts", 0) or 0) > 0:
            reasons.append("TIMEOUTS_FILTERED_FROM_DENOMINATOR")
            return "FAIL", reasons
        dur = r.get("duration_s")
        cur_t = r.get("current_time_s")
        if dur is None or float(dur) <= 0.0:
            return "BLOCKED", ["MISSING_PLAYBACK_DURATION"]
        if cur_t is None or float(cur_t) < 0.8 * float(dur):
            return "BLOCKED", ["INCOMPLETE_PLAYBACK_DURATION"]
        tot_frames = r.get("total_frames")
        if tot_frames is None or int(tot_frames) <= 0:
            return "BLOCKED", ["MISSING_OR_ZERO_VIDEO_FRAMES"]

    for role_name in ("deployed", "candidate"):
        dom = roles[role_name].get("dom_events") or {}
        if int(dom.get("total", 0) or 0) <= 0 or int(dom.get("final", 0) or 0) <= 0:
            reasons.append(f"MISSING_FINAL_DOM_EVENTS_{role_name.upper()}")
            return "BLOCKED", reasons

    return "PASS", ["G0_IDENTITY_AND_DOM_OK"]


def _eval_g1_lifecycle(cand: dict[str, Any], thresholds: dict[str, Any]) -> tuple[str, list[str]]:
    lc = cand.get("lifecycle")
    if not isinstance(lc, dict):
        return "BLOCKED", ["MISSING_LIFECYCLE_TELEMETRY"]
    required_fields = (
        "new_disconnects",
        "new_overloads",
        "old_epoch_commits",
        "silent_final_drops",
        "out_of_order_final_accepts",
    )
    if any(type(lc.get(field)) is not int or lc[field] < 0 for field in required_fields):
        return "BLOCKED", ["MISSING_LIFECYCLE_TELEMETRY"]
    cfg = thresholds.get("lifecycle") or {}
    checks = [
        ("new_disconnects", int(cfg.get("new_disconnects_max", 0)), "LIFECYCLE_NEW_DISCONNECTS"),
        ("new_overloads", int(cfg.get("new_overloads_max", 0)), "LIFECYCLE_NEW_OVERLOADS"),
        ("old_epoch_commits", int(cfg.get("old_epoch_commits_max", 0)), "LIFECYCLE_OLD_EPOCH_COMMITS"),
        ("silent_final_drops", int(cfg.get("silent_final_drops_max", 0)), "LIFECYCLE_SILENT_FINAL_DROPS"),
        ("out_of_order_final_accepts", int(cfg.get("out_of_order_final_accepts_max", 0)), "LIFECYCLE_OUT_OF_ORDER"),
    ]
    reasons = [code for field, limit, code in checks if int(lc[field]) > limit]
    if reasons:
        return "FAIL", reasons
    return "PASS", ["G1_LIFECYCLE_OK"]


def _eval_g2_latency_and_availability(
    dep: dict[str, Any],
    cand: dict[str, Any],
    thresholds: dict[str, Any],
    *,
    promotion_tier: str,
) -> tuple[str, list[str]]:
    avail_cfg = thresholds.get("availability") or {}
    tier_cfg = thresholds.get(promotion_tier) or thresholds.get("default_quality") or {}

    cand_av = cand.get("availability") or {}
    dep_av = dep.get("availability") or {}
    cand_lat = cand.get("dom_latency") or {}
    dep_lat = dep.get("dom_latency") or {}

    if not cand_av or not cand_lat:
        return "BLOCKED", ["MISSING_UNIT_ALIGNED_DOM_AVAILABILITY_OR_LATENCY"]

    p95 = cand_lat.get("unit_end_to_final_dom_p95_ms")
    if p95 is None:
        return "FAIL", ["MISSING_FINAL_DOM_P95_TREATED_AS_INFINITE"]

    cap_ms = float(tier_cfg.get("unit_end_to_final_dom_p95_cap_ms", 1200.0))
    if float(p95) > cap_ms:
        return "FAIL", [f"FINAL_DOM_P95_EXCEEDS_CAP_{cap_ms}"]

    dep_p95 = dep_lat.get("unit_end_to_final_dom_p95_ms")
    if dep_p95 is None:
        return "BLOCKED", ["MISSING_DEPLOYED_FINAL_DOM_P95"]

    if promotion_tier == "opt_in_quality":
        max_delta = float(tier_cfg.get("latency_delta_p95_max_ms", 300.0))
    else:
        abs_cap = float(tier_cfg.get("latency_delta_p95_max_ms", 100.0))
        frac_cap = float(tier_cfg.get("latency_delta_p95_max_fraction", 0.10)) * float(dep_p95)
        max_delta = min(abs_cap, frac_cap)
    if float(p95) - float(dep_p95) > max_delta:
        return "FAIL", ["FINAL_DOM_P95_REGRESSION"]

    final_vis = cand_av.get("final_visible_rate")
    first_use = cand_av.get("first_useful_rate")
    by_2000 = cand_av.get("final_by_2000ms_rate")
    if final_vis is None or first_use is None or by_2000 is None:
        return "FAIL", ["MISSING_AVAILABILITY_METRICS"]
    if float(final_vis) < float(avail_cfg.get("final_visible_min", 0.98)):
        return "FAIL", ["FINAL_VISIBLE_BELOW_MIN"]
    if float(first_use) < float(avail_cfg.get("first_useful_min", 0.95)):
        return "FAIL", ["FIRST_USEFUL_BELOW_MIN"]
    if float(by_2000) < float(avail_cfg.get("final_by_2000ms_min", 0.95)):
        return "FAIL", ["FINAL_BY_2000MS_BELOW_MIN"]

    dep_vis = dep_av.get("final_visible_rate")
    if dep_vis is not None and (float(dep_vis) - float(final_vis)) > float(
        avail_cfg.get("coverage_max_absolute_decrease", 0.005)
    ):
        return "FAIL", ["COVERAGE_DROP_EXCEEDS_0_005"]

    return "PASS", ["G2_AVAILABILITY_AND_LATENCY_OK"]


def _eval_g3_resources(
    cand: dict[str, Any],
    report: dict[str, Any],
    thresholds: dict[str, Any],
) -> tuple[str, list[str]]:
    res_cfg = thresholds.get("resources") or {}
    abort_val = cand.get("resource_abort")
    swap_val = cand.get("swap_growth_mib")
    if abort_val is None or swap_val is None:
        return "BLOCKED", ["MISSING_RESOURCE_TELEMETRY"]
    if abort_val:
        return "FAIL", ["CANDIDATE_RESOURCE_ABORT"]
    swap = float(swap_val)
    if swap > float(res_cfg.get("swap_growth_stop_mib", 256.0)):
        return "FAIL", ["SWAP_GROWTH_EXCEEDS_STOP_LIMIT"]
    roles = report.get("roles") or {}
    sub_off = roles.get("subtitles_off")
    if sub_off is None:
        return "BLOCKED", ["SUBTITLES_OFF_BASELINE_MISSING"]
    for run in (cand, sub_off):
        tf = run.get("total_frames")
        if tf is None or int(tf) <= 0:
            return "BLOCKED", ["MISSING_OR_ZERO_VIDEO_FRAMES"]
    drop_delta = (report.get("comparison") or {}).get("drop_rate_delta_vs_subtitles_off_pp")
    if drop_delta is None:
        return "BLOCKED", ["SUBTITLES_OFF_BASELINE_OR_DROP_DELTA_MISSING"]
    if float(drop_delta) > float(
        res_cfg.get("video_drop_rate_increase_max_percentage_points", 1.0)
    ):
        return "FAIL", ["VIDEO_DROP_RATE_INCREASE_EXCEEDS_1PP"]
    return "PASS", ["G3_RESOURCES_OK"]


def _eval_g4_quality_and_review(
    report: dict[str, Any],
    thresholds: dict[str, Any],
    *,
    promotion_tier: str,
) -> tuple[str, list[str]]:
    qual_cfg = thresholds.get(promotion_tier) or thresholds.get("default_quality") or {}
    human_review = report.get("human_review")
    holdout = report.get("holdout")

    if isinstance(human_review, dict):
        new_e4 = human_review.get("protected_new_e4")
        key_reg = human_review.get("protected_key_info_regressions")
        if new_e4 is not None and int(new_e4) > int(qual_cfg.get("protected_new_e4_max", 0)):
            return "FAIL", ["PROTECTED_NEW_E4_REGRESSION"]
        if key_reg is not None and int(key_reg) > int(
            qual_cfg.get("protected_key_information_regressions_max", 0)
        ):
            return "FAIL", ["PROTECTED_KEY_INFO_REGRESSION"]

    if not isinstance(holdout, dict):
        return "BLOCKED", ["HOLDOUT_MISSING"]
    if int(holdout.get("reuse_count", 1) or 1) > 1:
        return "FAIL", ["HOLDOUT_REUSED_MORE_THAN_ONCE"]
    if not isinstance(human_review, dict) or not human_review.get("verified"):
        return "INCONCLUSIVE", ["QUALITY_REVIEW_MISSING"]
    if human_review.get("protected_new_e4") is None or human_review.get("protected_key_info_regressions") is None:
        return "INCONCLUSIVE", ["PROTECTED_REVIEW_FIELDS_MISSING"]

    rel_red = holdout.get("critical_error_relative_reduction")
    pb = holdout.get("paired_bootstrap") or {}
    if int(pb.get("n", 0) or 0) <= 0:
        return "BLOCKED", ["HOLDOUT_EMPTY_SAMPLE_SIZE"]
    ci_low = pb.get("ci95_low")
    if rel_red is None or ci_low is None:
        return "INCONCLUSIVE", ["QUALITY_STATISTICAL_DATA_MISSING"]
    min_red = float(qual_cfg.get("critical_error_relative_reduction_min", 0.25))
    if float(rel_red) < 0.0:
        return "FAIL", ["CRITICAL_ERROR_INCREASED"]
    if float(rel_red) < min_red or float(ci_low) <= 0.0:
        return "INCONCLUSIVE", ["INSUFFICIENT_QUALITY_IMPROVEMENT_OR_CI_LOWER_NON_POSITIVE"]

    return "PASS", ["G4_QUALITY_AND_REVIEW_OK"]


def _eval_short_playback(
    report: dict[str, Any], thresholds: dict[str, Any], stability_verdict: str,
) -> dict[str, Any]:
    roles = report.get("roles") or {}
    expected_units = report.get("expected_eligible_units")
    swap_limit = float((thresholds.get("resources") or {}).get("swap_growth_stop_mib", 256.0))
    reasons = []
    playback_hashes = set()
    statuses = [stability_verdict]
    for role_name in ("deployed", "candidate", "subtitles_off"):
        run = roles.get(role_name, {})
        duration = run.get("duration_s")
        duration_actual = run.get("duration_actual_s")
        current_time = run.get("current_time_s")
        if (
            duration != 120 or run.get("media_start_s") != 0 or run.get("ended") is not True
            or run.get("page_visible") is not True
            or duration_actual is None or not 119.95 <= float(duration_actual) <= 120.25
            or current_time is None or not 119.95 <= float(current_time) <= 120.25
        ):
            reasons.append(f"PLAYBACK_120S_UNVERIFIED_{role_name.upper()}")
        abort = run.get("resource_abort")
        swap = run.get("swap_growth_mib")
        if type(abort) is not bool or swap is None or type(swap) is bool or not math.isfinite(float(swap)):
            reasons.append(f"MISSING_RESOURCE_TELEMETRY_{role_name.upper()}")
        elif abort is True or float(swap) > swap_limit:
            statuses.append("FAIL")
            reasons.append(f"RESOURCE_LIMIT_EXCEEDED_{role_name.upper()}")
        playback_hash = run.get("playback_media_sha256")
        if playback_hash:
            playback_hashes.add(playback_hash)
        else:
            reasons.append(f"PLAYBACK_MEDIA_HASH_MISSING_{role_name.upper()}")
        if role_name == "subtitles_off":
            continue
        g1_status, g1_reasons = _eval_g1_lifecycle(run, thresholds)
        statuses.append(g1_status)
        if g1_status != "PASS":
            reasons.extend(f"{reason}_{role_name.upper()}" for reason in g1_reasons)
        lifecycle = run.get("lifecycle")
        if not isinstance(lifecycle, dict):
            lifecycle = {}
        extra_counts = [lifecycle.get(field) for field in
                        ("duplicate_cue_terminals", "protocol_decode_errors", "backend_errors")]
        drained = lifecycle.get("drain_finished")
        if drained is False or run.get("drain_outcome") == "drain_timeout":
            statuses.append("FAIL")
            reasons.append(f"WEBSOCKET_DRAIN_FAILED_{role_name.upper()}")
        elif drained is not True or run.get("drain_outcome") != "socket_closed":
            reasons.append(f"WEBSOCKET_DRAIN_UNVERIFIED_{role_name.upper()}")
        if any(type(value) is not int or value < 0 for value in extra_counts):
            reasons.append(f"PROTOCOL_LIFECYCLE_UNVERIFIED_{role_name.upper()}")
        elif any(extra_counts):
            statuses.append("FAIL")
            reasons.append(f"PROTOCOL_LIFECYCLE_ERRORS_{role_name.upper()}")
        aligned = run.get("structural_dom") or {}
        if (
            aligned.get("status") != "MEASURED" or not aligned.get("structural_visible_n")
            or type(expected_units) is not int or expected_units <= 0
            or aligned.get("eligible_n") != expected_units
        ):
            reasons.append(f"UNIT_ALIGNED_DOM_UNVERIFIED_{role_name.upper()}")
        elif aligned.get("all_unit_audio_spans_captured") is False:
            statuses.append("FAIL")
            reasons.append(f"UNIT_AUDIO_CAPTURE_INCOMPLETE_{role_name.upper()}")
        elif aligned.get("all_unit_audio_spans_captured") is not True:
            reasons.append(f"UNIT_AUDIO_CAPTURE_UNVERIFIED_{role_name.upper()}")
    if stability_verdict != "PASS":
        reasons.append("PLAYBACK_STABILITY_GATE_NOT_PASSED")
    if len(playback_hashes) > 1:
        reasons.append("PLAYBACK_MEDIA_HASH_MISMATCH")
        return {"status": "FAIL", "reasons": reasons}
    status = _worst_verdict([*statuses, "BLOCKED" if reasons else "PASS"])
    return {"status": status, "reasons": reasons or ["PLAYBACK_120S_AND_STRUCTURAL_DOM_MEASURED"]}


def evaluate_gates(
    report: dict[str, Any],
    thresholds: dict[str, Any],
    *,
    promotion_tier: str = "default_quality",
) -> dict[str, Any]:
    """Evaluate release gates; never defaults missing evidence to PASS."""
    roles = report.get("roles") or {}
    g0_status, g0_reasons = _eval_g0_identity(report)

    if "deployed" not in roles or "candidate" not in roles:
        gates = {
            "g0_identity_and_dom": {"status": g0_status, "reasons": g0_reasons},
            "g1_lifecycle": {"status": "BLOCKED", "reasons": ["MISSING_REQUIRED_BASELINES_DEPLOYED_OR_CANDIDATE"]},
            "g2_availability_and_latency": {"status": "BLOCKED", "reasons": ["MISSING_REQUIRED_BASELINES_DEPLOYED_OR_CANDIDATE"]},
            "g3_resources": {"status": "BLOCKED", "reasons": ["MISSING_REQUIRED_BASELINES_DEPLOYED_OR_CANDIDATE"]},
            "g4_quality_and_review": _eval_g4_quality_and_review(report, thresholds, promotion_tier=promotion_tier),
        }
        # Normalize g4 tuple
        g4_st, g4_rs = gates["g4_quality_and_review"]
        gates["g4_quality_and_review"] = {"status": g4_st, "reasons": g4_rs}
        verdict = _worst_verdict([g["status"] for g in gates.values()])
        stability_verdict = _worst_verdict([g0_status])
        return {
            "schema_version": "stage8-t7-acceptance-v1",
            "promotion_tier": promotion_tier,
            "verdict": verdict,
            "stability_verdict": stability_verdict,
            "short_playback_acceptance": _eval_short_playback(report, thresholds, stability_verdict),
            "gates": gates,
        }

    dep = roles["deployed"]
    cand = roles["candidate"]
    g1_status, g1_reasons = _eval_g1_lifecycle(cand, thresholds)
    g2_status, g2_reasons = _eval_g2_latency_and_availability(dep, cand, thresholds, promotion_tier=promotion_tier)
    g3_status, g3_reasons = _eval_g3_resources(cand, report, thresholds)
    g4_status, g4_reasons = _eval_g4_quality_and_review(report, thresholds, promotion_tier=promotion_tier)

    gates = {
        "g0_identity_and_dom": {"status": g0_status, "reasons": g0_reasons},
        "g1_lifecycle": {"status": g1_status, "reasons": g1_reasons},
        "g2_availability_and_latency": {"status": g2_status, "reasons": g2_reasons},
        "g3_resources": {"status": g3_status, "reasons": g3_reasons},
        "g4_quality_and_review": {"status": g4_status, "reasons": g4_reasons},
    }
    verdict = _worst_verdict([g["status"] for g in gates.values()])
    stability_verdict = _worst_verdict([g0_status, g1_status, g3_status])
    return {
        "schema_version": "stage8-t7-acceptance-v1",
        "promotion_tier": promotion_tier,
        "verdict": verdict,
        "stability_verdict": stability_verdict,
        "short_playback_acceptance": _eval_short_playback(report, thresholds, stability_verdict),
        "gates": gates,
    }
