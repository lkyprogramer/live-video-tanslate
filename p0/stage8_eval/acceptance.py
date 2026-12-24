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
        # Chrome's full-video mode uses duration_s=0 and records actual media duration.
        if dur == 0 and r.get("ended") is True and r.get("media_start_s") == 0:
            dur = r.get("duration_actual_s")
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
    if promotion_tier not in {"default_quality", "default_latency", "opt_in_quality"}:
        return "BLOCKED", ["UNKNOWN_PROMOTION_TIER"]
    avail_cfg = thresholds.get("availability") or {}
    quality_cfg = thresholds.get("default_quality") or {}
    tier_cfg = (thresholds.get("opt_in_quality") or {}) if promotion_tier == "opt_in_quality" else quality_cfg
    cand_av, dep_av = cand.get("availability") or {}, dep.get("availability") or {}
    cand_lat, dep_lat = cand.get("dom_latency") or {}, dep.get("dom_latency") or {}
    if not cand_av or not cand_lat or not dep_av or not dep_lat:
        return "BLOCKED", ["MISSING_UNIT_ALIGNED_DOM_AVAILABILITY_OR_LATENCY"]

    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)

    for metric, limit, reason in (
        ("final_visible_rate", "final_visible_min", "FINAL_VISIBLE"),
        ("first_useful_rate", "first_useful_min", "FIRST_USEFUL"),
        ("final_by_2000ms_rate", "final_by_2000ms_min", "FINAL_BY_2000MS"),
    ):
        before, after = dep_av.get(metric), cand_av.get(metric)
        if not all(finite(v) and 0 <= v <= 1 for v in (before, after)):
            return "BLOCKED", ["MISSING_OR_INVALID_AVAILABILITY_METRICS"]
        minimum = 0.98 if metric == "final_visible_rate" else 0.95
        if after < float(avail_cfg.get(limit, minimum)):
            return "FAIL", [f"{reason}_BELOW_MIN"]
        if before - after > float(avail_cfg.get("coverage_max_absolute_decrease", .005)) + 1e-12:
            return "FAIL", [f"{reason}_COVERAGE_DROP_EXCEEDS_LIMIT"]

    final_key = "unit_end_to_final_dom_p95_ms"
    useful_keys = ("utterance_first_useful_dom_p50_ms", "utterance_first_useful_dom_p95_ms")
    for key in (final_key, *useful_keys):
        if key not in cand_lat or key not in dep_lat:
            return "BLOCKED", ["MISSING_FIRST_USEFUL_OR_FINAL_DOM_LATENCY"]
        after, before = cand_lat[key], dep_lat[key]
        if after is None:
            return "FAIL", ["MISSING_FINAL_DOM_P95_TREATED_AS_INFINITE" if key == final_key else "FIRST_USEFUL_DOM_TREATED_AS_INFINITE"]
        if not finite(after) or (before is not None and not finite(before)):
            return "BLOCKED", ["INVALID_DOM_LATENCY"]

    final_cap = 1500 if promotion_tier == "opt_in_quality" else 1200
    if cand_lat[final_key] > float(tier_cfg.get("unit_end_to_final_dom_p95_cap_ms", final_cap)):
        return "FAIL", ["FINAL_DOM_P95_EXCEEDS_CAP"]

    def permitted_delta(baseline, *, first_useful=False):
        if promotion_tier == "opt_in_quality":
            key = "first_useful_delta_p95_max_ms" if first_useful else "latency_delta_p95_max_ms"
            return float(tier_cfg.get(key, 300))
        absolute = float(quality_cfg.get("latency_delta_p95_max_ms", 100))
        if baseline <= 0:
            return absolute
        return min(absolute, float(quality_cfg.get("latency_delta_p95_max_fraction", .10)) * baseline)

    before_final = dep_lat[final_key]
    if before_final is not None and cand_lat[final_key] - before_final > permitted_delta(before_final):
        return "FAIL", ["FINAL_DOM_P95_REGRESSION"]
    if promotion_tier == "default_latency":
        lat_cfg = thresholds.get("default_latency") or {}
        for quantile, key in zip(("p50", "p95"), useful_keys):
            before = dep_lat[key]
            if before is None or before <= 0:
                return "INCONCLUSIVE", ["FIRST_USEFUL_BASELINE_NONFINITE_OR_NONPOSITIVE"]
            minimum = float(lat_cfg.get(f"first_useful_{quantile}_relative_reduction_min", .20))
            if cand_lat[key] > before * (1 - minimum):
                return "FAIL", [f"FIRST_USEFUL_{quantile.upper()}_IMPROVEMENT_BELOW_MIN"]
    else:
        before = dep_lat[useful_keys[1]]
        if before is not None and cand_lat[useful_keys[1]] - before > permitted_delta(before, first_useful=True):
            return "FAIL", ["FIRST_USEFUL_P95_REGRESSION"]
    reasons = ["G2_AVAILABILITY_AND_LATENCY_OK"]
    if any(dep_lat[key] is None for key in (final_key, *useful_keys)):
        reasons.append("NONFINITE_BASELINE")
    return "PASS", reasons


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
    qual_cfg = thresholds.get("default_quality") or {}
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
    if type(holdout.get("reuse_count")) is not int or holdout["reuse_count"] < 1:
        return "BLOCKED", ["MISSING_HOLDOUT_REUSE_COUNT"]
    if holdout["reuse_count"] > 1:
        return "FAIL", ["HOLDOUT_REUSED_MORE_THAN_ONCE"]
    if not isinstance(human_review, dict) or not human_review.get("verified"):
        return "INCONCLUSIVE", ["QUALITY_REVIEW_MISSING"]
    if human_review.get("protected_new_e4") is None or human_review.get("protected_key_info_regressions") is None:
        return "INCONCLUSIVE", ["PROTECTED_REVIEW_FIELDS_MISSING"]

    rel_red = holdout.get("critical_error_relative_reduction")
    pb = holdout.get("paired_bootstrap") or {}
    if int(pb.get("n", 0) or 0) < int(thresholds.get("required_holdout_scenes", 10)):
        return "BLOCKED", ["HOLDOUT_EMPTY_SAMPLE_SIZE"]
    for field, threshold, default in (
        ("duration_minutes", "required_holdout_minutes", 15),
        ("programs_or_episodes", "required_holdout_programs_or_episodes", 1),
    ):
        value = holdout.get(field)
        if type(value) not in (int, float) or not math.isfinite(value) or value < thresholds.get(threshold, default):
            if field == "duration_minutes" and holdout.get("duration_measurement") == "dialogue_union_lower_bound":
                return "BLOCKED", ["HOLDOUT_CONTINUOUS_SCENE_DURATION_UNVERIFIED"]
            return "BLOCKED", ["HOLDOUT_INSUFFICIENT_DURATION_OR_PROGRAMS"]
    for field in ("semantic_miss_increase", "semantic_flip_increase"):
        delta = human_review.get(field)
        if type(delta) not in (int, float) or not math.isfinite(delta):
            return "BLOCKED", ["MISSING_QUALITY_REGRESSION_METRICS"]
        if delta > 0:
            return "FAIL", [field.upper()]
    if promotion_tier == "default_latency":
        for field in ("critical_error_increase", "withdrawal_increase"):
            delta = human_review.get(field)
            if type(delta) not in (int, float) or not math.isfinite(delta):
                return "BLOCKED", ["MISSING_QUALITY_REGRESSION_METRICS"]
            if delta > 0:
                return "FAIL", [field.upper()]
        return "PASS", ["G4_QUALITY_AND_REVIEW_OK"]
    ci_low = pb.get("ci95_low")
    if type(rel_red) not in (int, float) or type(ci_low) not in (int, float) or not math.isfinite(rel_red) or not math.isfinite(ci_low):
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
    """Evaluate the single paired cohort; aggregate.evaluate_release combines mandatory independent evidence."""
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
            "scope": "single_cohort_screening",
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
        "scope": "single_cohort_screening",
        "promotion_tier": promotion_tier,
        "verdict": verdict,
        "stability_verdict": stability_verdict,
        "short_playback_acceptance": _eval_short_playback(report, thresholds, stability_verdict),
        "gates": gates,
    }
