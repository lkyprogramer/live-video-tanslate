"""Tests for Stage 8 T7 aggregation and bootstrap CI."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from p0.stage8_eval.aggregate import (
    _summarize_model_trace,
    aggregate_runs,
    paired_bootstrap_ci,
    summarize_chrome_run_dir,
)


def _make_run_dir(
    root: Path,
    name: str,
    *,
    role: str,
    dom_events: list[dict],
    drop_rate_pct: float = 4.5,
    thresholds_sha: str = "",
) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "chrome_run_summary.json").write_text(
        json.dumps({
            "run_id": name,
            "experiment_id": "t7-test",
            "arm_id": name,
            "baseline_role": role,
            "duration_s": 120.0,
            "result": {
                "wall_seconds": 125.0,
                "current_time": 120.2,
                "total_frames": 3600,
                "dropped_frames": int(round(3600 * drop_rate_pct / 100.0)),
                "drop_rate_pct": drop_rate_pct,
                "srv_peak_rss_mib": 1200.0,
                "srv_peak_cpu_pct": 50.0,
                "chrome_peak_rss_mib": 3900.0,
            },
        }),
        encoding="utf-8",
    )
    (d / "manifest.json").write_text(
        json.dumps({
            "arm": {"arm_id": name, "baseline_role": role},
            "data": {"media_sha256": "media-abc"},
            "thresholds": {"sha256": thresholds_sha},
        }),
        encoding="utf-8",
    )
    (d / "dom_events.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in dom_events),
        encoding="utf-8",
    )
    return d


def test_aggregate_runs_computes_metrics_and_bootstrap_ci(tmp_path):
    ci = paired_bootstrap_ci([0.3, 0.4, 0.25, 0.35], resamples=500, seed=42)
    assert ci["n"] == 4
    assert ci["ci95_low"] > 0.0
    assert ci["ci95_low"] <= ci["mean"] <= ci["ci95_high"]

    th_path = tmp_path / "thresholds.json"
    th_path.write_text(json.dumps({"schema_version": "stage8-gates-v1", "resources": {}}), encoding="utf-8")

    dep_dir = _make_run_dir(
        tmp_path,
        "deployed",
        role="deployed",
        drop_rate_pct=4.5,
        dom_events=[
            {"is_status": False, "is_streaming": True, "text_zh": "朝海，这周末你来吧。"},
            {"is_status": False, "is_streaming": True, "text_zh": "麻美"},
            {"is_status": False, "is_streaming": False, "text_zh": "麻美，这周末你来吧。"},
        ],
    )
    cand_dir = _make_run_dir(
        tmp_path,
        "candidate",
        role="candidate",
        drop_rate_pct=4.8,
        dom_events=[
            {"is_status": False, "is_streaming": True, "text_zh": "朝海，这周末你来吧。"},
            {"is_status": False, "is_streaming": True, "text_zh": "麻美，这周末你来吧！"},
            {"is_status": False, "is_streaming": False, "text_zh": "麻美，这周末你来吧！"},
        ],
    )
    off_dir = _make_run_dir(tmp_path, "subtitles_off", role="subtitles_off", drop_rate_pct=4.2, dom_events=[])

    s_dep = summarize_chrome_run_dir(dep_dir)
    assert s_dep["dom_events"]["shrink_flickers"] == 1
    s_cand = summarize_chrome_run_dir(cand_dir)
    assert s_cand["dom_events"]["shrink_flickers"] == 0

    rep = aggregate_runs([off_dir, dep_dir, cand_dir], None, None, th_path)
    assert rep["roles_present"] == ["candidate", "deployed", "subtitles_off"]
    assert rep["comparison"]["dom_shrink_flickers_delta"] == -1
    assert rep["comparison"]["drop_rate_delta_vs_subtitles_off_pp"] == 0.6


def test_v1_v5_trace_session_isolation_duplicate_role_and_missing_fields(tmp_path):
    # Cross-session trace must NOT mix session A's t=1.0 pcm_accepted with session B's t=10.2 ws_sent
    trace_rows = [
        {"t": 1.0, "stage": "pcm_accepted", "session_id": "sess-A", "end_sample": 16000},
        {"t": 10.0, "stage": "pcm_accepted", "session_id": "sess-B", "end_sample": 16000},
        {"t": 10.2, "stage": "ws_sent", "session_id": "sess-B", "end_sample": 16000, "text_zh": "你好"},
    ]
    tr_sum = _summarize_model_trace(trace_rows)
    assert tr_sum is not None
    assert tr_sum["seg_end_to_ws_p50_ms"] == 200.0
    assert tr_sum["seg_end_to_ws_p95_ms"] == 200.0

    # Missing telemetry & manifest must stay None / manifest_present=False, never fake zeros
    incomplete_dir = tmp_path / "incomplete"
    incomplete_dir.mkdir()
    (incomplete_dir / "chrome_run_summary.json").write_text(
        json.dumps({"run_id": "inc", "baseline_role": "candidate", "duration_s": 120.0, "result": {"current_time": 0.25, "total_frames": 0}}),
        encoding="utf-8",
    )
    inc_sum = summarize_chrome_run_dir(incomplete_dir)
    assert inc_sum["manifest_present"] is False
    assert inc_sum["swap_growth_mib"] is None
    assert inc_sum["resource_abort"] is None
    assert inc_sum["lifecycle"] is None

    # Duplicate baseline_role must raise ValueError instead of silently taking first
    th_path = tmp_path / "thresholds.json"
    th_path.write_text(json.dumps({"schema_version": "stage8-gates-v1", "resources": {}}), encoding="utf-8")
    d1 = _make_run_dir(tmp_path, "cand1", role="candidate", dom_events=[])
    d2 = _make_run_dir(tmp_path, "cand2", role="candidate", dom_events=[])
    with pytest.raises(ValueError, match="duplicate baseline_role"):
        aggregate_runs([d1, d2], None, None, th_path)


def test_aggregate_requires_shared_unit_hash_and_run_specific_judgments(tmp_path):
    from base64 import b64encode
    import numpy as np
    from p0.stage8_eval.contracts import sha256_file

    pcm = tmp_path / "source.pcm"
    pcm.write_bytes(np.random.default_rng(40).integers(-9000, 9000, 16_000 * 17,
                                                       dtype=np.int16).astype("<i2").tobytes())
    units = tmp_path / "units.json"
    units.write_text(json.dumps([{"unit_id": "u", "start_sample": 32000, "end_sample": 48000,
                                  "pcm_sha256": sha256_file(pcm), "eligible": True,
                                  "human_verified": True, "scene_id": "scene"}]))
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text("{}")
    review = tmp_path / "judgments.json"
    records = []
    dirs = []
    for role in ("deployed", "candidate"):
        directory = _make_run_dir(tmp_path, role, role=role, dom_events=[])
        dirs.append(directory)
        manifest = directory / "manifest.json"
        data = json.loads(manifest.read_text())
        data["run_id"] = role
        data["data"].update(pcm_sha256=sha256_file(pcm), pcm_path=str(pcm), sample_rate=16000,
                            channels=1, semantic_units_sha256=sha256_file(units))
        manifest.write_text(json.dumps(data))
        summary = directory / "chrome_run_summary.json"
        content = json.loads(summary.read_text())
        content["result"]["lifecycle"] = {"captured_pcm_frames": 1}
        summary.write_text(json.dumps(content))
        def write_rows(name, rows):
            (directory / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
        write_rows("captured_pcm.jsonl", [{"session_id": role, "pcm_b64": b64encode(pcm.read_bytes()).decode()}])
        caption = {"session_id": role, "epoch": 1, "seq": 1, "text_zh": "你好"}
        write_rows("cdp_diagnostics.jsonl", [
            {"stage": "ws_received", "type": "ready", "session_id": role, "epoch": 1},
            {"stage": "ws_received", "type": "caption", **caption, "start_sample": 32000, "end_sample": 48000, "t": 13090},
            {"stage": "dom_visible", "kind": "final", **caption, "perf_now_ms": 3100, "t": 13100},
        ])
        write_rows("clock_anchors.jsonl", [
            {"perf_now_ms": ms, "media_time": ms / 1000, "paused": False, "playback_rate": 1}
            for ms in range(0, 16000, 10)
        ])
        records.append(dict(run_id=role, unit_id="u", caption_ids=[f"{role}:1:1"], severity_max=0,
                            critical_miss=False, semantic_flip=False, protected_fact_errors=[],
                            reviewer_id="human-1", reviewer_type="human", adjudicated=True, human_verified=True,
                            outcome="visible", first_useful_dom_event_id="3", first_stable_dom_event_id="3",
                            final_dom_event_id="3"))

    def aggregate(hash_value, judgments):
        review.write_text(json.dumps({"units_sha256": hash_value, "judgments": judgments}))
        return aggregate_runs(dirs, units, review, thresholds)

    result = aggregate(sha256_file(units), records)
    assert result["roles"]["deployed"]["availability"]["first_useful_rate"] == 1
    assert result["roles"]["candidate"]["dom_latency"]["utterance_first_useful_dom_p95_ms"] == 1100
    assert aggregate("wrong", records)["roles"]["candidate"]["availability"] is None
    assert aggregate(sha256_file(units), records[:1])["roles"]["candidate"]["availability"] is None
    swapped = [dict(records[0], run_id="candidate"), dict(records[1], run_id="deployed")]
    assert aggregate(sha256_file(units), swapped)["roles"]["candidate"]["availability"] is None


def test_holdout_coverage_requires_sealed_identity_all_scenes_and_unions_spans():
    from p0.stage8_eval.aggregate import _holdout_coverage

    identity = dict(dataset_id="frozen", episode_id="unseen", split="holdout", holdout_sealed=True,
                    reference_human_verified=True, scene_count=2, sample_rate=16000)
    runs = {"dataset_identity": identity, "current_time_s": 10000}
    common = dict(dataset_id="frozen", episode_id="unseen", eligible=True, human_verified=True)
    units = [
        dict(common, unit_id="one", scene_id="a", start_sample=16000, end_sample=32000),
        dict(common, unit_id="two", scene_id="a", start_sample=24000, end_sample=40000),
        dict(common, unit_id="three", scene_id="b", start_sample=16000000, end_sample=16016000),
    ]
    coverage = _holdout_coverage(units, runs, runs)
    assert coverage["duration_minutes"] == 2.5 / 60
    assert coverage["scene_count"] == 2
    assert _holdout_coverage([*units[:2], dict(units[2], start_sample=30000, end_sample=45000)], runs, runs) is None
    assert _holdout_coverage(units + [dict(units[0], unit_id="duplicate")], runs, runs) == coverage
    for bad in (dict(units[0], scene_id=None), dict(units[0], episode_id=None),
                dict(units[0], dataset_id="other")):
        assert _holdout_coverage([bad, *units[1:]], runs, runs) is None
    assert _holdout_coverage(units, runs, {"dataset_identity": dict(identity, split="dev")}) is None
    assert _holdout_coverage(units, {"dataset_identity": dict(identity, holdout_sealed=False)}, runs) is None


def test_cdp_withdrawals_include_revision_erase_but_not_normal_removal():
    from p0.stage8_eval.aggregate import _summarize_cdp_diagnostics
    cue = dict(session_id="s", epoch=1, seq=1)
    rows = [
        dict(cue, stage="dom_visible", kind="preview", text_zh="你好朋友", t=10),
        dict(cue, stage="dom_update", kind="final_token_stream", text_zh="你好", t=20),
        dict(cue, stage="dom_update", kind="final", text_zh="你好啊", t=30),
        dict(cue, stage="dom_removed", remove_reason="dwell_expired", t=40),
        dict(cue, seq=2, stage="dom_visible", kind="preview", text_zh="再见", t=50),
        dict(cue, seq=2, stage="dom_removed", remove_reason="cleared", t=60),
    ]
    metrics = _summarize_cdp_diagnostics(list(reversed(rows)))
    assert metrics["withdrawals"] == 2
    assert metrics["revision_withdrawals"] == 1
    assert metrics["abnormal_removals"] == 1
    # A provisional cue disappearing on its timer is a real withdrawal.
    expired_preview = [rows[-2], dict(rows[-1], remove_reason="dwell_expired")]
    assert _summarize_cdp_diagnostics(expired_preview)["withdrawals"] == 1
    assert _summarize_cdp_diagnostics([dict(rows[0], t=None)])["withdrawals"] is None


def test_frozen_continuous_scene_spans_include_silence_and_reject_overlaps():
    from p0.stage8_eval.aggregate import _holdout_coverage

    identity = dict(dataset_id="frozen", episode_id="unseen", split="holdout", holdout_sealed=True,
                    reference_human_verified=True, scene_count=2, sample_rate=16000)
    run = dict(dataset_identity=identity, structural_dom={"all_scene_audio_spans_captured": True})
    common = dict(dataset_id="frozen", episode_id="unseen")
    units = [
        dict(common, eligible=True, human_verified=True, unit_id="a", scene_id="a",
             start_sample=16000, end_sample=32000),
        dict(common, eligible=True, human_verified=True, unit_id="b", scene_id="b",
             start_sample=16000 * 501, end_sample=16000 * 502),
    ]
    spans = [
        dict(common, scene_id="a", start_sample=0, end_sample=16000 * 450),
        dict(common, scene_id="b", start_sample=16000 * 500, end_sample=16000 * 950),
    ]
    lower = _holdout_coverage(units, run, run)
    assert lower["duration_minutes"] == 2 / 60
    assert lower["duration_measurement"] == "dialogue_union_lower_bound"
    coverage = _holdout_coverage(units, run, run, spans)
    assert coverage["duration_minutes"] == 15
    assert coverage["duration_measurement"] == "frozen_continuous_scene_spans"
    assert _holdout_coverage(units, run, run, [dict(spans[0], end_sample=16000 * 501), spans[1]]) is None
    assert _holdout_coverage(units, run, run, [dict(spans[0], start_sample=16000 * 2), spans[1]]) is None
    assert _holdout_coverage(units, run, dict(run, structural_dom={}), spans) is None


def test_holdout_independence_detects_relabelled_dev_or_soak_source(tmp_path):
    from p0.stage8_eval.aggregate import _holdout_is_independent

    def paired(episode):
        identity = dict(dataset_id="program", episode_id=episode, media_sha256=episode + "-media",
                        pcm_sha256=episode + "-pcm")
        return {role: {"dataset_identity": dict(identity)} for role in ("deployed", "candidate")}
    cohorts = [paired("unseen"), paired("protected"), paired("soak")]
    manifest = tmp_path / "manifest.json"
    dev = dict(dataset_id="program", episode_id="dev", split="dev", media_sha256="dev-media", pcm_sha256="dev-pcm")
    manifest.write_text(json.dumps(dict(template_only=False, data=dev)))
    assert _holdout_is_independent(cohorts, [manifest])[0] == "PASS"
    assert _holdout_is_independent(cohorts, None)[0] == "BLOCKED"
    for identity in (dict(dev, episode_id="unseen"),
                     dict(dev, media_sha256="unseen-media"),
                     dict(dev, pcm_sha256="unseen-pcm")):
        manifest.write_text(json.dumps(dict(template_only=False, data=identity)))
        assert _holdout_is_independent(cohorts, [manifest]) == ("FAIL", "HOLDOUT_SOURCE_REUSED")
    manifest.write_text(json.dumps(dict(template_only=False, data=dev)))
    for role in ("deployed", "candidate"):
        cohorts[2][role]["dataset_identity"]["pcm_sha256"] = "unseen-pcm"
    assert _holdout_is_independent(cohorts, [manifest]) == ("FAIL", "HOLDOUT_SOURCE_REUSED")


def test_asset_fingerprint_reuse_requires_matching_resolved_path_size_and_timestamp(tmp_path):
    from p0.stage8_eval.asset_receipt import Fingerprints
    from p0.stage8_eval.contracts import sha256_file

    cache = tmp_path / "cache"
    cache.mkdir()
    model = cache / "weights.bin"
    model.write_bytes(b"weights-one")
    stat = model.stat()
    old_hash = sha256_file(model)
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps({"weights.bin": {
        "resolved": "weights.bin", "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": old_hash,
    }}))
    fp = Fingerprints(cache, frozen, cache)
    assert fp.file(model) == old_hash
    assert fp.files["weights.bin"]["method"] == "frozen_fingerprint"
    model.write_bytes(b"weights-two")
    fp = Fingerprints(cache, frozen, cache)
    assert fp.file(model) != old_hash
    assert fp.files["weights.bin"]["method"] == "sha256_file"
    other = tmp_path / "other"
    other.mkdir()
    aliased = other / "weights.bin"
    aliased.write_bytes(b"weights-one")
    fp = Fingerprints(other, frozen, cache)
    assert fp.file(aliased) == old_hash
    assert fp.files["weights.bin"]["method"] == "sha256_file"


def test_formal_visible_terminal_check_rejects_reset_interrupted_previews_and_duplicates(tmp_path):
    from collections import Counter
    from p0.stage8_eval.aggregate import _strict_visible_terminals

    path = tmp_path / "interactive"
    path.mkdir()
    summary = path / "chrome_run_summary.json"
    events_path = path / "cdp_diagnostics.jsonl"

    def evaluate(events):
        counts = Counter(row["stage"] for row in events)
        summary.write_text(json.dumps({"result": {"diag_counts": {
            stage: counts[stage] for stage in ("dom_visible", "dom_update", "dom_removed", "ws_received")
        }}}))
        events_path.write_text("".join(json.dumps(row) + "\n" for row in events))
        return _strict_visible_terminals(path)

    assert _strict_visible_terminals(path)["status"] == "BLOCKED"
    # Four distinct session/epoch resets interrupt previously visible previews.
    rows = []
    for index in range(4):
        cue = dict(session_id=f"reset-{index}", epoch=index, seq=1)
        rows.extend([
            dict(cue, stage="dom_visible", kind="preview", text_zh="预览", t=100),
            dict(cue, stage="dom_removed", remove_reason="reset", t=200),
            dict(cue, stage="ws_received", type="ready"),
            dict(cue, stage="terminal_unreachable", reason="disconnect"),
        ])
    valid = dict(session_id="normal", epoch=8, seq=1)
    rows.extend([dict(valid, stage="ws_received", type="caption_delta", delta_kind="preview", text_zh="预", t=90),
                 dict(valid, stage="dom_visible", kind="preview", text_zh="预", t=100),
                 dict(valid, stage="ws_received", type="caption_delta", delta_kind="final_token_stream", text_zh="预览", t=105),
                 dict(valid, stage="dom_update", kind="final_token_stream", text_zh="预览", t=110),
                 dict(valid, stage="ws_received", type="caption_discard", t=120),
                 dict(valid, stage="dom_removed", remove_reason="cleared", t=130)])
    failed = evaluate(rows)
    assert failed["status"] == "FAIL"
    assert failed["visible_cues"] == 5
    assert len(failed["missing_cues"]) == 4
    assert failed["ws_discard_count"] == 1
    assert failed["duplicate_cues"] == []
    closed = rows[-6:]
    assert evaluate(closed)["status"] == "PASS"
    duplicated = evaluate(closed + [dict(valid, stage="ws_received", type="caption", text_zh="内容", t=140)])
    assert duplicated["status"] == "FAIL"
    assert duplicated["duplicate_cues"] == [("normal", 8, 1)]
    # Wrong epoch cannot compensate for a missing terminal.
    assert evaluate([*closed[:4], dict(valid, epoch=9, stage="ws_received", type="caption", text_zh="内容", t=120),
                     closed[-1]])["status"] == "FAIL"
    assert evaluate([*closed[:4], dict(valid, epoch=None, stage="ws_received", type="caption", text_zh="内容", t=120),
                     closed[-1]])["status"] == "BLOCKED"
    assert evaluate(closed[:-1])["invalid_terminal_cues"][0]["reason"] == "VISIBLE_DRAFT_NOT_RETRACTED_BY_DISCARD"
    rendered_final = dict(valid, stage="dom_update", kind="final", text_zh="正确", t=130)
    wrong = evaluate([closed[0], closed[1], closed[4], rendered_final, dict(closed[-1], t=140)])
    assert wrong["status"] == "FAIL"
    assert wrong["invalid_terminal_cues"][0]["reason"] == "FINAL_DOM_TERMINATED_BY_DISCARD"
    wire_final = dict(valid, stage="ws_received", type="caption", text_zh="正确", t=120)
    assert evaluate([closed[0], closed[1], wire_final, rendered_final])["status"] == "PASS"
    wrong_text = evaluate([closed[0], closed[1], dict(wire_final, text_zh="错误"), rendered_final])
    assert wrong_text["invalid_terminal_cues"][0]["reason"] == "FINAL_DOM_WIRE_TEXT_MISMATCH"
    wrong_order = evaluate([closed[0], closed[1], dict(wire_final, t=140), rendered_final])
    assert wrong_order["invalid_terminal_cues"][0]["reason"] == "FINAL_DOM_PRECEDES_WIRE_FINAL"
    assert evaluate(closed[1:])["invalid_terminal_cues"][0]["reason"] == "DISCARDED_DOM_NOT_LINKED_TO_WIRE_DELTA"
    assert evaluate(closed)["status"] == "PASS"
    events_path.write_text(json.dumps(closed[0]) + "\n")
    assert _strict_visible_terminals(path)["status"] == "BLOCKED"


def test_formal_player_reset_requires_reachable_cancel_and_real_old_socket_discard(tmp_path):
    from collections import Counter
    from p0.stage8_eval.aggregate import _strict_visible_terminals

    run = tmp_path / "interaction"
    run.mkdir()
    summary = run / "chrome_run_summary.json"
    cdp = run / "cdp_diagnostics.jsonl"
    network = run / "websocket_lifecycle.jsonl"
    session = dict(session_id="old", epoch=3)
    cue = dict(session, seq=8)
    events = [
        dict(session, stage="ws_received", type="ready", t=10),
        dict(cue, stage="ws_received", type="caption_delta", delta_kind="preview", text_zh="预览", t=20),
        dict(cue, stage="dom_visible", kind="preview", text_zh="预览", t=30),
        dict(cue, stage="dom_removed", remove_reason="player_reset", t=40),
        dict(session, stage="cancel_sent", t=50),
        dict(cue, stage="ws_received", type="caption_discard", reason="cancelled", t=60),
        dict(session, stage="ws_received", type="finished", t=70),
    ]
    req = dict(request_id="old-request", session_id="old")
    wire = [
        dict(req, type="ready", t_monotonic_s=1.0),
        dict(req, type="cancel", t_monotonic_s=2.0),
        dict(req, type="caption_discard", seq=8, reason="cancelled", t_monotonic_s=2.1),
        dict(req, type="finished", t_monotonic_s=2.2),
        dict(request_id="old-request", type="socket_closed", t_monotonic_s=2.3),
    ]

    def evaluate(rows, packets, *, missing_counts=False):
        counts = Counter(row["stage"] for row in rows)
        diag = {stage: counts[stage] for stage in ("dom_visible", "dom_update", "dom_removed", "ws_received", "cancel_sent")}
        if missing_counts:
            del diag["cancel_sent"]
        summary.write_text(json.dumps({"result": {"diag_counts": diag}}))
        cdp.write_text("".join(json.dumps(row) + "\n" for row in rows))
        if packets is None:
            network.unlink(missing_ok=True)
        else:
            network.write_text("".join(json.dumps(row) + "\n" for row in packets))
        return _strict_visible_terminals(run)["status"]

    assert evaluate(events, wire) == "PASS"
    # Absolute clocks can observe cancel_sent before the renderer's reset removal.
    assert evaluate([*events[:3], dict(events[3], t=55), *events[4:]], wire) == "PASS"
    # seek: rAF observes reset removal 0.6ms after WS discard.
    late_reset = [*events[:3], dict(events[3], t=60.6), *events[4:]]
    assert evaluate(late_reset, wire) == "PASS"
    assert evaluate([*late_reset[:4], dict(late_reset[4], t=25), *late_reset[5:]], wire) == "FAIL"
    # The real final can win the cancellation race, but only with the same
    # independently captured wire caption and text, and no subsequent preview.
    final_race = [*late_reset[:5], dict(cue, stage="ws_received", type="caption", text_zh="最终", t=60),
                  late_reset[6]]
    wire_final_race = [*wire[:2], dict(req, type="caption", seq=8, text_zh="最终", t_monotonic_s=2.1), *wire[3:]]
    assert evaluate(final_race, wire_final_race) == "PASS"
    earlier_final = [*final_race[:5], dict(final_race[5], t=45), final_race[6]]
    assert evaluate(earlier_final, [wire[0], dict(wire_final_race[2], t_monotonic_s=1.9),
                                    wire[1], *wire[3:]]) == "PASS"
    assert evaluate([*final_race[:5], dict(final_race[5], t=25), final_race[6]], wire_final_race) == "FAIL"
    assert evaluate(final_race, [*wire_final_race[:2], dict(wire_final_race[2], text_zh="错误"),
                                  *wire_final_race[3:]]) == "FAIL"
    assert evaluate(final_race, [*wire_final_race[:2], dict(wire_final_race[2], text_zh=None),
                                  *wire_final_race[3:]]) == "BLOCKED"
    assert evaluate(final_race, wire) == "FAIL"
    assert evaluate([*final_race[:4], *final_race[5:]], wire_final_race) == "FAIL"
    ordinary_early_final = [events[1], events[2], dict(cue, stage="ws_received", type="caption",
                      text_zh="最终", t=25)]
    assert evaluate(ordinary_early_final, None) == "FAIL"
    assert evaluate(late_reset, [wire[0], *wire[2:]]) == "FAIL"
    assert evaluate(late_reset, None) == "BLOCKED"
    assert evaluate(late_reset[:4] + late_reset[5:], wire) == "FAIL"
    assert evaluate(late_reset, wire, missing_counts=True) == "BLOCKED"
    assert evaluate([*late_reset, dict(events[3], t=80, remove_reason="cleared")], wire) == "FAIL"
    assert evaluate([*late_reset, dict(events[2], t=60.7)], wire) == "FAIL"
    for index in (0, 4, 6):
        assert evaluate(events[:index] + events[index + 1:], wire) == "FAIL"
    assert evaluate(events[:5] + events[6:], wire) == "FAIL"
    assert evaluate([*events[:4], dict(events[4], epoch=4), *events[5:]], wire) == "FAIL"
    assert evaluate([*events[:5], dict(events[5], reason="length_limit"), events[6]], wire) == "FAIL"
    assert evaluate([*events[:3], dict(events[3], remove_reason="cleared"), *events[4:]], wire) == "FAIL"
    assert evaluate([*events, dict(events[2], t=55)], wire) == "FAIL"
    assert evaluate([*events[:6], dict(events[6], t=4000)], wire) == "FAIL"
    assert evaluate(events, None) == "BLOCKED"
    assert evaluate(events, wire, missing_counts=True) == "BLOCKED"
    assert evaluate([*events[:4], dict(events[4], t=None), *events[5:]], wire) == "BLOCKED"
    for index in (0, 1, 2, 3):
        assert evaluate(events, wire[:index] + wire[index + 1:]) == "FAIL"
    assert evaluate(events, [wire[0], dict(wire[1], request_id="other-request"), *wire[2:]]) == "FAIL"
    assert evaluate(events, [*wire[:2], dict(wire[2], session_id="other"), *wire[3:]]) == "FAIL"
    assert evaluate(events, [*wire[:2], dict(wire[2], seq=9), *wire[3:]]) == "FAIL"
    assert evaluate(events, [*wire[:2], dict(wire[2], reason=None), *wire[3:]]) == "BLOCKED"
    assert evaluate(events, [*wire[:2], dict(wire[2], t_monotonic_s=None), *wire[3:]]) == "BLOCKED"
    assert evaluate(events, [*wire[:2], dict(wire[2], t_monotonic_s=1.5), *wire[3:]]) == "FAIL"
    assert evaluate(events, [*wire[:3], dict(wire[3], t_monotonic_s=5.5), dict(wire[4], t_monotonic_s=5.6)]) == "FAIL"
    assert evaluate(events, [*wire[:3], dict(wire[4], t_monotonic_s=2.15), wire[3]]) == "FAIL"
