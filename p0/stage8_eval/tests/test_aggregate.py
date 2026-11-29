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
    cdp_rows: list[dict] | None = None,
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
    if cdp_rows is not None:
        (d / "cdp_diagnostics.jsonl").write_text(
            "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in cdp_rows), encoding="utf-8"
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
    # Legacy probe output is retained, but does not establish a visibility delta.
    assert rep["comparison"]["dom_shrink_flickers_delta"] is None
    assert rep["comparison"]["dom_streaming_erased_chars_delta"] is None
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


def _cue(stage, t, seq, text, *, epoch=1, session_id="stream", kind="final",
         previous=None, **extra):
    if previous is not None:
        extra.update(previous_kind=previous[0], previous_text_zh=previous[1])
    return dict(stage=stage, t=t, seq=seq, text_zh=text, epoch=epoch,
                session_id=session_id, kind=kind, **extra)


def test_visibility_distinguishes_identical_finals_and_previous_line_expiry(tmp_path):
    run = _make_run_dir(
        tmp_path, "candidate", role="candidate",
        dom_events=[{"text_zh": "好的"}],  # Old probe deduped the two captions.
        cdp_rows=[
            _cue("dom_visible", 1, 1, "好的"),
            _cue("dom_visible", 2, 2, "好的"),
            _cue("dom_removed", 3, 1, "好的", remove_reason="dwell_expired"),
        ],
    )
    report = summarize_chrome_run_dir(run)
    dom = report["cdp_diagnostics"]
    assert report["dom_events"]["final"] == 1
    assert dom["dom_kind_counts"]["final"] == 2
    assert dom["dom_removed"] == 1
    assert dom["dom_remove_reasons"] == {"dwell_expired": 1}
    assert dom["streaming_shrink_flickers"] == 0
    assert dom["streaming_erased_chars"] == 0


def test_ab_uses_only_same_cue_visible_updates(tmp_path):
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text("{}", encoding="utf-8")
    shared = [
        _cue("dom_visible", 10, 1, "长句子", kind="preview"),
        _cue("dom_visible", 20, 1, "短", epoch=2, kind="preview"),
        _cue("dom_visible", 30, 1, "字", session_id="other", kind="preview"),
        _cue("dom_update", 40, 1, "字", session_id="other", previous=("preview", "字")),
        _cue("dom_removed", 50, 1, "长句子", kind="preview", remove_reason="cleared"),
        _cue("dom_visible", 60, 1, "新"),
    ]
    dep = _make_run_dir(
        tmp_path, "deployed", role="deployed", dom_events=[],
        cdp_rows=shared[:1] + [
            _cue("dom_update", 15, 1, "长", kind="final_token_stream",
                 previous=("preview", "长句子")),
        ] + shared[1:4] + [
            _cue("dom_removed", 50, 1, "长", kind="final_token_stream", remove_reason="cleared"),
            shared[-1],
        ],
    )
    cand = _make_run_dir(tmp_path, "candidate", role="candidate", dom_events=[], cdp_rows=shared)
    rep = aggregate_runs([dep, cand], None, None, thresholds)
    assert rep["comparison"]["dom_flicker_source"] == "cdp_raf_cue_visibility_v1"
    assert rep["comparison"]["dom_shrink_flickers_delta"] == -1
    assert rep["comparison"]["dom_streaming_erased_chars_delta"] == -2
    diag = rep["roles"]["candidate"]["cdp_diagnostics"]
    assert diag["preview_to_final_median_ms"] == 10
    assert diag["total_erased_chars"] == 0


@pytest.mark.parametrize("bad_rows", [
    [],
    [{"stage": "ws_received", "type": "caption_delta", "delta_kind": "preview"}],
    [_cue("dom_visible", 1, 1, "孤立预览", kind="preview")],
    [_cue("dom_update", 1, 1, "好")],  # Trace began after the cue became visible.
    [_cue("dom_visible", 1, 1, "好", session_id="")],
    [
        _cue("dom_visible", 1, 1, "长句子", kind="preview"),
        # The final row tells us an intermediate update was lost.
        _cue("dom_update", 3, 1, "长句子", previous=("final_token_stream", "长")),
        _cue("dom_visible", 4, 2, "好"),
    ],
    [
        _cue("dom_visible", 1, 1, "长句子", kind="preview"),
        _cue("dom_removed", 3, 1, "长", kind="final_token_stream", remove_reason="cleared"),
        _cue("dom_visible", 4, 2, "好"),
    ],
])
def test_ab_missing_or_unusable_visibility_stays_unknown(tmp_path, bad_rows):
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text("{}", encoding="utf-8")
    legacy_rows = [{"text_zh": "好"}]
    dep = _make_run_dir(tmp_path, "deployed", role="deployed", dom_events=legacy_rows,
                        cdp_rows=[_cue("dom_visible", 1, 1, "好")])
    cand = _make_run_dir(tmp_path, "candidate", role="candidate", dom_events=legacy_rows,
                         cdp_rows=bad_rows)
    rep = aggregate_runs([dep, cand], None, None, thresholds)
    assert rep["comparison"]["dom_shrink_flickers_delta"] is None
    assert rep["comparison"]["dom_streaming_erased_chars_delta"] is None
