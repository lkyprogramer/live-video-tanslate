"""Unit tests for Stage 8 D-soak analyzer and zero-fake-green gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from p0.stage8_eval.analyze_soak import analyze_soak, parse_pure_bgm_intervals
from p0.stage8_eval.contracts import sha256_file

THRESHOLDS_PATH = (
    Path(__file__).resolve().parents[3]
    / "docs/live_video_translate_stage8_plan_20261126/templates/thresholds.proposed.json"
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _write_arm(
    base: Path,
    *,
    role: str = "candidate",
    duration_s: float = 0.0,
    duration_actual_s: float = 2700.0,
    current_time: float = 2700.0,
    total_frames: int = 81000,
    dropped_frames: int = 810,
    drop_per_seg: tuple[int, int, int] = (270, 270, 270),
    swap_series: list[float] | None = None,
    soak_interactive_s: int | None = None,
    wall_seconds: float = 2705.0,
    lifecycle: dict[str, Any] | None = None,
    model_rows: list[dict[str, Any]] | None = None,
    interactive_rows: list[dict[str, Any]] | None = None,
) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    th_sha = sha256_file(THRESHOLDS_PATH)
    params: dict[str, Any] = {"decoding": "hybrid"}
    if soak_interactive_s is not None:
        params["soak_interactive_s"] = soak_interactive_s
    manifest = {
        "schema_version": "stage8-manifest-v1",
        "template_only": False,
        "data": {"media_sha256": "media-ep01-sha"},
        "arm": {"arm_id": base.name, "baseline_role": role, "parameters": params},
        "thresholds": {"path": str(THRESHOLDS_PATH), "sha256": th_sha},
        "execution": {"mode": "chrome", "output_dir": str(base), "duration_s": duration_s},
    }
    (base / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    if lifecycle is None and role != "subtitles_off":
        lifecycle = {
            "new_disconnects": 0,
            "new_overloads": 0,
            "old_epoch_commits": 0,
            "silent_final_drops": 0,
            "out_of_order_final_accepts": 0,
            "duplicate_cue_terminals": 0,
            "protocol_decode_errors": 0,
            "backend_errors": 0,
            "ws_finals": 120,
            "dom_finals": 120,
            "drain_finished": True,
            "captured_pcm_frames": 40000,
        }
    summary = {
        "schema_version": "stage8-chrome-summary-v1",
        "result": {
            "wall_seconds": wall_seconds,
            "current_time": current_time,
            "ended": True,
            "duration_actual_s": duration_actual_s,
            "page_visible": True,
            "total_frames": total_frames,
            "dropped_frames": dropped_frames,
            "swap_growth_mib": 0.0,
            "resource_abort": False,
            "lifecycle": lifecycle if role != "subtitles_off" else None,
        },
    }
    (base / "chrome_run_summary.json").write_text(json.dumps(summary), encoding="utf-8")

    # Ticks at 899s, 1799s, 2700s
    d0, d1, d2 = drop_per_seg
    f_seg = total_frames // 3
    ticks = [
        {"t_ms": 1000, "media_time": 10.0, "total_frames": 300, "dropped_frames": 1},
        {"t_ms": 899000, "media_time": 899.0, "total_frames": f_seg, "dropped_frames": d0},
        {"t_ms": 1799000, "media_time": 1799.0, "total_frames": f_seg * 2, "dropped_frames": d0 + d1},
        {"t_ms": 2700000, "media_time": 2700.0, "total_frames": total_frames, "dropped_frames": d0 + d1 + d2},
    ]
    _write_jsonl(base / "playback_ticks.jsonl", ticks)

    swaps = swap_series if swap_series is not None else [0.0, 0.0, 0.0, 0.0]
    proc = [
        {
            "t_ms": 1000 + idx * 60000,
            "memory_pressure": 1,
            "swap_used_mib": sw,
            "srv_rss_mib": 2900.0 + idx,
            "chrome_rss_mib": 1400.0,
            "srv_cpu_pct": 50.0,
        }
        for idx, sw in enumerate(swaps)
    ]
    _write_jsonl(base / "proc_samples.jsonl", proc)

    if role != "subtitles_off":
        if model_rows is None:
            model_rows = [
                {"t": 10.0, "stage": "pcm_accepted", "session_id": "s1", "end_sample": 160000},
                {"t": 10.01, "stage": "vad_released", "session_id": "s1", "segment_id": 1, "end_sample": 160000},
                {"t": 10.02, "stage": "asr_start", "session_id": "s1", "segment_id": 1, "end_sample": 160000},
                {
                    "t": 10.06,
                    "stage": "asr_end",
                    "session_id": "s1",
                    "segment_id": 1,
                    "end_sample": 160000,
                    "text_ja": "はい。",
                    "asr_backend": "ane",
                    "ane_timings": {"total_ms": 40.0, "decode_ms": 12.0},
                },
                {"t": 10.07, "stage": "mt_start", "session_id": "s1", "segment_id": 1, "end_sample": 160000},
                {
                    "t": 10.22,
                    "stage": "mt_end",
                    "session_id": "s1",
                    "segment_id": 1,
                    "end_sample": 160000,
                    "text_zh": "好的。",
                    "stop_reason": "eos",
                    "reused_tokens": 120,
                    "valid": True,
                },
                {"t": 10.23, "stage": "ws_sent", "session_id": "s1", "segment_id": 1, "end_sample": 160000},
                # Simulate KV trim on segment 2
                {
                    "t": 20.22,
                    "stage": "mt_end",
                    "session_id": "s1",
                    "segment_id": 2,
                    "end_sample": 320000,
                    "text_zh": "明白了。",
                    "stop_reason": "eos",
                    "reused_tokens": 90,
                    "valid": True,
                },
            ]
        _write_jsonl(base / "model.jsonl", model_rows)

    if interactive_rows is not None:
        _write_jsonl(base / "interactive_events.jsonl", interactive_rows)
    return base


def _interactive_events() -> list[dict[str, Any]]:
    return [
        {"elapsed_s": 45.0, "action": "pause"},
        {"elapsed_s": 53.0, "action": "resume"},
        {"elapsed_s": 72.0, "action": "seek"},
        {"elapsed_s": 95.0, "action": "burst_seek"},
        {"elapsed_s": 122.0, "action": "src_switch"},
    ]


def _interactive_lifecycle(**overrides: Any) -> dict[str, Any]:
    lc = {
        "new_disconnects": 0,
        "client_closed_sessions": 7,
        "new_overloads": 0,
        "old_epoch_commits": 0,
        "hidden_finals": 0,
        "reset_interrupted_previews": 2,
        "silent_final_drops": 0,
        "out_of_order_final_accepts": 0,
        "duplicate_cue_terminals": 0,
        "protocol_decode_errors": 0,
        "backend_errors": 1,
        "busy_errors": 1,
        "non_busy_backend_errors": 0,
        "frame_errors": 0,
        "total_sessions": 8,
        "extension_stopped_with_error": False,
        "ws_finals": 40,
        "dom_finals": 40,
        "drain_finished": None,
        "captured_pcm_frames": 9000,
    }
    lc.update(overrides)
    return lc


def _fallback_model() -> list[dict[str, Any]]:
    return [
        {
            "t": 5.0,
            "stage": "asr_end",
            "session_id": "fb1",
            "segment_id": 1,
            "end_sample": 80000,
            "text_ja": "はい。",
            "asr_backend": "speech_cpp_gpu",
            "fallback_reason": "ane_assets_missing",
        }
    ]


def test_analyze_soak_passes_with_all_four_arms(tmp_path: Path):
    c45 = _write_arm(tmp_path / "candidate_45m", dropped_frames=810, drop_per_seg=(270, 270, 270))
    s45 = _write_arm(
        tmp_path / "subtitles_off_45m", role="subtitles_off", dropped_frames=729, drop_per_seg=(243, 243, 243)
    )
    inter = _write_arm(
        tmp_path / "interactive_10m",
        soak_interactive_s=600,
        wall_seconds=601.5,
        lifecycle=_interactive_lifecycle(),
        interactive_rows=_interactive_events(),
    )
    fb = _write_arm(
        tmp_path / "forced_fallback_60s",
        duration_s=60.0,
        duration_actual_s=60.05,
        current_time=60.05,
        total_frames=1800,
        dropped_frames=18,
        drop_per_seg=(18, 0, 0),
        wall_seconds=61.0,
        model_rows=_fallback_model(),
    )
    rep = analyze_soak(
        thresholds_path=THRESHOLDS_PATH,
        candidate_45m_dir=c45,
        subtitles_off_45m_dir=s45,
        interactive_10m_dir=inter,
        forced_fallback_60s_dir=fb,
    )
    assert rep["soak_verdict"] == "PASS"
    assert rep["drop_rate_comparison"]["overall_delta_pp"] == 0.1
    assert rep["drop_rate_comparison"]["segment_deltas_pp"] == {"0-15m": 0.1, "15-30m": 0.1, "30-45m": 0.1}
    assert rep["candidate_45m"]["model_summary"]["kv_trim_count"] == 1
    assert rep["candidate_45m"]["model_summary"]["segments"]["0-15m"]["queue_wait_p50_ms"] == 20.0


def test_analyze_soak_blocks_on_missing_subtitles_off_or_zero_frames(tmp_path: Path):
    c45 = _write_arm(tmp_path / "candidate_45m")
    s45_missing = tmp_path / "subtitles_off_45m"
    inter = _write_arm(
        tmp_path / "interactive_10m",
        soak_interactive_s=600,
        wall_seconds=601.0,
        lifecycle=_interactive_lifecycle(),
        interactive_rows=_interactive_events(),
    )
    rep = analyze_soak(
        thresholds_path=THRESHOLDS_PATH,
        candidate_45m_dir=c45,
        subtitles_off_45m_dir=s45_missing,
        interactive_10m_dir=inter,
    )
    assert rep["soak_verdict"] == "BLOCKED"
    assert "SUBTITLES_OFF_45M_MISSING_MANIFEST" in rep["reasons"]

    s45_zero = _write_arm(tmp_path / "subtitles_off_zero", role="subtitles_off", total_frames=0, dropped_frames=0)
    rep2 = analyze_soak(
        thresholds_path=THRESHOLDS_PATH,
        candidate_45m_dir=c45,
        subtitles_off_45m_dir=s45_zero,
        interactive_10m_dir=inter,
    )
    assert rep2["soak_verdict"] == "BLOCKED"
    assert "SUBTITLES_OFF_45M_ZERO_VIDEO_FRAMES" in rep2["reasons"]


def test_analyze_soak_fails_on_segment_drop_regression_or_sustained_swap_growth(tmp_path: Path):
    c45 = _write_arm(
        tmp_path / "candidate_45m",
        dropped_frames=1400,
        drop_per_seg=(270, 270, 860),  # 30-45m segment jumps > 2 pp
        swap_series=[0.0, 2.0, 5.0, 9.0],
    )
    s45 = _write_arm(
        tmp_path / "subtitles_off_45m", role="subtitles_off", dropped_frames=729, drop_per_seg=(243, 243, 243)
    )
    inter = _write_arm(
        tmp_path / "interactive_10m",
        soak_interactive_s=600,
        wall_seconds=601.0,
        lifecycle=_interactive_lifecycle(),
        interactive_rows=_interactive_events(),
    )
    rep = analyze_soak(
        thresholds_path=THRESHOLDS_PATH,
        candidate_45m_dir=c45,
        subtitles_off_45m_dir=s45,
        interactive_10m_dir=inter,
    )
    assert rep["soak_verdict"] == "FAIL"
    assert "SEGMENT_30-45m_DROP_RATE_DELTA_EXCEEDS_LIMIT" in rep["reasons"]
    assert "CANDIDATE_45M_SUSTAINED_SWAP_GROWTH" in rep["reasons"]


def test_analyze_soak_fails_on_interactive_faults_or_missing_fallback(tmp_path: Path):
    c45 = _write_arm(tmp_path / "candidate_45m")
    s45 = _write_arm(tmp_path / "subtitles_off_45m", role="subtitles_off")
    inter = _write_arm(
        tmp_path / "interactive_10m",
        soak_interactive_s=600,
        wall_seconds=601.0,
        lifecycle=_interactive_lifecycle(old_epoch_commits=1),
        interactive_rows=[e for e in _interactive_events() if e["action"] != "src_switch"],
    )
    fb = _write_arm(
        tmp_path / "forced_fallback_60s",
        duration_s=60.0,
        duration_actual_s=60.05,
        current_time=60.05,
        total_frames=1800,
        dropped_frames=18,
        drop_per_seg=(18, 0, 0),
        wall_seconds=61.0,
    )
    rep = analyze_soak(
        thresholds_path=THRESHOLDS_PATH,
        candidate_45m_dir=c45,
        subtitles_off_45m_dir=s45,
        interactive_10m_dir=inter,
        forced_fallback_60s_dir=fb,
    )
    assert rep["soak_verdict"] == "FAIL"
    assert "INTERACTIVE_MISSING_ACTION_SRC_SWITCH" in rep["reasons"]
    assert "INTERACTIVE_LC_OLD_EPOCH_COMMITS" in rep["reasons"]
    assert "FORCED_FALLBACK_NOT_OBSERVED" in rep["reasons"]


def test_parse_pure_bgm_intervals_ignores_sung_lyrics(tmp_path: Path):
    srt = tmp_path / "ep.srt"
    srt.write_text(
        "1\n00:00:55,055 --> 00:01:22,583\n♪～\n\n"
        "2\n00:44:14,000 --> 00:44:20,000\n♪ においが街を\n\n",
        encoding="utf-8",
    )
    intervals = parse_pure_bgm_intervals(srt)
    assert len(intervals) == 1
    assert intervals[0] == (55.055, 82.583)


def test_analyze_soak_zero_fake_green_role_missing_and_bgm_gates(tmp_path: Path):
    # 1. Duplicate/wrong baseline_role across 45m arms must FAIL (not pass self-comparison)
    c45 = _write_arm(tmp_path / "candidate_45m")
    s45_dup = _write_arm(tmp_path / "subtitles_off_dup", role="candidate")
    inter = _write_arm(
        tmp_path / "interactive_10m",
        soak_interactive_s=600,
        wall_seconds=601.0,
        lifecycle=_interactive_lifecycle(silent_final_drops=1),
        interactive_rows=_interactive_events(),
    )
    fb_missing_lc = _write_arm(
        tmp_path / "forced_fallback_missing",
        duration_s=60.0,
        duration_actual_s=60.05,
        current_time=60.05,
        total_frames=1800,
        dropped_frames=18,
        drop_per_seg=(18, 0, 0),
        wall_seconds=61.0,
        lifecycle={
            "ws_finals": 18,
            "dom_finals": 18,
            "silent_final_drops": None,
            "backend_errors": 0,
            "drain_finished": True,
        },
        model_rows=_fallback_model(),
    )
    rep = analyze_soak(
        thresholds_path=THRESHOLDS_PATH,
        candidate_45m_dir=c45,
        subtitles_off_45m_dir=s45_dup,
        interactive_10m_dir=inter,
        forced_fallback_60s_dir=fb_missing_lc,
    )
    assert "SUBTITLES_OFF_45M_WRONG_BASELINE_ROLE" in rep["reasons"]
    assert "DUPLICATE_BASELINE_ROLE_45M" in rep["reasons"]
    assert "INTERACTIVE_LC_SILENT_FINAL_DROPS" in rep["reasons"]
    assert "FORCED_FALLBACK_MISSING_LC_SILENT_FINAL_DROPS" in rep["reasons"]
    assert rep["soak_verdict"] == "FAIL"

    # 1b. Missing lifecycle field alone must yield BLOCKED (zero fake-green)
    s45_ok = _write_arm(tmp_path / "subtitles_off_ok", role="subtitles_off")
    inter_ok = _write_arm(
        tmp_path / "interactive_ok",
        soak_interactive_s=600,
        wall_seconds=601.0,
        lifecycle=_interactive_lifecycle(),
        interactive_rows=_interactive_events(),
    )
    rep_blocked = analyze_soak(
        thresholds_path=THRESHOLDS_PATH,
        candidate_45m_dir=c45,
        subtitles_off_45m_dir=s45_ok,
        interactive_10m_dir=inter_ok,
        forced_fallback_60s_dir=fb_missing_lc,
    )
    assert "FORCED_FALLBACK_MISSING_LC_SILENT_FINAL_DROPS" in rep_blocked["reasons"]
    assert rep_blocked["soak_verdict"] == "BLOCKED"

    # 2. Pure-BGM ASR hallucination inside interval fails LIVE_BGM_ASR_HALLUCINATION
    fb_ok = _write_arm(
        tmp_path / "fb_ok",
        duration_s=60.0,
        duration_actual_s=60.05,
        current_time=60.05,
        total_frames=1800,
        dropped_frames=18,
        drop_per_seg=(18, 0, 0),
        wall_seconds=61.0,
        model_rows=_fallback_model(),
    )
    c45_bgm_hallu = _write_arm(
        tmp_path / "c45_bgm",
        model_rows=[
            {"t": 60.0, "stage": "asr_end", "session_id": "s1", "segment_id": 1, "start_sample": 60 * 16000, "end_sample": 63 * 16000, "text_ja": "幻聴。", "asr_backend": "ane", "ane_timings": {"total_ms": 40.0, "decode_ms": 10.0}},
            {"t": 60.2, "stage": "mt_end", "session_id": "s1", "segment_id": 1, "end_sample": 63 * 16000, "text_zh": "幻觉。", "stop_reason": "eos", "reused_tokens": 100, "valid": True},
            {"t": 60.21, "stage": "ws_sent", "session_id": "s1", "segment_id": 1, "end_sample": 63 * 16000},
        ],
    )
    srt = tmp_path / "bgm.srt"
    srt.write_text("1\n00:00:55,000 --> 00:01:22,000\n♪～\n", encoding="utf-8")
    rep_bgm = analyze_soak(
        thresholds_path=THRESHOLDS_PATH,
        candidate_45m_dir=c45_bgm_hallu,
        subtitles_off_45m_dir=s45_ok,
        interactive_10m_dir=inter_ok,
        forced_fallback_60s_dir=fb_ok,
        bgm_srt_path=srt,
        require_forced_fallback=True,
    )
    assert rep_bgm["soak_verdict"] == "FAIL"
    assert "LIVE_BGM_ASR_HALLUCINATION" in rep_bgm["reasons"]
