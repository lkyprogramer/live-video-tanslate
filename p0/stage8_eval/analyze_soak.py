"""Stage 8 D-soak (45m + 10m interactive + forced ANE fallback) analyzer and strict gate evaluator."""

from __future__ import annotations

import argparse
from bisect import bisect_left
import json
from pathlib import Path
import re
from statistics import median
from typing import Any

from p0.stage8_eval.contracts import load_manifest, sha256_file
from p0.stage8_eval.score import nearest_rank_quantile

_SRT_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)
_PURE_BGM_STRIP_RE = re.compile(r"[\s\u3000♪♫♬～〜・。、…「」『』（）()]+")
_MUSIC_NOTE_RE = re.compile(r"[♪♫♬]")
_SEGMENTS = (("0-15m", 0.0, 900.0), ("15-30m", 900.0, 1800.0), ("30-45m", 1800.0, float("inf")))
_PRECEDENCE = {"FAIL": 2, "BLOCKED": 1, "PASS": 0}


def _worst_verdict(verdicts: list[str]) -> str:
    return max(verdicts, key=lambda v: _PRECEDENCE[v]) if verdicts else "BLOCKED"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _media_bucket(media_time_s: float) -> str:
    if media_time_s < 900.0:
        return "0-15m"
    if media_time_s < 1800.0:
        return "15-30m"
    return "30-45m"


def compute_drop_segments(
    ticks: list[dict[str, Any]],
    summary_result: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Compute overall and 3-segment (0-15m/15-30m/30-45m) video drop rates."""
    total_frames = summary_result.get("total_frames")
    dropped_frames = summary_result.get("dropped_frames")
    overall: dict[str, Any] = {
        "total_frames": total_frames,
        "dropped_frames": dropped_frames,
        "drop_rate_pct": (
            round((float(dropped_frames) / float(total_frames)) * 100.0, 3)
            if isinstance(total_frames, (int, float))
            and isinstance(dropped_frames, (int, float))
            and total_frames > 0
            and dropped_frames >= 0
            else None
        ),
    }

    last_before_900: tuple[int, int] | None = None
    last_before_1800: tuple[int, int] | None = None
    has_1800_plus = False
    for row in ticks:
        mt = row.get("media_time")
        tf = row.get("total_frames")
        df = row.get("dropped_frames")
        if not isinstance(mt, (int, float)) or not isinstance(tf, (int, float)) or not isinstance(df, (int, float)):
            continue
        pair = (int(tf), int(df))
        if mt < 900.0:
            last_before_900 = pair
        elif mt < 1800.0:
            last_before_1800 = pair
        else:
            has_1800_plus = True

    segments: dict[str, dict[str, Any]] = {}
    prev = (0, 0)
    boundaries: list[tuple[str, tuple[int, int] | None]] = [
        ("0-15m", last_before_900),
        ("15-30m", last_before_1800),
        (
            "30-45m",
            (int(total_frames), int(dropped_frames))
            if has_1800_plus and isinstance(total_frames, (int, float)) and isinstance(dropped_frames, (int, float))
            else None,
        ),
    ]
    for label, end_pair in boundaries:
        if end_pair is None:
            segments[label] = {"frames": None, "dropped": None, "drop_rate_pct": None}
            continue
        df_frames = end_pair[0] - prev[0]
        df_dropped = end_pair[1] - prev[1]
        prev = end_pair
        if df_frames <= 0 or df_dropped < 0:
            segments[label] = {"frames": df_frames, "dropped": df_dropped, "drop_rate_pct": None}
        else:
            segments[label] = {
                "frames": df_frames,
                "dropped": df_dropped,
                "drop_rate_pct": round((df_dropped / df_frames) * 100.0, 3),
            }
    return {"overall": overall, "segments": segments}


def _has_consecutive_growth(
    series_by_bucket: dict[int, float],
    consec_growth: int,
    *,
    min_total_delta: float = 0.0,
    min_last_value: float | None = None,
) -> bool:
    """Return True if consec_growth adjacent bucket indices show strictly increasing values."""
    if consec_growth <= 0 or len(series_by_bucket) < consec_growth:
        return False
    idxs = sorted(series_by_bucket)
    for i in range(len(idxs) - consec_growth + 1):
        win_idxs = idxs[i : i + consec_growth]
        if any(win_idxs[k] != win_idxs[0] + k for k in range(consec_growth)):
            continue
        win = [series_by_bucket[k] for k in win_idxs]
        if (
            all(win[j] < win[j + 1] for j in range(len(win) - 1))
            and (win[-1] - win[0]) > min_total_delta
            and (min_last_value is None or win[-1] > min_last_value)
        ):
            return True
    return False


def summarize_proc_buckets(
    samples: list[dict[str, Any]],
    *,
    bucket_s: int = 60,
    consec_growth: int = 3,
    yellow_or_red_stop_s: float = 10.0,
) -> dict[str, Any]:
    """Aggregate proc_samples.jsonl into 60s buckets and check sustained swap/pressure trends."""
    if not samples:
        return {
            "sample_count": 0,
            "buckets": [],
            "sustained_swap_growth": None,
            "sustained_memory_pressure": None,
            "max_pressure_duration_s": None,
            "max_memory_pressure": None,
            "srv_peak_rss_mib": None,
            "chrome_peak_rss_mib": None,
        }
    t0_ms = float(samples[0].get("t_ms", 0.0))
    by_bucket: dict[int, list[dict[str, Any]]] = {}
    pressure_sample_count = 0
    pressure_start_ms: float | None = None
    max_pressure_duration_s = 0.0
    max_pressure_seen = 0
    all_srv_rss: list[float] = []
    all_chrome_rss: list[float] = []
    for row in samples:
        t_ms = float(row.get("t_ms", t0_ms))
        b = max(0, int((t_ms - t0_ms) // (bucket_s * 1000.0)))
        by_bucket.setdefault(b, []).append(row)
        mp = row.get("memory_pressure")
        if type(mp) is int:
            pressure_sample_count += 1
            max_pressure_seen = max(max_pressure_seen, mp)
            if mp > 1:
                if pressure_start_ms is None:
                    pressure_start_ms = t_ms
                else:
                    max_pressure_duration_s = max(
                        max_pressure_duration_s,
                        max(0.0, t_ms - pressure_start_ms) / 1000.0,
                    )
            else:
                pressure_start_ms = None
        if isinstance(row.get("srv_rss_mib"), (int, float)):
            all_srv_rss.append(float(row["srv_rss_mib"]))
        if isinstance(row.get("chrome_rss_mib"), (int, float)):
            all_chrome_rss.append(float(row["chrome_rss_mib"]))

    buckets: list[dict[str, Any]] = []
    swap_by_bucket: dict[int, float] = {}
    for idx in sorted(by_bucket):
        rows = by_bucket[idx]
        srv_rss = [float(r["srv_rss_mib"]) for r in rows if isinstance(r.get("srv_rss_mib"), (int, float))]
        chr_rss = [float(r["chrome_rss_mib"]) for r in rows if isinstance(r.get("chrome_rss_mib"), (int, float))]
        swaps = [float(r["swap_used_mib"]) for r in rows if isinstance(r.get("swap_used_mib"), (int, float))]
        cpus = [float(r["srv_cpu_pct"]) for r in rows if isinstance(r.get("srv_cpu_pct"), (int, float))]
        mps = [int(r["memory_pressure"]) for r in rows if type(r.get("memory_pressure")) is int]
        swap_max = max(swaps) if swaps else None
        if swap_max is not None:
            swap_by_bucket[idx] = swap_max
        buckets.append(
            {
                "bucket_idx": idx,
                "start_s": idx * bucket_s,
                "end_s": (idx + 1) * bucket_s,
                "samples": len(rows),
                "srv_rss_max_mib": round(max(srv_rss), 1) if srv_rss else None,
                "srv_rss_median_mib": round(median(srv_rss), 1) if srv_rss else None,
                "chrome_rss_max_mib": round(max(chr_rss), 1) if chr_rss else None,
                "chrome_rss_median_mib": round(median(chr_rss), 1) if chr_rss else None,
                "swap_used_max_mib": round(swap_max, 2) if swap_max is not None else None,
                "max_memory_pressure": max(mps) if mps else None,
                "srv_cpu_mean_pct": round(sum(cpus) / len(cpus), 1) if cpus else None,
                "srv_cpu_max_pct": round(max(cpus), 1) if cpus else None,
            }
        )

    sustained_swap_growth = (
        _has_consecutive_growth(swap_by_bucket, consec_growth, min_total_delta=1.0)
        if swap_by_bucket
        else None
    )
    sustained_memory_pressure = (
        (max_pressure_duration_s >= float(yellow_or_red_stop_s))
        if pressure_sample_count > 0
        else None
    )

    return {
        "sample_count": len(samples),
        "buckets": buckets,
        "sustained_swap_growth": sustained_swap_growth,
        "sustained_memory_pressure": sustained_memory_pressure,
        "max_pressure_duration_s": round(max_pressure_duration_s, 3) if pressure_sample_count > 0 else None,
        "max_memory_pressure": max_pressure_seen if pressure_sample_count > 0 else None,
        "srv_peak_rss_mib": round(max(all_srv_rss), 1) if all_srv_rss else None,
        "chrome_peak_rss_mib": round(max(all_chrome_rss), 1) if all_chrome_rss else None,
    }


def summarize_model_soak(
    rows: list[dict[str, Any]],
    *,
    bucket_s: int = 60,
    consec_growth: int = 3,
) -> dict[str, Any]:
    """Summarize session-isolated model.jsonl metrics by 15m segment and 60s queue-wait buckets."""
    if not rows:
        return {
            "event_count": 0,
            "sessions": [],
            "segments": {},
            "queue_buckets": [],
            "sustained_queue_growth": None,
            "kv_trim_count": 0,
            "max_reused_tokens": 0,
            "max_consecutive_mt_turns": 0,
            "asr_backends": {},
            "fallback_reasons": {},
            "bgm_filtered_total": 0,
            "length_limit_total": 0,
            "mt_valid_total": 0,
            "ws_sent_total": 0,
        }

    t_first = min(float(r["t"]) for r in rows if isinstance(r.get("t"), (int, float)))
    pcm_samples_by_sid: dict[str, list[int]] = {}
    pcm_times_by_sid: dict[str, list[float]] = {}
    vad_rel_by_sid: dict[str, dict[int, float]] = {}
    asr_q_by_sid: dict[str, dict[int, float]] = {}
    asr_start_by_sid: dict[str, dict[int, float]] = {}
    asr_end_by_sid: dict[str, dict[int, float]] = {}
    mt_start_by_sid: dict[str, dict[int, float]] = {}

    seg_stats: dict[str, dict[str, Any]] = {
        label: {
            "asr_total_ms": [],
            "asr_decode_ms": [],
            "mt_ms": [],
            "seg_end_to_ws_ms": [],
            "queue_wait_ms": [],
            "bgm_filtered_count": 0,
            "length_limit_count": 0,
            "ws_sent_count": 0,
            "mt_valid_count": 0,
        }
        for label, _, _ in _SEGMENTS
    }
    queue_by_bucket: dict[int, list[float]] = {}

    sessions_seen: set[str] = set()
    prev_reused_by_sid: dict[str, int] = {}
    kv_trim_count = 0
    max_reused_tokens = 0
    mt_count_by_sid: dict[str, int] = {}
    asr_backends: dict[str, int] = {}
    fallback_reasons: dict[str, int] = {}
    bgm_filtered_total = 0
    length_limit_total = 0
    mt_valid_total = 0
    ws_sent_total = 0

    for ev in rows:
        st = ev.get("stage")
        t = ev.get("t")
        if not isinstance(t, (int, float)):
            continue
        t_f = float(t)
        sid = str(ev.get("session_id") or "")
        if sid:
            sessions_seen.add(sid)

        if st == "pcm_accepted":
            en = int(ev.get("end_sample", 0))
            pcm_samples_by_sid.setdefault(sid, []).append(en)
            pcm_times_by_sid.setdefault(sid, []).append(t_f)
            continue

        seg_id = ev.get("segment_id")
        end_sample = ev.get("end_sample")
        bucket = _media_bucket(float(end_sample) / 16000.0) if isinstance(end_sample, (int, float)) else "0-15m"

        if st == "vad_released" and seg_id is not None:
            vad_rel_by_sid.setdefault(sid, {})[int(seg_id)] = t_f
        elif st == "asr_start" and seg_id is not None:
            s_id = int(seg_id)
            asr_start_by_sid.setdefault(sid, {})[s_id] = t_f
            vr = vad_rel_by_sid.get(sid, {}).get(s_id)
            if vr is not None:
                asr_q_by_sid.setdefault(sid, {})[s_id] = max(0.0, (t_f - vr) * 1000.0)
        elif st == "asr_end" and seg_id is not None:
            s_id = int(seg_id)
            asr_end_by_sid.setdefault(sid, {})[s_id] = t_f
            ab = ev.get("asr_backend")
            if isinstance(ab, str) and ab:
                asr_backends[ab] = asr_backends.get(ab, 0) + 1
            fr = ev.get("fallback_reason")
            if isinstance(fr, str) and fr:
                fallback_reasons[fr] = fallback_reasons.get(fr, 0) + 1
            if ev.get("bgm_filtered") or ev.get("mt_skipped") == "bgm_low_speech_prob":
                bgm_filtered_total += 1
                seg_stats[bucket]["bgm_filtered_count"] += 1
            if ev.get("mt_skipped") or not ev.get("text_ja"):
                asr_q = asr_q_by_sid.get(sid, {}).get(s_id)
                if asr_q is not None:
                    seg_stats[bucket]["queue_wait_ms"].append(round(asr_q, 2))
                    qb = max(0, int((t_f - t_first) // bucket_s))
                    queue_by_bucket.setdefault(qb, []).append(round(asr_q, 2))
            timings = ev.get("ane_timings")
            if isinstance(timings, dict) and isinstance(timings.get("total_ms"), (int, float)):
                seg_stats[bucket]["asr_total_ms"].append(float(timings["total_ms"]))
                if isinstance(timings.get("decode_ms"), (int, float)):
                    seg_stats[bucket]["asr_decode_ms"].append(float(timings["decode_ms"]))
            else:
                a0 = asr_start_by_sid.get(sid, {}).get(s_id)
                if a0 is not None:
                    seg_stats[bucket]["asr_total_ms"].append(round((t_f - a0) * 1000.0, 2))
        elif st == "mt_start" and seg_id is not None:
            s_id = int(seg_id)
            mt_start_by_sid.setdefault(sid, {})[s_id] = t_f
            ae = asr_end_by_sid.get(sid, {}).get(s_id)
            if ae is not None:
                mt_q = max(0.0, (t_f - ae) * 1000.0)
                total_q = mt_q + asr_q_by_sid.get(sid, {}).get(s_id, 0.0)
                seg_stats[bucket]["queue_wait_ms"].append(round(total_q, 2))
                qb = max(0, int((t_f - t_first) // bucket_s))
                queue_by_bucket.setdefault(qb, []).append(round(total_q, 2))
        elif st == "mt_end" and seg_id is not None:
            s_id = int(seg_id)
            m0 = mt_start_by_sid.get(sid, {}).get(s_id)
            if m0 is not None:
                seg_stats[bucket]["mt_ms"].append(round((t_f - m0) * 1000.0, 2))
            if ev.get("stop_reason") == "length_limit":
                length_limit_total += 1
                seg_stats[bucket]["length_limit_count"] += 1
            if ev.get("valid") is not False and ev.get("text_zh"):
                mt_valid_total += 1
                seg_stats[bucket]["mt_valid_count"] += 1
            mt_count_by_sid[sid] = mt_count_by_sid.get(sid, 0) + 1
            rt = ev.get("reused_tokens")
            if isinstance(rt, int):
                max_reused_tokens = max(max_reused_tokens, rt)
                if sid in prev_reused_by_sid and rt < prev_reused_by_sid[sid]:
                    kv_trim_count += 1
                prev_reused_by_sid[sid] = rt
        elif st == "ws_sent":
            ws_sent_total += 1
            seg_stats[bucket]["ws_sent_count"] += 1
            if isinstance(end_sample, (int, float)):
                samples_list = pcm_samples_by_sid.get(sid, [])
                times_list = pcm_times_by_sid.get(sid, [])
                idx = bisect_left(samples_list, int(end_sample))
                if idx < len(times_list):
                    seg_stats[bucket]["seg_end_to_ws_ms"].append(round((t_f - times_list[idx]) * 1000.0, 2))

    formatted_segments: dict[str, dict[str, Any]] = {}
    for label, _, _ in _SEGMENTS:
        st_data = seg_stats[label]
        formatted_segments[label] = {
            "asr_total_p50_ms": nearest_rank_quantile(st_data["asr_total_ms"], 0.50),
            "asr_total_p95_ms": nearest_rank_quantile(st_data["asr_total_ms"], 0.95),
            "asr_decode_p50_ms": nearest_rank_quantile(st_data["asr_decode_ms"], 0.50),
            "asr_decode_p95_ms": nearest_rank_quantile(st_data["asr_decode_ms"], 0.95),
            "mt_p50_ms": nearest_rank_quantile(st_data["mt_ms"], 0.50),
            "mt_p95_ms": nearest_rank_quantile(st_data["mt_ms"], 0.95),
            "seg_end_to_ws_p50_ms": nearest_rank_quantile(st_data["seg_end_to_ws_ms"], 0.50),
            "seg_end_to_ws_p95_ms": nearest_rank_quantile(st_data["seg_end_to_ws_ms"], 0.95),
            "queue_wait_p50_ms": nearest_rank_quantile(st_data["queue_wait_ms"], 0.50),
            "queue_wait_p95_ms": nearest_rank_quantile(st_data["queue_wait_ms"], 0.95),
            "bgm_filtered_count": st_data["bgm_filtered_count"],
            "length_limit_count": st_data["length_limit_count"],
            "mt_valid_count": st_data["mt_valid_count"],
            "ws_sent_count": st_data["ws_sent_count"],
        }

    queue_buckets: list[dict[str, Any]] = []
    q_p50_by_bucket: dict[int, float] = {}
    for idx in sorted(queue_by_bucket):
        vals = queue_by_bucket[idx]
        p50 = nearest_rank_quantile(vals, 0.50)
        p95 = nearest_rank_quantile(vals, 0.95)
        if p50 is not None:
            q_p50_by_bucket[idx] = p50
        queue_buckets.append(
            {
                "bucket_idx": idx,
                "start_s": idx * bucket_s,
                "end_s": (idx + 1) * bucket_s,
                "count": len(vals),
                "queue_wait_p50_ms": p50,
                "queue_wait_p95_ms": p95,
            }
        )

    sustained_queue_growth = _has_consecutive_growth(
        q_p50_by_bucket, consec_growth, min_last_value=500.0
    )

    return {
        "event_count": len(rows),
        "sessions": sorted(sessions_seen),
        "segments": formatted_segments,
        "queue_buckets": queue_buckets,
        "sustained_queue_growth": sustained_queue_growth,
        "kv_trim_count": kv_trim_count,
        "max_reused_tokens": max_reused_tokens,
        "max_consecutive_mt_turns": max(mt_count_by_sid.values(), default=0),
        "asr_backends": asr_backends,
        "fallback_reasons": fallback_reasons,
        "bgm_filtered_total": bgm_filtered_total,
        "length_limit_total": length_limit_total,
        "mt_valid_total": mt_valid_total,
        "ws_sent_total": ws_sent_total,
    }


def parse_pure_bgm_intervals(srt_path: Path) -> list[tuple[float, float]]:
    """Extract pure music-only ('♪'/'～') cue intervals from Japanese SRT."""
    if not srt_path.is_file():
        return []
    blocks = re.split(r"\r?\n\r?\n+", srt_path.read_text(encoding="utf-8", errors="replace").strip())
    raw: list[tuple[float, float]] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 3:
            continue
        m = _SRT_TIME_RE.search(lines[1])
        if not m:
            continue
        body = " ".join(lines[2:])
        if not _MUSIC_NOTE_RE.search(body):
            continue
        if _PURE_BGM_STRIP_RE.sub("", body) != "":
            continue
        t0 = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000.0
        t1 = int(m.group(5)) * 3600 + int(m.group(6)) * 60 + int(m.group(7)) + int(m.group(8)) / 1000.0
        if t1 > t0:
            raw.append((t0, t1))
    merged: list[tuple[float, float]] = []
    for t0, t1 in sorted(raw):
        if merged and t0 - merged[-1][1] <= 0.5:
            merged[-1] = (merged[-1][0], max(merged[-1][1], t1))
        else:
            merged.append((t0, t1))
    return merged


def _observe_live_bgm(
    bgm_intervals: list[tuple[float, float]],
    model_rows: list[dict[str, Any]],
    dom_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    if not bgm_intervals:
        return {"interval_count": 0, "total_duration_s": 0.0, "asr_nonempty_in_bgm": [], "dom_finals_in_bgm": [], "bgm_filtered_in_bgm": 0}
    total_dur = round(sum(t1 - t0 for t0, t1 in bgm_intervals), 2)

    def _in_strict_bgm(mt_s: float) -> bool:
        return any(t0 + 1.0 <= mt_s <= t1 - 0.5 for t0, t1 in bgm_intervals)

    asr_hits: list[dict[str, Any]] = []
    bgm_filtered_hits = 0
    for ev in model_rows:
        if ev.get("stage") != "asr_end":
            continue
        es = ev.get("end_sample")
        if not isinstance(es, (int, float)):
            continue
        mt_s = float(es) / 16000.0
        if not _in_strict_bgm(mt_s):
            continue
        if ev.get("bgm_filtered") or ev.get("mt_skipped") == "bgm_low_speech_prob":
            bgm_filtered_hits += 1
        elif ev.get("text_ja"):
            asr_hits.append({"media_time_s": round(mt_s, 2), "text_ja": ev.get("text_ja")})

    dom_hits: list[dict[str, Any]] = []
    for ev in dom_rows:
        if ev.get("is_status") or ev.get("is_streaming") or not ev.get("text_zh"):
            continue
        mt_s = ev.get("media_time_mut")
        if isinstance(mt_s, (int, float)) and _in_strict_bgm(float(mt_s)):
            dom_hits.append({"media_time_s": round(float(mt_s), 2), "text_zh": ev.get("text_zh")})

    return {
        "interval_count": len(bgm_intervals),
        "total_duration_s": total_dur,
        "asr_nonempty_in_bgm": asr_hits,
        "dom_finals_in_bgm": dom_hits,
        "bgm_filtered_in_bgm": bgm_filtered_hits,
    }


def _check_arm_identity(
    name: str,
    run_dir: Path,
    *,
    thresholds_sha: str,
    swap_limit_mib: float,
    expected_role: str | None = None,
    forbidden_role: str | None = None,
    require_ended: bool = True,
) -> tuple[str, list[str], dict[str, Any] | None, dict[str, Any] | None]:
    manifest_p = run_dir / "manifest.json"
    summary_p = run_dir / "chrome_run_summary.json"
    if not manifest_p.is_file():
        return "BLOCKED", [f"{name.upper()}_MISSING_MANIFEST"], None, None
    manifest = load_manifest(manifest_p)
    summary = _read_json(summary_p)
    if not summary or not isinstance(summary.get("result"), dict):
        return "BLOCKED", [f"{name.upper()}_MISSING_SUMMARY"], manifest, None

    if manifest.get("template_only") is not False:
        code = "BLOCKED" if manifest.get("template_only") is None else "FAIL"
        return code, [f"{name.upper()}_TEMPLATE_ONLY_MANIFEST"], manifest, summary
    role = (manifest.get("arm") or {}).get("baseline_role")
    if not isinstance(role, str) or not role:
        return "BLOCKED", [f"{name.upper()}_MISSING_BASELINE_ROLE"], manifest, summary
    if (expected_role is not None and role != expected_role) or (forbidden_role is not None and role == forbidden_role):
        return "FAIL", [f"{name.upper()}_WRONG_BASELINE_ROLE"], manifest, summary

    res = summary["result"]
    if (manifest.get("thresholds") or {}).get("sha256") != thresholds_sha:
        return "FAIL", [f"{name.upper()}_THRESHOLDS_SHA_MISMATCH"], manifest, summary
    if res.get("resource_abort") is not False:
        code = "BLOCKED" if res.get("resource_abort") is None else "FAIL"
        return code, [f"{name.upper()}_RESOURCE_ABORT"], manifest, summary
    swap_val = res.get("swap_growth_mib")
    if not isinstance(swap_val, (int, float)):
        return "BLOCKED", [f"{name.upper()}_MISSING_SWAP_GROWTH"], manifest, summary
    if float(swap_val) > swap_limit_mib:
        return "FAIL", [f"{name.upper()}_SWAP_EXCEEDED"], manifest, summary
    if res.get("page_visible") is not True:
        return "FAIL", [f"{name.upper()}_PAGE_HIDDEN"], manifest, summary
    tf = res.get("total_frames")
    if not isinstance(tf, (int, float)) or int(tf) <= 0:
        return "BLOCKED", [f"{name.upper()}_ZERO_VIDEO_FRAMES"], manifest, summary
    if require_ended:
        if res.get("ended") is not True:
            return "FAIL", [f"{name.upper()}_DID_NOT_FINISH"], manifest, summary
        dur_act = res.get("duration_actual_s")
        cur_t = res.get("current_time")
        dur_req = float((manifest.get("execution") or {}).get("duration_s") or 0)
        if not isinstance(dur_act, (int, float)) or not isinstance(cur_t, (int, float)):
            return "BLOCKED", [f"{name.upper()}_MISSING_DURATION"], manifest, summary
        if dur_req > 0:
            if float(cur_t) < dur_req - 0.5:
                return "FAIL", [f"{name.upper()}_INCOMPLETE_DURATION"], manifest, summary
        elif float(cur_t) < 0.98 * float(dur_act):
            return "FAIL", [f"{name.upper()}_INCOMPLETE_DURATION"], manifest, summary

    return "PASS", [], manifest, summary


def _validate_strict_lifecycle(
    prefix: str,
    lc: Any,
    *,
    zero_fields: tuple[str, ...],
    require_equal_finals: bool = True,
    require_drain_finished: bool = True,
    min_sessions: int | None = None,
    check_extension_error_stop: bool = False,
) -> tuple[list[str], list[str]]:
    """Strictly validate lifecycle telemetry with zero implicit 0 defaults."""
    if not isinstance(lc, dict):
        return ["BLOCKED"], [f"{prefix}_MISSING_LIFECYCLE"]
    verdicts: list[str] = []
    reasons: list[str] = []
    for field in zero_fields:
        val = lc.get(field)
        if type(val) is not int:
            verdicts.append("BLOCKED")
            reasons.append(f"{prefix}_MISSING_LC_{field.upper()}")
        elif val < 0:
            verdicts.append("BLOCKED")
            reasons.append(f"{prefix}_INVALID_LC_{field.upper()}")
        elif val > 0:
            verdicts.append("FAIL")
            reasons.append(f"{prefix}_LC_{field.upper()}")

    ws_f = lc.get("ws_finals")
    dom_f = lc.get("dom_finals")
    if type(ws_f) is not int or type(dom_f) is not int:
        verdicts.append("BLOCKED")
        reasons.append(f"{prefix}_MISSING_FINALS_COUNT")
    elif ws_f <= 0 or dom_f <= 0:
        verdicts.append("FAIL")
        reasons.append(f"{prefix}_ZERO_FINALS")
    elif require_equal_finals and ws_f != dom_f:
        verdicts.append("FAIL")
        reasons.append(f"{prefix}_WS_DOM_FINALS_MISMATCH")

    if require_drain_finished:
        drain = lc.get("drain_finished")
        if drain is None:
            verdicts.append("BLOCKED")
            reasons.append(f"{prefix}_MISSING_DRAIN_FINISHED")
        elif drain is not True:
            verdicts.append("FAIL")
            reasons.append(f"{prefix}_DRAIN_NOT_FINISHED")

    if min_sessions is not None:
        ts = lc.get("total_sessions")
        if type(ts) is not int:
            verdicts.append("BLOCKED")
            reasons.append(f"{prefix}_MISSING_TOTAL_SESSIONS")
        elif ts < min_sessions:
            verdicts.append("FAIL")
            reasons.append(f"{prefix}_TOO_FEW_SESSIONS")

    if check_extension_error_stop:
        ext_err = lc.get("extension_stopped_with_error")
        if ext_err is None:
            verdicts.append("BLOCKED")
            reasons.append(f"{prefix}_MISSING_EXTENSION_ERROR_STOP")
        elif ext_err is not False:
            verdicts.append("FAIL")
            reasons.append(f"{prefix}_EXTENSION_ERROR_STOP")

    return verdicts, reasons


_STANDARD_LC_ZERO_FIELDS = (
    "new_disconnects",
    "new_overloads",
    "old_epoch_commits",
    "silent_final_drops",
    "out_of_order_final_accepts",
    "duplicate_cue_terminals",
    "protocol_decode_errors",
    "backend_errors",
)

_INTERACTIVE_LC_ZERO_FIELDS = (
    "old_epoch_commits",
    "hidden_finals",
    "silent_final_drops",
    "out_of_order_final_accepts",
    "duplicate_cue_terminals",
    "protocol_decode_errors",
    "non_busy_backend_errors",
    "frame_errors",
    "new_overloads",
)


def analyze_soak(
    *,
    thresholds_path: Path,
    candidate_45m_dir: Path,
    subtitles_off_45m_dir: Path,
    interactive_10m_dir: Path,
    forced_fallback_60s_dir: Path | None = None,
    bgm_srt_path: Path | None = None,
    require_forced_fallback: bool = False,
) -> dict[str, Any]:
    thresholds_sha = sha256_file(thresholds_path)
    thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
    res_cfg = thresholds.get("resources") or {}
    drop_limit_pp = float(res_cfg.get("video_drop_rate_increase_max_percentage_points", 1.0))
    swap_limit_mib = float(res_cfg.get("swap_growth_stop_mib", 256.0))
    pressure_stop_s = float(res_cfg.get("yellow_or_red_pressure_stop_s", 10.0))
    bucket_s = int(res_cfg.get("trend_bucket_s", 60))
    consec_buckets = int(res_cfg.get("sustained_growth_consecutive_buckets", 3))

    sub_verdicts: list[str] = []
    reasons: list[str] = []

    # 1. Identity checks on continuous 45m arms
    c45_v, c45_r, c45_man, c45_sum = _check_arm_identity(
        "candidate_45m",
        candidate_45m_dir,
        thresholds_sha=thresholds_sha,
        swap_limit_mib=swap_limit_mib,
        expected_role="candidate",
    )
    s45_v, s45_r, s45_man, s45_sum = _check_arm_identity(
        "subtitles_off_45m",
        subtitles_off_45m_dir,
        thresholds_sha=thresholds_sha,
        swap_limit_mib=swap_limit_mib,
        expected_role="subtitles_off",
        forbidden_role="candidate",
    )
    sub_verdicts.extend([c45_v, s45_v])
    reasons.extend(c45_r + s45_r)

    c_sha: str | None = None
    if c45_man and s45_man:
        c_role = (c45_man.get("arm") or {}).get("baseline_role")
        s_role = (s45_man.get("arm") or {}).get("baseline_role")
        if c_role and s_role and c_role == s_role:
            sub_verdicts.append("FAIL")
            reasons.append("DUPLICATE_BASELINE_ROLE_45M")
        c_sha = (c45_man.get("data") or {}).get("media_sha256")
        s_sha = (s45_man.get("data") or {}).get("media_sha256")
        if not c_sha or not s_sha:
            sub_verdicts.append("BLOCKED")
            reasons.append("MISSING_MEDIA_SHA256_45M")
        elif c_sha != s_sha:
            sub_verdicts.append("FAIL")
            reasons.append("MEDIA_HASH_MISMATCH_45M")

    # 2. Drop-rate comparison (overall + 3x 15m segments)
    c45_ticks = _read_jsonl(candidate_45m_dir / "playback_ticks.jsonl")
    s45_ticks = _read_jsonl(subtitles_off_45m_dir / "playback_ticks.jsonl")
    c45_drops = compute_drop_segments(c45_ticks, (c45_sum or {}).get("result") or {})
    s45_drops = compute_drop_segments(s45_ticks, (s45_sum or {}).get("result") or {})

    overall_delta_pp: float | None = None
    c_ov = c45_drops["overall"]["drop_rate_pct"]
    s_ov = s45_drops["overall"]["drop_rate_pct"]
    if c_ov is None or s_ov is None:
        sub_verdicts.append("BLOCKED")
        reasons.append("MISSING_OVERALL_DROP_RATE")
    else:
        overall_delta_pp = round(c_ov - s_ov, 3)
        if overall_delta_pp > drop_limit_pp:
            sub_verdicts.append("FAIL")
            reasons.append("OVERALL_DROP_RATE_DELTA_EXCEEDS_LIMIT")

    segment_deltas_pp: dict[str, float | None] = {}
    if not c45_ticks or not s45_ticks:
        sub_verdicts.append("BLOCKED")
        reasons.append("MISSING_PLAYBACK_TICKS_45M")
    for label, _, _ in _SEGMENTS:
        cr = c45_drops["segments"][label]["drop_rate_pct"]
        sr = s45_drops["segments"][label]["drop_rate_pct"]
        if cr is None or sr is None:
            segment_deltas_pp[label] = None
            sub_verdicts.append("BLOCKED")
            reasons.append(f"MISSING_DROP_RATE_SEGMENT_{label}")
        else:
            delta = round(cr - sr, 3)
            segment_deltas_pp[label] = delta
            if delta > drop_limit_pp:
                sub_verdicts.append("FAIL")
                reasons.append(f"SEGMENT_{label}_DROP_RATE_DELTA_EXCEEDS_LIMIT")

    # 3. 45m proc trends, model metrics, lifecycle, and live BGM check
    c45_proc = summarize_proc_buckets(
        _read_jsonl(candidate_45m_dir / "proc_samples.jsonl"),
        bucket_s=bucket_s,
        consec_growth=consec_buckets,
        yellow_or_red_stop_s=pressure_stop_s,
    )
    s45_proc = summarize_proc_buckets(
        _read_jsonl(subtitles_off_45m_dir / "proc_samples.jsonl"),
        bucket_s=bucket_s,
        consec_growth=consec_buckets,
        yellow_or_red_stop_s=pressure_stop_s,
    )
    if c45_proc["sample_count"] == 0 or s45_proc["sample_count"] == 0:
        sub_verdicts.append("BLOCKED")
        reasons.append("MISSING_PROC_SAMPLES_45M")
    if c45_proc["sustained_swap_growth"] is True:
        sub_verdicts.append("FAIL")
        reasons.append("CANDIDATE_45M_SUSTAINED_SWAP_GROWTH")
    if c45_proc["sustained_memory_pressure"] is True:
        sub_verdicts.append("FAIL")
        reasons.append("CANDIDATE_45M_SUSTAINED_MEMORY_PRESSURE")

    c45_model_rows = _read_jsonl(candidate_45m_dir / "model.jsonl")
    c45_model = summarize_model_soak(c45_model_rows, bucket_s=bucket_s, consec_growth=consec_buckets)
    if c45_model["event_count"] == 0:
        sub_verdicts.append("BLOCKED")
        reasons.append("MISSING_MODEL_TRACE_45M")
    elif c45_model["sustained_queue_growth"] is True:
        sub_verdicts.append("FAIL")
        reasons.append("CANDIDATE_45M_SUSTAINED_QUEUE_GROWTH")

    c45_lc = ((c45_sum or {}).get("result") or {}).get("lifecycle")
    lc_v, lc_r = _validate_strict_lifecycle(
        "CANDIDATE_45M",
        c45_lc,
        zero_fields=_STANDARD_LC_ZERO_FIELDS,
        require_equal_finals=True,
        require_drain_finished=True,
    )
    sub_verdicts.extend(lc_v)
    reasons.extend(lc_r)

    bgm_live = (
        _observe_live_bgm(
            parse_pure_bgm_intervals(bgm_srt_path),
            c45_model_rows,
            _read_jsonl(candidate_45m_dir / "dom_events.jsonl"),
        )
        if bgm_srt_path is not None
        else None
    )
    if bgm_live is not None and bgm_live["asr_nonempty_in_bgm"]:
        sub_verdicts.append("FAIL")
        reasons.append("LIVE_BGM_ASR_HALLUCINATION")

    # 4. 10m Interactive pressure checks
    int_v, int_r, int_man, int_sum = _check_arm_identity(
        "interactive_10m",
        interactive_10m_dir,
        thresholds_sha=thresholds_sha,
        swap_limit_mib=swap_limit_mib,
        expected_role="candidate",
        require_ended=False,
    )
    sub_verdicts.append(int_v)
    reasons.extend(int_r)
    if int_man and c_sha:
        int_sha = (int_man.get("data") or {}).get("media_sha256")
        if not int_sha:
            sub_verdicts.append("BLOCKED")
            reasons.append("INTERACTIVE_MISSING_MEDIA_SHA256")
        elif int_sha != c_sha:
            sub_verdicts.append("FAIL")
            reasons.append("INTERACTIVE_MEDIA_HASH_MISMATCH")

    int_events = _read_jsonl(interactive_10m_dir / "interactive_events.jsonl")
    action_counts: dict[str, int] = {}
    for ev in int_events:
        act = str(ev.get("action") or "")
        if act:
            action_counts[act] = action_counts.get(act, 0) + 1
    required_actions = ("pause", "resume", "seek", "burst_seek", "src_switch")
    if not int_events:
        sub_verdicts.append("BLOCKED")
        reasons.append("INTERACTIVE_MISSING_EVENTS")
    else:
        for act in required_actions:
            if action_counts.get(act, 0) < 1:
                sub_verdicts.append("FAIL")
                reasons.append(f"INTERACTIVE_MISSING_ACTION_{act.upper()}")

    int_proc = summarize_proc_buckets(
        _read_jsonl(interactive_10m_dir / "proc_samples.jsonl"),
        bucket_s=bucket_s,
        consec_growth=consec_buckets,
        yellow_or_red_stop_s=pressure_stop_s,
    )
    if int_proc["sample_count"] == 0:
        sub_verdicts.append("BLOCKED")
        reasons.append("INTERACTIVE_MISSING_PROC_SAMPLES")
    if int_proc["sustained_swap_growth"] is True:
        sub_verdicts.append("FAIL")
        reasons.append("INTERACTIVE_SUSTAINED_SWAP_GROWTH")
    if int_proc["sustained_memory_pressure"] is True:
        sub_verdicts.append("FAIL")
        reasons.append("INTERACTIVE_SUSTAINED_MEMORY_PRESSURE")

    int_model = summarize_model_soak(
        _read_jsonl(interactive_10m_dir / "model.jsonl"), bucket_s=bucket_s, consec_growth=consec_buckets
    )
    if int_model["event_count"] == 0:
        sub_verdicts.append("BLOCKED")
        reasons.append("INTERACTIVE_MISSING_MODEL_TRACE")
    elif int_model["sustained_queue_growth"] is True:
        sub_verdicts.append("FAIL")
        reasons.append("INTERACTIVE_SUSTAINED_QUEUE_GROWTH")
    if int_sum and isinstance(int_sum.get("result"), dict):
        int_res = int_sum["result"]
        raw_target_s = ((int_man or {}).get("arm") or {}).get("parameters", {}).get("soak_interactive_s")
        if type(raw_target_s) not in (int, float) or float(raw_target_s) <= 0:
            sub_verdicts.append("BLOCKED")
            reasons.append("INTERACTIVE_MISSING_TARGET_DURATION")
        else:
            wall_s = int_res.get("wall_seconds")
            if not isinstance(wall_s, (int, float)) or float(wall_s) < max(0.0, float(raw_target_s) - 5.0):
                sub_verdicts.append("FAIL")
                reasons.append("INTERACTIVE_INCOMPLETE_DURATION")
        int_lc = int_res.get("lifecycle")
        int_lc_v, int_lc_r = _validate_strict_lifecycle(
            "INTERACTIVE",
            int_lc,
            zero_fields=_INTERACTIVE_LC_ZERO_FIELDS,
            require_equal_finals=True,
            require_drain_finished=False,
            min_sessions=5,
            check_extension_error_stop=True,
        )
        sub_verdicts.extend(int_lc_v)
        reasons.extend(int_lc_r)

    # 5. Forced ANE fallback 60s check
    fallback_section: dict[str, Any] | None = None
    if forced_fallback_60s_dir is None:
        if require_forced_fallback:
            sub_verdicts.append("BLOCKED")
            reasons.append("MISSING_FORCED_FALLBACK_60S")
    else:
        fb_v, fb_r, fb_man, fb_sum = _check_arm_identity(
            "forced_fallback_60s",
            forced_fallback_60s_dir,
            thresholds_sha=thresholds_sha,
            swap_limit_mib=swap_limit_mib,
            expected_role="candidate",
        )
        sub_verdicts.append(fb_v)
        reasons.extend(fb_r)
        if fb_man and c_sha:
            fb_sha = (fb_man.get("data") or {}).get("media_sha256")
            if not fb_sha:
                sub_verdicts.append("BLOCKED")
                reasons.append("FORCED_FALLBACK_MISSING_MEDIA_SHA256")
            elif fb_sha != c_sha:
                sub_verdicts.append("FAIL")
                reasons.append("FORCED_FALLBACK_MEDIA_HASH_MISMATCH")
        fb_model = summarize_model_soak(_read_jsonl(forced_fallback_60s_dir / "model.jsonl"))
        gpu_hits = fb_model["asr_backends"].get("speech_cpp_gpu", 0)
        ane_hits = fb_model["asr_backends"].get("ane", 0)
        reason_hits = fb_model["fallback_reasons"].get("ane_assets_missing", 0)
        if fb_model["event_count"] == 0:
            sub_verdicts.append("BLOCKED")
            reasons.append("FORCED_FALLBACK_MISSING_MODEL_TRACE")
        elif gpu_hits <= 0 or reason_hits <= 0 or ane_hits > 0:
            sub_verdicts.append("FAIL")
            reasons.append("FORCED_FALLBACK_NOT_OBSERVED")
        fb_lc = ((fb_sum or {}).get("result") or {}).get("lifecycle") if fb_sum else None
        fb_lc_v, fb_lc_r = _validate_strict_lifecycle(
            "FORCED_FALLBACK",
            fb_lc,
            zero_fields=_STANDARD_LC_ZERO_FIELDS,
            require_equal_finals=True,
            require_drain_finished=True,
        )
        sub_verdicts.extend(fb_lc_v)
        reasons.extend(fb_lc_r)
        fallback_section = {
            "run_dir": str(forced_fallback_60s_dir),
            "summary_result": (fb_sum or {}).get("result"),
            "model_summary": fb_model,
        }

    overall_verdict = _worst_verdict(sub_verdicts)
    if not reasons:
        reasons = ["SOAK_ALL_GATES_PASS"]

    return {
        "schema_version": "stage8-soak-report-v1",
        "soak_verdict": overall_verdict,
        "reasons": reasons,
        "thresholds_sha256": thresholds_sha,
        "drop_rate_comparison": {
            "limit_pp": drop_limit_pp,
            "overall_delta_pp": overall_delta_pp,
            "segment_deltas_pp": segment_deltas_pp,
            "candidate_45m": c45_drops,
            "subtitles_off_45m": s45_drops,
        },
        "candidate_45m": {
            "run_dir": str(candidate_45m_dir),
            "summary_result": (c45_sum or {}).get("result"),
            "proc_trends": c45_proc,
            "model_summary": c45_model,
            "live_bgm_observation": bgm_live,
        },
        "subtitles_off_45m": {
            "run_dir": str(subtitles_off_45m_dir),
            "summary_result": (s45_sum or {}).get("result"),
            "proc_trends": s45_proc,
        },
        "interactive_10m": {
            "run_dir": str(interactive_10m_dir),
            "summary_result": (int_sum or {}).get("result"),
            "action_counts": action_counts,
            "proc_trends": int_proc,
            "model_summary": int_model,
        },
        "forced_ane_fallback_60s": fallback_section,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Stage 8 45m + 10m D-soak Chrome runs.")
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument("--candidate-45m", type=Path, required=True)
    parser.add_argument("--subtitles-off-45m", type=Path, required=True)
    parser.add_argument("--interactive-10m", type=Path, required=True)
    parser.add_argument("--forced-fallback-60s", type=Path, required=True)
    parser.add_argument("--bgm-intervals-srt", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    report = analyze_soak(
        thresholds_path=args.thresholds,
        candidate_45m_dir=args.candidate_45m,
        subtitles_off_45m_dir=args.subtitles_off_45m,
        interactive_10m_dir=args.interactive_10m,
        forced_fallback_60s_dir=args.forced_fallback_60s,
        bgm_srt_path=args.bgm_intervals_srt,
        require_forced_fallback=True,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"soak_verdict={report['soak_verdict']} reasons={report['reasons']}")
    return 0 if report["soak_verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
