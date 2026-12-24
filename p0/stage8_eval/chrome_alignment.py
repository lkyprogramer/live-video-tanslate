"""Align developer Chrome runs to frozen media units and rendered caption identities."""

from __future__ import annotations

from base64 import b64decode
from bisect import bisect_left
from binascii import Error as Base64Error
from collections import defaultdict
import math
from typing import Any

import numpy as np

from p0.stage8_eval.score import nearest_rank_quantile


def _pcm_alignment(source: np.ndarray, capture: np.ndarray, rate: int) -> dict[str, Any] | None:
    """Match waveform windows across the run, then fit the capture-to-source sample clock."""
    radius = 2 * rate
    window = rate
    last = min(source.size, capture.size) - window - radius
    matches = []
    for offset in range(radius, last, 2 * rate):
        target = capture[offset : offset + window].astype(np.float64)
        target -= target.mean()
        norm = np.linalg.norm(target)
        if norm < 1500:
            continue
        search = source[offset - radius : offset + window + radius].astype(np.float64)
        fft_size = 1 << (search.size + window - 2).bit_length()
        corr = np.fft.irfft(np.fft.rfft(search, fft_size) * np.fft.rfft(target[::-1], fft_size))
        sums = np.r_[0., np.cumsum(search)]
        square_sums = np.r_[0., np.cumsum(search ** 2)]
        variance = (
            square_sums[window:] - square_sums[:-window]
            - (sums[window:] - sums[:-window]) ** 2 / window
        )
        scores = corr[window - 1 : search.size] / (norm * np.sqrt(np.maximum(variance, 1)))
        peak = int(np.argmax(scores))
        strength = float(scores[peak])
        if strength < 0.65:
            continue
        same_peak = rate // 50
        other_peak = max(scores[: max(0, peak - same_peak)].max(initial=0),
                         scores[peak + same_peak :].max(initial=0))
        if strength - other_peak < 0.05:
            continue
        matches.append((offset, peak - radius, strength))

    if len(matches) < 3 or matches[-1][0] - matches[0][0] < capture.size / 2:
        return None
    windows = np.array(matches)
    slope, intercept = np.polyfit(windows[:, 0], windows[:, 1], 1)
    residuals = np.abs(windows[:, 1] - (intercept + slope * windows[:, 0]))
    # One comparison window anchors a local waveform match; report observed fit residual
    # separately from the uncapped uncertainty of an unbracketed media/DOM clock.
    return {
        "source_offset_samples": float(intercept),
        "source_samples_per_capture_sample": float(1.0 + slope),
        "source_samples": int(source.size),
        "captured_samples": int(capture.size),
        "first_matched_capture_sample": matches[0][0],
        "last_matched_capture_sample": matches[-1][0] + window,
        "max_residual_ms": float(residuals.max() / rate * 1000),
        "window_matches": [
            {"capture_start_sample": a, "offset_samples": b, "correlation": round(c, 4)}
            for a, b, c in matches
        ],
    }


def _caption_key(event: dict[str, Any]) -> tuple[str, int, int] | None:
    sid, epoch, seq = event.get("session_id"), event.get("epoch"), event.get("seq")
    if isinstance(sid, str) and sid and isinstance(epoch, int) and isinstance(seq, int) and seq > 0:
        return sid, epoch, seq
    return None


def _media_to_performance(
    clock: list[tuple[float, float]], media_values: list[float], media_s: float,
) -> tuple[float, float] | None:
    index = bisect_left(media_values, media_s)
    if not 0 < index < len(clock):
        return None
    low_media, low_perf = clock[index - 1]
    high_media, high_perf = clock[index]
    span = high_perf - low_perf
    point = low_perf + (media_s - low_media) / (high_media - low_media) * span
    return point, max(point - low_perf, high_perf - point)


def _overlaps_unit(start: float, end: float, a: float, b: float, sample_rate: int) -> bool:
    """Use the same audio attribution rule for structural and human-reviewed cues."""
    return (start <= (a + b) / 2 < end
            or min(end, b) - max(start, a) >= max(sample_rate * 0.10, (end - start) * 0.45))


def summarize_chrome_units(
    units: list[dict[str, Any]],
    cdp_rows: list[dict[str, Any]],
    clock_rows: list[dict[str, Any]],
    captured_rows: list[dict[str, Any]],
    source_pcm: bytes,
    *,
    sample_rate: int,
    max_clock_uncertainty_ms: float,
    judgments: list[dict[str, Any]] | None = None,
    scene_spans: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Pair DOM and wire caption by identity and project overlapping cues onto fixed SRT units."""
    eligible = [unit for unit in units if unit.get("eligible") is True]
    enough_units = bool(eligible) and len({unit["unit_id"] for unit in eligible}) == len(eligible)
    if not enough_units:
        return {"status": "BLOCKED", "reason": "MISSING_OR_DUPLICATE_ELIGIBLE_UNITS"}

    frames_by_session: dict[str, list[bytes]] = defaultdict(list)
    for row in captured_rows:
        sid, encoded = row.get("session_id"), row.get("pcm_b64")
        if not isinstance(sid, str) or not sid or not isinstance(encoded, str):
            return {"status": "BLOCKED", "reason": "INVALID_CAPTURED_PCM_IDENTITY"}
        try:
            frame = b64decode(encoded, validate=True)
        except Base64Error:
            return {"status": "BLOCKED", "reason": "INVALID_CAPTURED_PCM_FRAME"}
        if not frame or len(frame) % 2:
            return {"status": "BLOCKED", "reason": "INVALID_CAPTURED_PCM_FRAME"}
        frames_by_session[sid].append(frame)
    ready = [event for event in cdp_rows if event.get("stage") == "ws_received" and event.get("type") == "ready"]
    if len(frames_by_session) != 1 or len(ready) != 1 or ready[0].get("session_id") not in frames_by_session:
        return {"status": "BLOCKED", "reason": "MISSING_OR_MULTIPLE_PCM_SESSIONS"}

    sid = ready[0]["session_id"]
    epoch = ready[0].get("epoch")
    capture = np.frombuffer(b"".join(frames_by_session[sid]), dtype="<i2")
    source = np.frombuffer(source_pcm, dtype="<i2")
    mapping = _pcm_alignment(source, capture, sample_rate)
    if mapping is None:
        return {"status": "BLOCKED", "reason": "SOURCE_CAPTURE_WAVEFORM_ALIGNMENT_UNAVAILABLE"}
    if mapping["max_residual_ms"] > max_clock_uncertainty_ms:
        return {"status": "BLOCKED", "reason": "SOURCE_CAPTURE_CLOCK_UNCERTAINTY", "pcm_alignment": mapping}
    scale = mapping["source_samples_per_capture_sample"]
    offset = mapping["source_offset_samples"]
    audio_spans_captured = (
        offset <= min(unit["start_sample"] for unit in eligible)
        and capture.size * scale + offset >= max(unit["end_sample"] for unit in eligible)
    )

    clock = []
    for row in clock_rows:
        now, media = row.get("perf_now_ms"), row.get("media_time")
        if row.get("paused") is not False or row.get("seeking") is True or row.get("playback_rate") != 1:
            continue
        if isinstance(now, (int, float)) and isinstance(media, (int, float)) and math.isfinite(now) and math.isfinite(media):
            if clock and (now <= clock[-1][1] or media < clock[-1][0]):
                return {"status": "BLOCKED", "reason": "NON_MONOTONIC_PLAYBACK_CLOCK"}
            if not clock or media > clock[-1][0]:
                clock.append((media, now))
    media_values = [point[0] for point in clock]
    if not clock:
        return {"status": "BLOCKED", "reason": "MISSING_BROWSER_PLAYBACK_CLOCK", "pcm_alignment": mapping}

    ws_finals = {}
    observed_finals = {}
    for index, event in enumerate(cdp_rows, 1):
        key = _caption_key(event)
        if key is None or key[:2] != (sid, epoch):
            continue
        if event.get("stage") == "ws_received" and event.get("type") == "caption":
            if key in ws_finals:
                return {"status": "BLOCKED", "reason": "DUPLICATE_FINAL_CAPTION_ID"}
            ws_finals[key] = event
        if (
            event.get("stage") in {"dom_visible", "dom_update"}
            and event.get("kind") == "final"
            and event.get("text_zh")
            and isinstance(event.get("perf_now_ms"), (int, float))
        ):
            observed_finals.setdefault(key, (index, event))

    delivered = []
    for key, (index, event) in observed_finals.items():
        wire = ws_finals.get(key)
        if wire is None or wire.get("text_zh") != event.get("text_zh"):
            return {"status": "BLOCKED", "reason": "DOM_FINAL_NOT_LINKED_TO_WIRE_FINAL"}
        start, end = wire.get("start_sample"), wire.get("end_sample")
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= capture.size:
            return {"status": "BLOCKED", "reason": "INVALID_WIRE_FINAL_AUDIO_SPAN"}
        delivered.append((start * scale + offset, end * scale + offset, index, event))

    results = []
    unknown_clock_n = 0
    for unit in eligible:
        uid = unit["unit_id"]
        start, end = unit["start_sample"], unit["end_sample"]
        matched = [
            (index, event) for a, b, index, event in delivered
            if _overlaps_unit(start, end, a, b, sample_rate)
        ]
        last_index, last_final = max(matched, key=lambda item: item[1]["perf_now_ms"], default=(None, None))
        anchor = _media_to_performance(clock, media_values, end / sample_rate)
        uncertainty = None if anchor is None else anchor[1]
        clock_valid = uncertainty is not None and uncertainty <= max_clock_uncertainty_ms
        if not clock_valid:
            unknown_clock_n += 1
        results.append({
            "unit_id": uid,
            "outcome": "visible" if last_final is not None else "missing",
            "matched_dom_event_lines": [index for index, _ in matched],
            "final_dom_event_line": last_index,
            "unit_end_to_final_dom_ms": round(last_final["perf_now_ms"] - anchor[0], 3)
            if last_final is not None and clock_valid else None,
            "unit_end_clock_uncertainty_ms": round(uncertainty, 3) if uncertainty is not None else None,
            "unit_end_clock_valid": clock_valid,
        })

    values = [row["unit_end_to_final_dom_ms"] for row in results]
    successes = [value for value in values if value is not None and math.isfinite(value)]
    visible_n = sum(row["outcome"] == "visible" for row in results)
    scene_spans_captured = None
    if scene_spans is not None:
        def span_captured(span):
            start, end = span.get("start_sample"), span.get("end_sample")
            if (type(start) is not int or type(end) is not int
                    or not 0 <= start < end <= source.size):
                return False
            if offset > start or capture.size * scale + offset < end:
                return False
            anchors = [_media_to_performance(clock, media_values, sample / sample_rate)
                       for sample in (start, end)]
            return all(anchor is not None and anchor[1] <= max_clock_uncertainty_ms for anchor in anchors)
        scene_spans_captured = bool(scene_spans) and all(span_captured(span) for span in scene_spans)
    review = None if judgments is None else _summarize_review(
        eligible, judgments, cdp_rows, sid, epoch, clock, media_values,
        scale, offset, capture.size, sample_rate, max_clock_uncertainty_ms,
    )
    return {
        "review": review,
        "status": "MEASURED" if not unknown_clock_n else "BLOCKED",
        "reason": "UNIT_END_BROWSER_CLOCK_UNCERTAINTY" if unknown_clock_n else None,
        "method": "srt-cue-overlap-structural-v1",
        "pcm_alignment": mapping,
        "all_unit_audio_spans_captured": audio_spans_captured,
        "all_scene_audio_spans_captured": scene_spans_captured,
        "eligible_n": len(values),
        "structural_visible_n": visible_n,
        "structural_visible_rate": visible_n / len(values),
        "clock_unavailable_n": unknown_clock_n,
        "structural_final_by_2000ms_rate": None if unknown_clock_n else sum(value <= 2000 for value in successes) / len(values),
        "unit_end_to_final_dom_p50_ms": None if unknown_clock_n else nearest_rank_quantile(values, 0.50),
        "unit_end_to_final_dom_p95_ms": None if unknown_clock_n else nearest_rank_quantile(values, 0.95),
        "success_only_p95_ms": nearest_rank_quantile(successes, 0.95),
        "first_useful_rate": review.get("availability", {}).get("first_useful_rate") if review else None,
        "units": results,
    }


def _summarize_review(
    units, judgments, cdp_rows, sid, epoch, clock, media_values,
    scale, offset, capture_size, sample_rate, uncertainty_limit,
):
    """Resolve finalized human judgments to actual visible revisions and fixed unit clocks."""
    def blocked(reason):
        return {"status": "BLOCKED", "reason": reason}

    by_unit = {}
    for judgment in judgments:
        uid = judgment.get("unit_id")
        if uid in by_unit:
            return blocked("DUPLICATE_FINALIZED_JUDGMENT")
        by_unit[uid] = judgment
    if set(by_unit) != {unit["unit_id"] for unit in units}:
        return blocked("JUDGMENT_UNIT_SET_MISMATCH")

    wire = defaultdict(list)
    visible = {}
    for index, event in enumerate(cdp_rows, 1):
        key = _caption_key(event)
        if key is None or key[:2] != (sid, epoch):
            continue
        stage = event.get("stage")
        kind = "final" if event.get("type") == "caption" else event.get("delta_kind")
        if stage == "ws_received" and kind in {"final", "preview", "final_token_stream"}:
            if type(event.get("t")) not in (int, float) or not math.isfinite(event["t"]):
                return blocked("MISSING_WIRE_ABSOLUTE_CLOCK")
            wire[key, kind, event.get("text_zh")].append(event)
        elif stage in {"dom_visible", "dom_update"} and event.get("text_zh"):
            event_id = event.get("event_id", str(index))
            if event_id in visible:
                return blocked("DUPLICATE_DOM_EVENT_ID")
            if type(event.get("t")) not in (int, float) or not math.isfinite(event["t"]):
                return blocked("MISSING_DOM_ABSOLUTE_CLOCK")
            visible[event_id] = event

    rows = []
    for unit in units:
        judgment = by_unit[unit["unit_id"]]
        if (judgment.get("human_verified") is not True or judgment.get("reviewer_type") != "human"
                or judgment.get("adjudicated") is not True or not judgment.get("reviewer_id")):
            return blocked("JUDGMENT_NOT_FINALIZED")
        if (type(judgment.get("severity_max")) is not int or not 0 <= judgment["severity_max"] <= 4
                or type(judgment.get("critical_miss")) is not bool
                or type(judgment.get("semantic_flip")) is not bool
                or not isinstance(judgment.get("protected_fact_errors"), list)
                or not all(isinstance(fact, str) for fact in judgment["protected_fact_errors"])
                or judgment.get("outcome") not in {"visible", "empty", "rejected", "timeout", "pipeline_error"}):
            return blocked("JUDGMENT_QUALITY_FIELDS_MISSING")
        captions = judgment.get("caption_ids")
        if not isinstance(captions, list) or not all(isinstance(c, str) for c in captions):
            return blocked("JUDGMENT_CAPTION_IDS_MISSING")
        facts = unit.get("protected_facts") or []
        if not set(judgment["protected_fact_errors"]) <= {fact["fact_id"] for fact in facts}:
            return blocked("JUDGMENT_PROTECTED_FACT_ID_MISMATCH")
        start, end = unit["start_sample"], unit["end_sample"]
        start_anchor = _media_to_performance(clock, media_values, start / sample_rate)
        end_anchor = _media_to_performance(clock, media_values, end / sample_rate)
        if any(a is None or a[1] > uncertainty_limit for a in (start_anchor, end_anchor)):
            return blocked("JUDGMENT_UNIT_CLOCK_UNCERTAIN")
        row = {"unit_id": unit["unit_id"], "scene_id": unit.get("scene_id"),
               "severity_max": judgment["severity_max"], "critical_miss": judgment["critical_miss"],
               "semantic_flip": judgment["semantic_flip"],
               "protected_fact_errors": judgment["protected_fact_errors"]}
        times = {}
        for field, anchor in (("first_useful", start_anchor), ("first_stable", start_anchor), ("final", end_anchor)):
            ref_field = f"{field}_dom_event_id"
            if ref_field not in judgment:
                return blocked("JUDGMENT_DOM_REFERENCE_MISSING")
            ref = judgment[ref_field]
            if ref is None:
                times[field] = None
                continue
            if not isinstance(ref, str) or ref not in visible:
                return blocked("JUDGMENT_DOM_EVENT_NOT_FOUND")
            event = visible[ref]
            key = _caption_key(event)
            # Chrome captures separate extension and page targets. The JSONL arrival
            # order can differ from the absolute performance.timeOrigin-based clocks.
            revisions = wire.get((key, event.get("kind"), event.get("text_zh")), [])
            ws = max((revision for revision in revisions if revision["t"] <= event["t"]),
                     key=lambda revision: revision["t"], default=None)
            if ":".join(map(str, key)) not in captions or ws is None:
                return blocked("JUDGMENT_DOM_CUE_MISMATCH")
            if field == "final" and event.get("kind") != "final":
                return blocked("JUDGMENT_FINAL_NOT_FINAL")
            a, b = ws.get("start_sample"), ws.get("end_sample")
            if (type(a) is not int or type(b) is not int or not 0 <= a < b <= capture_size
                    or not _overlaps_unit(start, end, a * scale + offset, b * scale + offset, sample_rate)):
                return blocked("JUDGMENT_DOM_AUDIO_SPAN_MISMATCH")
            moment = event.get("perf_now_ms")
            if type(moment) not in (int, float) or not math.isfinite(moment) or moment < start_anchor[0]:
                return blocked("INVALID_JUDGMENT_DOM_CLOCK")
            times[field] = moment
        if (times["final"] is not None) != (judgment["outcome"] == "visible"):
            return blocked("JUDGMENT_FINAL_OUTCOME_MISMATCH")
        if times["final"] is None and times["first_useful"] is None and (
                judgment["severity_max"] < 3 or not judgment["critical_miss"]):
            return blocked("JUDGMENT_MISSING_TRANSLATION_SEVERITY")
        if times["first_stable"] is not None and (times["first_useful"] is None or
                times["first_stable"] < times["first_useful"]):
            return blocked("JUDGMENT_USEFUL_STABLE_ORDER")
        for field, moment in times.items():
            anchor = end_anchor if field == "final" else start_anchor
            row[field + "_ms"] = None if moment is None else round(moment - anchor[0], 3)
        rows.append(row)

    n = len(rows)
    useful = [row["first_useful_ms"] for row in rows]
    stable = [row["first_stable_ms"] for row in rows]
    finals = [row["final_ms"] for row in rows]
    return {
        "status": "MEASURED", "eligible_n": n, "units": rows,
        "availability": {
            "first_useful_rate": sum(v is not None for v in useful) / n,
            "final_visible_rate": sum(v is not None for v in finals) / n,
            "final_by_2000ms_rate": sum(v is not None and v <= 2000 for v in finals) / n,
        },
        "dom_latency": {
            "utterance_first_useful_dom_p50_ms": nearest_rank_quantile(useful, .5),
            "utterance_first_useful_dom_p95_ms": nearest_rank_quantile(useful, .95),
            "unit_start_to_first_stable_dom_p50_ms": nearest_rank_quantile(stable, .5),
            "unit_start_to_first_stable_dom_p95_ms": nearest_rank_quantile(stable, .95),
            "unit_end_to_final_dom_p50_ms": nearest_rank_quantile(finals, .5),
            "unit_end_to_final_dom_p95_ms": nearest_rank_quantile(finals, .95),
        },
    }
