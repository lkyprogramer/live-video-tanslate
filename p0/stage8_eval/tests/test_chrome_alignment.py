"""Check the fixed denominator and fail-closed Chrome timing contract."""

from base64 import b64encode

import numpy as np

from p0.stage8_eval.chrome_alignment import summarize_chrome_units


def test_aligns_real_pcm_offset_and_dom_cue_identity_without_dropping_missing_units():
    rng = np.random.default_rng(47)
    sample_rate = 1000
    source = rng.integers(-9000, 9000, size=17000, dtype=np.int16)
    capture = source[190:-210].astype("<i2")
    captured = [{"session_id": "s1", "pcm_b64": b64encode(capture.tobytes()).decode()}]
    caption = {"session_id": "s1", "epoch": 1, "seq": 1, "text_zh": "你好"}
    cdp = [
        {"stage": "ws_received", "type": "ready", "session_id": "s1", "epoch": 1},
        {"stage": "ws_received", "type": "caption", **caption, "start_sample": 1800, "end_sample": 2780},
        {"stage": "dom_visible", "kind": "final", **caption, "epoch": 0, "perf_now_ms": 3100.0},
        {"stage": "dom_visible", "kind": "final", **caption, "perf_now_ms": 3340.0},
    ]
    units = [
        {"unit_id": "one", "start_sample": 2000, "end_sample": 3000, "eligible": True},
        {"unit_id": "two", "start_sample": 5000, "end_sample": 6000, "eligible": True},
        {"unit_id": "excluded", "start_sample": 7000, "end_sample": 8000, "eligible": False},
    ]
    clocks = [
        {"perf_now_ms": i, "media_time": i / 1000, "paused": False, "playback_rate": 1}
        for i in range(0, 16000, 10)
    ]
    inputs = (units, cdp, clocks, captured, source.astype("<i2").tobytes())
    out = summarize_chrome_units(*inputs, sample_rate=sample_rate, max_clock_uncertainty_ms=20.0)
    assert out["status"] == "MEASURED"
    assert abs(out["pcm_alignment"]["source_offset_samples"] - 190) < 1e-4
    assert out["structural_visible_n"] == 1
    assert out["eligible_n"] == 2
    assert out["unit_end_to_final_dom_p50_ms"] == 340.0
    assert out["unit_end_to_final_dom_p95_ms"] is None
    assert out["success_only_p95_ms"] == 340.0
    assert out["first_useful_rate"] is None
    assert out["units"][0]["matched_dom_event_lines"] == [4]

    uncertain = summarize_chrome_units(
        units, cdp, clocks[::5], captured, source.astype("<i2").tobytes(),
        sample_rate=sample_rate, max_clock_uncertainty_ms=20.0,
    )
    assert uncertain["status"] == "BLOCKED"
    assert uncertain["clock_unavailable_n"] == 2
    assert uncertain["unit_end_to_final_dom_p50_ms"] is None
    assert uncertain["structural_visible_n"] == 1

    unrelated = [{"session_id": "s1", "pcm_b64": b64encode(b"\0" * len(capture) * 2).decode()}]
    no_pcm_fit = summarize_chrome_units(
        units, cdp, clocks, unrelated, source.astype("<i2").tobytes(),
        sample_rate=sample_rate, max_clock_uncertainty_ms=20.0,
    )
    assert no_pcm_fit == {"status": "BLOCKED", "reason": "SOURCE_CAPTURE_WAVEFORM_ALIGNMENT_UNAVAILABLE"}
