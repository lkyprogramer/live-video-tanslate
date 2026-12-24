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
    scene = {"start_sample": 1000, "end_sample": 10000}
    scene_measured = summarize_chrome_units(
        *inputs, sample_rate=sample_rate, max_clock_uncertainty_ms=20.0, scene_spans=[scene],
    )
    assert scene_measured["all_scene_audio_spans_captured"] is True
    outside_capture = summarize_chrome_units(
        *inputs, sample_rate=sample_rate, max_clock_uncertainty_ms=20.0,
        scene_spans=[dict(scene, start_sample=0)],
    )
    assert outside_capture["all_scene_audio_spans_captured"] is False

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


def test_human_first_useful_links_actual_dom_revision_to_frozen_unit():
    rng = np.random.default_rng(50)
    source = rng.integers(-8000, 8000, size=17000, dtype=np.int16).astype("<i2")
    units = [
        {"unit_id": "a", "start_sample": 2000, "end_sample": 3000, "eligible": True},
        {"unit_id": "b", "start_sample": 5000, "end_sample": 6000, "eligible": True},
    ]
    caption = {"session_id": "s1", "epoch": 1, "seq": 1, "text_zh": "你好"}
    cdp = [
        {"stage": "ws_received", "type": "ready", "session_id": "s1", "epoch": 1},
        {"stage": "ws_received", "type": "caption_delta", "delta_kind": "preview", **caption,
         "start_sample": 2000, "end_sample": 2600},
        {"stage": "dom_visible", "kind": "preview", **caption, "perf_now_ms": 2750},
        {"stage": "ws_received", "type": "caption", **caption, "start_sample": 2000, "end_sample": 3000},
        {"stage": "dom_update", "kind": "final", **caption, "perf_now_ms": 3150},
    ]
    captured = [{"session_id": "s1", "pcm_b64": b64encode(source.tobytes()).decode()}]
    clocks = [{"perf_now_ms": i, "media_time": i / 1000, "paused": False, "playback_rate": 1}
              for i in range(0, 16000, 10)]
    common = dict(reviewer_type="human", reviewer_id="human-1", adjudicated=True, human_verified=True,
                  protected_fact_errors=[], semantic_flip=False)
    good = dict(common, unit_id="a", caption_ids=["s1:1:1"], severity_max=0, critical_miss=False,
                outcome="visible", first_useful_dom_event_id="3", first_stable_dom_event_id="5",
                final_dom_event_id="5")
    missing = dict(common, unit_id="b", caption_ids=[], severity_max=3, critical_miss=True, outcome="empty",
                   first_useful_dom_event_id=None, first_stable_dom_event_id=None, final_dom_event_id=None)
    for index, event in enumerate(cdp):
        event["t"] = 10000 + index * 10
    def run(judgments):
        return summarize_chrome_units(units, cdp, clocks, captured, source.tobytes(), sample_rate=1000,
                                      max_clock_uncertainty_ms=20, judgments=judgments)["review"]
    measured = run([good, missing])
    assert measured["status"] == "MEASURED"
    assert measured["availability"]["first_useful_rate"] == .5
    assert measured["dom_latency"]["utterance_first_useful_dom_p50_ms"] == 750
    assert measured["dom_latency"]["utterance_first_useful_dom_p95_ms"] is None
    assert measured["dom_latency"]["unit_start_to_first_stable_dom_p50_ms"] == 1150
    assert run([good])["status"] == "BLOCKED"
    assert run([good, missing, missing])["status"] == "BLOCKED"
    assert run([dict(good, caption_ids=["s1:2:1"]), missing])["status"] == "BLOCKED"
    assert run([dict(good, first_useful_dom_event_id="2"), missing])["status"] == "BLOCKED"
    assert run([good, dict(missing, first_useful_dom_event_id="3", caption_ids=["s1:1:1"])])["status"] == "BLOCKED"
    # A neighboring cue grazing only one sample does not support a judgment.
    cdp[1]["start_sample"], cdp[1]["end_sample"] = 1000, 2001
    assert run([good, missing])["reason"] == "JUDGMENT_DOM_AUDIO_SPAN_MISMATCH"
    cdp[1]["start_sample"], cdp[1]["end_sample"] = 2000, 2600
    # Wire arriving in the JSONL after the DOM event is valid if the observed clock is earlier.
    cdp[1], cdp[2] = cdp[2], cdp[1]
    reordered = dict(good, first_useful_dom_event_id="2")
    assert run([reordered, missing])["status"] == "MEASURED"
    cdp[2]["t"] = cdp[1]["t"] + 1
    assert run([reordered, missing])["reason"] == "JUDGMENT_DOM_CUE_MISMATCH"
