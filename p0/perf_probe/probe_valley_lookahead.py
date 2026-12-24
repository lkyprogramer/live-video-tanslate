"""Read-only 64ms forced-cut lookahead probe with logged-release verification.

Run with the engine venv. PCM must be mono 16kHz signed little-endian
16-bit, with the exact frame sequence used by the selected trace session.
Only the CPU Silero VAD is loaded; no ASR, MT, service or socket is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import sherpa_onnx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine/src"))
from subtitle_service import local_pipeline as lp
from subtitle_service.config import load_settings

RATE = 16000
PACKET = 1024
FRAME_BYTES = PACKET * 2


class FutureAudioAccess(Exception):
    """The production search requested samples beyond the observed prefix."""


class ObservedPrefix:
    """Nominal prospective length, with no backing storage for unseen PCM."""

    def __init__(self, prefix, nominal_length):
        self.prefix = prefix
        self.nominal_length = nominal_length

    def __len__(self):
        return self.nominal_length

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self.nominal_length)
            indices = range(start, stop, step)
            if indices and max(indices[0], indices[-1]) >= len(self.prefix):
                raise FutureAudioAccess()
            return self.prefix[start:stop] if step == 1 else self.prefix[list(indices)]
        if isinstance(key, int):
            index = key + self.nominal_length if key < 0 else key
            if not 0 <= index < self.nominal_length:
                raise IndexError(index)
            if index >= len(self.prefix):
                raise FutureAudioAccess()
            return self.prefix[index]
        raise FutureAudioAccess()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def span(event):
    values = tuple(event[k] for k in ("start_sample", "end_sample", "dedup_before_sample", "cut_reason"))
    start, end, owner, reason = values
    if (
        any(type(v) is not int for v in (start, end, owner))
        or not 0 <= start < end
        or not 0 <= owner < end
        or (owner and owner < start)
        or reason not in ("energy_valley", "vad_natural", "vad_tail")
    ):
        raise ValueError("invalid logged release span")
    return values


def load_trace(path, session_id, sample_count):
    sessions = {}
    ready_profiles = {}
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            event = json.loads(line)
            stage = event.get("stage")
            if stage not in ("ready", "vad_released", "pcm_consumed"):
                continue
            sid = event.get("session_id")
            if not isinstance(sid, str) or not sid:
                raise ValueError("relevant trace event is missing session_id")
            if stage == "ready":
                profile_id = event.get("profile_id")
                if not isinstance(profile_id, str) or not profile_id:
                    raise ValueError("ready trace event is missing profile_id")
                ready_profiles.setdefault(sid, set()).add(profile_id)
            else:
                sessions.setdefault(sid, []).append(event)
    if not sessions:
        raise ValueError("no logged releases or PCM consumption")
    if session_id is None:
        if len(sessions) != 1:
            raise ValueError("multiple trace sessions; select --session-id")
        session_id = next(iter(sessions))
    if session_id not in sessions:
        raise ValueError("selected trace session has no relevant records")

    pending = []
    groups = {}
    consumed = 0
    release_count = 0
    for event in sessions[session_id]:
        if event["stage"] == "vad_released":
            pending.append(span(event))
            release_count += 1
        else:
            watermark = event.get("end_sample")
            expected = min(consumed + PACKET, sample_count)
            if type(watermark) is not int or watermark != expected or watermark <= consumed:
                raise ValueError("logged PCM consumption does not match sequential 64ms frames")
            if any(released[1] > watermark for released in pending):
                raise ValueError("logged release exceeds its triggering PCM watermark")
            groups[watermark] = pending
            pending = []
            consumed = watermark
    if consumed != sample_count:
        raise ValueError("logged PCM consumption does not cover input sample count")
    if not release_count:
        raise ValueError("selected session has zero logged releases")
    if any(released[1] > consumed for released in pending):
        raise ValueError("logged flush release exceeds final consumed PCM")
    groups[None] = pending
    profiles = ready_profiles.get(session_id, set())
    if len(profiles) > 1:
        raise ValueError("selected trace session has conflicting ready profile IDs")
    return session_id, groups, next(iter(profiles), None)


def speculate(sg, next_samples):
    if sg.max_segment_samples <= 0 or sg._speech_origin is None or not sg.vad.is_speech_detected():
        return None
    owner = sg._burst_cut_sample
    active_start = owner or sg._speech_origin
    available = sg.total_samples - active_start
    nominal = available + next_samples
    if not available < sg.max_segment_samples <= nominal:
        return None
    past = sg._slice_pcm(active_start, sg.total_samples)
    if len(past) != available:
        return {"status": "UNKNOWN", "reason": "unavailable_prefix"}
    try:
        end = active_start + sg._find_energy_valley_cut(ObservedPrefix(past, nominal))
    except FutureAudioAccess:
        return {"status": "UNKNOWN", "reason": "search_accessed_unseen_pcm"}
    start = max(sg._buf_origin, active_start - sg.overlap_samples) if owner else active_start
    if not start < end <= sg.total_samples:
        return {"status": "UNKNOWN", "reason": "predicted_cut_outside_available_pcm"}
    samples = sg._slice_pcm(start, end)
    if len(samples) != end - start:
        return {"status": "UNKNOWN", "reason": "predicted_pcm_unavailable"}
    return {"status": "PREDICTED", "span": [start, end, owner, "energy_valley"],
            "float32_pcm_sha256": sha(samples.tobytes())}


def measure(pcm, groups, sg):
    opportunities = []
    releases = []
    discrepancies = []
    sample_count = len(pcm) // 2
    # Speculate before exposing any next-frame content to the production VAD.
    for pos in range(0, len(pcm) + FRAME_BYTES, FRAME_BYTES):
        available = min(pos // 2, sample_count)
        guess = speculate(sg, PACKET)
        next_samples = min(PACKET, sample_count - available)
        frame = pcm[pos:pos + FRAME_BYTES] if next_samples else None
        end = available + next_samples
        key = end if frame is not None else None
        actual = []
        for chunk in sg.push(frame):
            boundary = [chunk.start_sample, chunk.start_sample + len(chunk.samples),
                        chunk.dedup_before_sample, chunk.cut_reason]
            row = {"span": boundary, "float32_pcm_sha256": sha(chunk.samples.tobytes()),
                   "consumed_sample": end, "flush": frame is None}
            actual.append(row)
            releases.append(row)
        expected = groups.get(key)
        actual_spans = [tuple(row["span"]) for row in actual]
        if expected is None or actual_spans != expected:
            discrepancies.append({"consumed_sample": end, "flush": frame is None,
                                  "logged_spans": expected, "replayed_spans": actual_spans})
        if guess is not None:
            match = (
                guess["status"] == "PREDICTED"
                and any(guess["span"] == row["span"]
                        and guess["float32_pcm_sha256"] == row["float32_pcm_sha256"] for row in actual)
            )
            opportunities.append({"available_samples": available, "next_frame_samples": next_samples,
                                  **guess, "matched_pcm_span_and_owner": match,
                                  "actual_releases": actual})
        if frame is None:
            break

    logged_count = sum(len(rows) for rows in groups.values())
    logged_forced = sum(row[3] == "energy_valley" for rows in groups.values() for row in rows)
    forced = sum(row["span"][3] == "energy_valley" for row in releases)
    predicted = sum(row["status"] == "PREDICTED" for row in opportunities)
    exact = sum(row["matched_pcm_span_and_owner"] for row in opportunities)
    fully_reproduced = not discrepancies and len(releases) == logged_count
    status = "MEASURED" if fully_reproduced and logged_forced else "BLOCKED"
    return {
        "status": status,
        "reason": (
            "recorded_release_or_watermark_mismatch" if not fully_reproduced
            else "zero_logged_forced_releases" if not logged_forced else None
        ),
        "logged_release_count": logged_count,
        "replayed_release_count": len(releases),
        "all_logged_boundaries_reproduced": fully_reproduced,
        "logged_forced_release_denominator": logged_forced,
        "replayed_forced_releases": forced,
        "prediction_opportunity_count": len(opportunities),
        "predictions": predicted,
        "unknown_predictions": len(opportunities) - predicted,
        "exact_pcm_span_and_owner": exact if fully_reproduced else None,
        "unused_predictions": predicted - exact if fully_reproduced else None,
        "missed_forced_releases": logged_forced - exact if fully_reproduced else None,
        "discrepancies": discrepancies,
        "releases": releases,
        "opportunities": opportunities,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcm", required=True, type=Path)
    parser.add_argument("--pcm-sha256", required=True)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--session-id")
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--profile-id")
    parser.add_argument("--vad-model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    # Open exclusively to avoid replacing a prior evidence file, including
    # input files accidentally provided as the output.
    with args.output.open("x") as output:
        result = {"status": "BLOCKED", "sample_rate": RATE, "packet_samples": PACKET,
                  "expected_pcm_sha256": args.pcm_sha256.lower(),
                  "metric_definition": "Predictions use only preceding PCM; exact match requires same packet release, span, owner and float32 PCM digest."}
        try:
            pcm = args.pcm.read_bytes()
            result.update({"pcm_sha256": sha(pcm), "sample_count": len(pcm) // 2,
                           "trace_sha256": file_sha(args.trace), "profile_sha256": file_sha(args.profile),
                           "vad_model_sha256": file_sha(args.vad_model),
                           "segmenter_source_sha256": file_sha(Path(lp.__file__))})
            if not pcm or len(pcm) % 2:
                raise ValueError("PCM must be nonempty signed 16-bit little-endian samples")
            if result["pcm_sha256"] != result["expected_pcm_sha256"]:
                raise ValueError("PCM SHA256 does not match")
            session_id, groups, logged_profile = load_trace(args.trace, args.session_id, len(pcm) // 2)
            config = load_settings(args.profile)
            if logged_profile and args.profile_id and args.profile_id != logged_profile:
                raise ValueError("requested profile ID conflicts with selected session ready profile")
            profile_id = logged_profile or args.profile_id or config.default_profile_id
            identity_source = "trace_ready" if logged_profile else (
                "caller_explicit_assumption" if args.profile_id else "caller_default_assumption"
            )
            profile = config.profiles[profile_id].asr
            settings = lp.silero_config(args.vad_model, profile.vad_pause_ms)
            settings.num_threads = 1
            vad = sherpa_onnx.VoiceActivityDetector(settings, buffer_size_in_seconds=120)
            sg = lp._SmartSegmenter(vad, max_segment_s=profile.max_segment_s,
                                    overlap_ms=profile.overlap_ms,
                                    vad_preroll_ms=profile.vad_preroll_ms,
                                    vad_postroll_ms=profile.vad_postroll_ms)
            result.update({"session_id": session_id, "profile_id": profile_id,
                           "profile_identity_source": identity_source,
                           "segmenter_config": {"max_segment_s": profile.max_segment_s,
                                                "vad_pause_ms": profile.vad_pause_ms,
                                                "overlap_ms": profile.overlap_ms,
                                                "vad_preroll_ms": profile.vad_preroll_ms,
                                                "vad_postroll_ms": profile.vad_postroll_ms}})
            result.update(measure(pcm, groups, sg))
        except Exception as exc:
            # Do not echo arbitrary trace content or application config values.
            result["status"] = "BLOCKED"
            result["reason"] = str(exc) if type(exc) is ValueError else type(exc).__name__
        json.dump(result, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(f"{result['status']}: {args.output}")
    return 0 if result["status"] == "MEASURED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
