"""Paired Stage 8 ASR screen on frozen development spans and a real-time PCM replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import resource
import subprocess
import time
from typing import Any

import numpy as np
import sherpa_onnx

from p0.stage8_eval.bench_asr import run_asr_units
from p0.stage8_eval.contracts import sha256_file
from p0.stage8_eval.score import nearest_rank_quantile, normalize_ja_v2, score_asr
from subtitle_service.audio_span_contract import RATE
from subtitle_service.quality_types import ASRHypothesis, AudioSpan


FRAME_SAMPLES = 1024  # Browser's 64 ms transport frame at 16 kHz.
LANGUAGE = "ja-JP"  # Exact prompt key in both encoder artifacts.
MODEL_FILES = {
    "encoder": "encoder.int8.onnx",
    "decoder": "decoder.int8.onnx",
    "joiner": "joiner.int8.onnx",
    "tokens": "tokens.txt",
}


def decode_stream(recognizer, pcm: np.ndarray, *, tail: np.ndarray, paced: bool = False) -> dict[str, Any]:
    stream = recognizer.create_stream()
    stream.set_option("language", LANGUAGE)
    start = time.perf_counter()
    compute_ms = 0.0
    last_text = ""
    partials = []
    max_feed_lag_ms = 0.0
    decoded_calls = 0
    last_frame_at = start

    for offset in range(0, len(pcm), FRAME_SAMPLES):
        frame = pcm[offset : offset + FRAME_SAMPLES]
        captured_samples = offset + len(frame)
        due = start + captured_samples / RATE
        if paced and (remaining := due - time.perf_counter()) > 0:
            time.sleep(remaining)
        began = time.perf_counter()
        last_frame_at = began
        if paced:
            max_feed_lag_ms = max(max_feed_lag_ms, (began - due) * 1000)
        stream.accept_waveform(RATE, frame.tolist())
        calls_before = decoded_calls
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
            decoded_calls += 1
        if decoded_calls != calls_before:
            text = recognizer.get_result(stream)
            if text != last_text:
                partials.append({
                    "captured_samples": captured_samples,
                    "elapsed_ms": round((time.perf_counter() - start) * 1000, 3),
                    "text_ja": text,
                })
                last_text = text
        compute_ms += (time.perf_counter() - began) * 1000

    eof = time.perf_counter()
    # The transducer requires a complete feature window. Flush with synthetic
    # zeros after the last real frame, with no lookahead into the next cue.
    stream.accept_waveform(RATE, tail.tolist())
    stream.input_finished()
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)
        decoded_calls += 1
    result = recognizer.get_result_all(stream)
    done = time.perf_counter()
    return {
        "text_ja": result.text.strip(),
        "tokens": list(result.tokens),
        "token_times_s": list(result.timestamps),
        "partials": partials,
        "timing": {
            "total_ms": round(compute_ms + (done - eof) * 1000, 3),
            "eof_to_result_ms": round((done - eof) * 1000, 3),
            "last_real_frame_to_result_ms": round((done - last_frame_at) * 1000, 3),
            "wall_ms": round((done - start) * 1000, 3),
            "max_feed_lag_ms": round(max_feed_lag_ms, 3) if paced else None,
            "decode_calls": decoded_calls,
        },
    }


class NemotronAdapter:
    def __init__(self, model_path: Path, *, threads: int, tail_ms: int, model_key: str) -> None:
        self.model_key = model_key
        self.tail = np.zeros(tail_ms * RATE // 1000, dtype=np.float32)
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            **{key: str(model_path / name) for key, name in MODEL_FILES.items()},
            sample_rate=RATE,
            feature_dim=128,
            num_threads=threads,
            provider="cpu",
            decoding_method="greedy_search",
        )
        decode_stream(self.recognizer, np.zeros(RATE, dtype=np.float32), tail=self.tail)

    def transcribe(self, pcm: np.ndarray, span: AudioSpan, options=None) -> ASRHypothesis:
        result = decode_stream(self.recognizer, pcm, tail=self.tail)
        return ASRHypothesis(
            span=span,
            text_ja=result["text_ja"],
            model_key=self.model_key,
            variant="560ms-int8-greedy-cpu",
            timing=result["timing"],
        )


def _is_delivered(row: dict[str, Any]) -> bool:
    return bool(normalize_ja_v2(row["hyp_ja"])) and not row["flags"]


def _summarize_layers(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in rows if _is_delivered(row)]
    delivered = [
        row if _is_delivered(row) else {**row, "hyp_ja": "", "timing": {"total_ms": None}}
        for row in rows
    ]
    layers = {}
    for name, layer in (("diagnostic_raw", rows), ("valid_only", valid), ("delivered", delivered)):
        counts = {key: 0 for key in ("S", "D", "I", "N")}
        for row in layer:
            score = score_asr(row["reference_ja"], row["hyp_ja"], "cer_v2")
            for key in counts:
                counts[key] += score[key]
        latencies = [row["timing"]["total_ms"] for row in layer]
        layers[name] = {
            "n": len(layer),
            "cer_v2_counts": counts,
            "cer_v2_per_unit": (counts["S"] + counts["D"] + counts["I"]) / counts["N"] if counts["N"] else None,
            "p50_ms": nearest_rank_quantile(latencies, .50),
            "p95_ms": nearest_rank_quantile(latencies, .95),
        }
    return {"eligible_n": len(rows), "nonempty_deliveries": len(valid), **layers}


def _compare(base: dict[str, Any], challenger: dict[str, Any]) -> dict[str, Any]:
    by_category: dict[str, dict[str, int]] = {}
    for br, cr in zip(base["rows"], challenger["rows"], strict=True):
        if br["unit_id"] != cr["unit_id"] or br["N"] != cr["N"]:
            raise ValueError(f"ASR arms are not paired at {br['unit_id']}")
        old = br["S"] + br["D"] + br["I"] if _is_delivered(br) else br["N"]
        new = cr["S"] + cr["D"] + cr["I"] if _is_delivered(cr) else cr["N"]
        counts = by_category.setdefault(br["category"], {"base_edits": 0, "challenger_edits": 0, "N": 0, "better": 0, "tie": 0, "worse": 0})
        counts["base_edits"] += old
        counts["challenger_edits"] += new
        counts["N"] += br["N"]
        counts["better" if new < old else "worse" if new > old else "tie"] += 1
    n = sum(counts["N"] for counts in by_category.values())
    delta = sum(counts["challenger_edits"] - counts["base_edits"] for counts in by_category.values())
    return {"unit_cer_delta_percentage_points": 100 * delta / n, "edit_delta": delta, "by_category": by_category}


def _music_slice_probe(adapter, pcm: np.ndarray, bounds: list[int]) -> dict[str, Any]:
    begin, end = bounds
    step = RATE * 5 // 2
    rows = []
    for start in range(begin, end, step):
        stop = min(start + step, end)
        span = AudioSpan(
            session_id="music-cue", epoch=0, target_start=start, target_end=stop,
            input_start=start, input_end=stop, captured_end=stop, sample_rate=RATE,
        )
        hyp = adapter.transcribe(pcm[start:stop], span)
        rows.append({
            "target_start": start, "target_end": stop, "hyp_ja": hyp.text_ja,
            "chars": len(normalize_ja_v2(hyp.text_ja)), "flags": hyp.flags,
        })
    return {"rows": rows, "annotated_music_only_slices_with_text": sum(r["chars"] > 0 for r in rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcm", required=True, type=Path, help="16 kHz mono signed 16-bit little-endian PCM")
    parser.add_argument("--media", required=True, type=Path, help="Source media file to identify in evidence")
    parser.add_argument("--units", required=True, type=Path)
    parser.add_argument("--ane-dir", required=True, type=Path)
    parser.add_argument("--reazon-gguf", required=True, type=Path)
    parser.add_argument("--dena", type=Path, default=None)
    parser.add_argument("--nvidia", type=Path)
    parser.add_argument("--vad-path", type=Path, default=None)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--threads", default=4, type=int)
    parser.add_argument("--tail-ms", default=800, type=int)
    parser.add_argument("--replay", type=float, nargs=2, metavar=("START", "END"))
    parser.add_argument("--annotated-music", type=float, nargs=2, metavar=("START", "END"))
    args = parser.parse_args()
    if args.threads < 1 or args.tail_ms < 0:
        parser.error("threads must be positive and tail-ms must be non-negative")
    if args.replay is not None and args.dena is None:
        parser.error("--replay currently requires --dena")

    units = [json.loads(line) for line in args.units.read_text(encoding="utf-8").splitlines() if line]
    pcm = np.fromfile(args.pcm, dtype="<i2").astype(np.float32) / 32768
    if len(units) != 60 or len({u["unit_id"] for u in units}) != 60:
        raise ValueError("expected 60 unique frozen development units")
    if any(not (u["eligible"] and u["reference_ja"] and 0 <= u["start_sample"] < u["end_sample"] <= len(pcm)) for u in units):
        raise ValueError("unit has a missing reference, is ineligible or lies outside the PCM")
    intervals = {}
    for name, bounds in (("replay", args.replay), ("annotated_music", args.annotated_music)):
        if bounds is not None:
            begin, end = [round(bound * RATE) for bound in bounds]
            if not 0 <= begin < end <= len(pcm):
                raise ValueError(f"{name} window lies outside the PCM")
            intervals[name] = [begin, end]

    candidate_dirs: dict[str, Path] = {}
    if args.dena is not None:
        candidate_dirs["dena_nemotron"] = args.dena
    if args.nvidia:
        candidate_dirs["nvidia_nemotron"] = args.nvidia
    resolved_vad = (
        args.vad_path
        if args.vad_path is not None
        else (args.ane_dir.parent / "reazonspeech-assets/silero_vad.onnx")
    )
    if not resolved_vad.is_file():
        raise RuntimeError(f"BLOCKED: silero_vad.onnx missing at {resolved_vad}")
    assets = [args.media, args.pcm, args.units, args.reazon_gguf, resolved_vad]
    assets.extend(p for p in sorted(args.ane_dir.rglob("*")) if p.is_file())
    assets.extend(directory / name for directory in candidate_dirs.values() for name in MODEL_FILES.values())
    repo = Path(__file__).resolve().parents[2]
    manifest = {
        "cohort": "EP01 Dev60 SRT spans",
        "platform": platform.platform(),
        "sherpa_onnx": sherpa_onnx.__version__,
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "runner_sha256": sha256_file(Path(__file__)),
        "assets": [{"path": str(p.resolve()), "sha256": sha256_file(p)} for p in assets],
        "settings": {
            "ane_hybrid_pad_ms": 500,
            "cpu_threads": args.threads,
            "sherpa_frame_ms": 64,
            "sherpa_chunk_ms": 560,
            "sherpa_tail_ms": args.tail_ms,
            "sherpa_language": LANGUAGE,
            "probe_media_sample_bounds": intervals,
        },
    }

    def save(name: str, data: dict[str, Any]) -> None:
        (args.out / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    args.out.mkdir(parents=True, exist_ok=True)
    save("manifest", manifest)
    from p0.stage8_eval.model_adapters import NeMoAneASRAdapter

    adapter = NeMoAneASRAdapter(args.ane_dir, args.reazon_gguf, vad_path=args.vad_path)
    music_probes = {}
    try:
        baseline = run_asr_units(adapter, pcm, units)
        save("reazon_ane", baseline)
        if "annotated_music" in intervals:
            music_probes["reazon_ane"] = _music_slice_probe(adapter, pcm, intervals["annotated_music"])
    finally:
        adapter.close()
    arms = {"reazon_ane": {"bench_asr": baseline["summary"], "layers": _summarize_layers(baseline["rows"])}}
    comparisons = {}
    for name, path in candidate_dirs.items():
        print(f"[ASR] {name}", flush=True)
        online = NemotronAdapter(path, threads=args.threads, tail_ms=args.tail_ms, model_key=name)
        results = run_asr_units(online, pcm, units)
        save(name, results)
        arms[name] = {"bench_asr": results["summary"], "layers": _summarize_layers(results["rows"])}
        comparisons[name] = _compare(baseline, results)
        if "annotated_music" in intervals:
            music_probes[name] = _music_slice_probe(online, pcm, intervals["annotated_music"])
        if "replay" in intervals and name == "dena_nemotron":
            begin, end = intervals["replay"]
            clip = pcm[begin:end]
            paced = decode_stream(online.recognizer, clip, tail=online.tail, paced=True)
            unpaced = decode_stream(online.recognizer, clip, tail=online.tail)
            save(f"{name}_replay", {
                "media_bounds_samples": [begin, end],
                "synthetic_eof_tail_samples": len(online.tail),
                "paced": paced,
                "unpaced": unpaced,
                "match_text": paced["text_ja"] == unpaced["text_ja"],
                "match_tokens": paced["tokens"] == unpaced["tokens"],
                "match_token_times": paced["token_times_s"] == unpaced["token_times_s"],
            })
        del online
    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    save("summary", {
        "arms": arms,
        "versus_reazon": comparisons,
        "annotated_music_probe": music_probes or None,
        "process_peak_rss_mib": round(rss_bytes / (1024**2 if platform.system() == "Darwin" else 1024), 2),
    })


if __name__ == "__main__":
    main()
