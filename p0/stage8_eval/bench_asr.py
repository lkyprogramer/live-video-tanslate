"""T4 & T5 ASR runner: frozen semantic-unit spans, NeMo A0 ablations, and G3 ASR challenger screening."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

from p0.stage8_eval.contracts import load_manifest, sha256_file
from p0.stage8_eval.score import nearest_rank_quantile, score_asr
from subtitle_service.audio_span_contract import RATE, right_collar_delay_ms
from subtitle_service.quality_types import AudioSpan


def build_ep01_dev60_units(
    stratified_120_path: Path,
    *,
    out_path: Path | None = None,
    per_category: int = 12,
) -> list[dict[str, Any]]:
    """Build deterministic frozen 60-unit EP01 dev cohort (12 per category, preserving short <=4 cues)."""
    raw_rows = json.loads(stratified_120_path.read_text(encoding="utf-8"))
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in sorted(raw_rows, key=lambda r: int(r["cue_idx"])):
        by_cat.setdefault(str(row["category"]), []).append(row)

    units: list[dict[str, Any]] = []
    for cat in sorted(by_cat):
        bucket = by_cat[cat]
        shorts = [r for r in bucket if len(r["clean_jp"].strip()) <= 5]
        others = [r for r in bucket if len(r["clean_jp"].strip()) > 5]
        chosen = (shorts[:2] + others)[:per_category]
        if len(chosen) < per_category:
            chosen = bucket[:per_category]
        for r in chosen:
            st_s = float(r["start_s"])
            en_s = float(r["end_s"])
            units.append({
                "unit_id": f"ep01-c{int(r['cue_idx']):04d}",
                "cue_idx": int(r["cue_idx"]),
                "category": cat,
                "start_s": st_s,
                "end_s": en_s,
                "start_sample": int(round(st_s * RATE)),
                "end_sample": int(round(en_s * RATE)),
                "reference_ja": str(r["clean_jp"]),
                "gold_zh": str(r.get("gold_zh", "")),
                "eligible": True,
            })
    units.sort(key=lambda u: u["start_sample"])
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            "".join(json.dumps(u, ensure_ascii=False) + "\n" for u in units),
            encoding="utf-8",
        )
    return units


def run_asr_units(
    adapter,
    pcm_f32: np.ndarray,
    units: list[dict[str, Any]],
    *,
    left_context_s: float = 0.0,
    right_collar_ms: int = 0,
    options: dict[str, Any] | None = None,
    session_id: str = "dev60",
) -> dict[str, Any]:
    """Run causal same-span ASR inference serially on frozen units without future leakage."""
    total_samples = int(len(pcm_f32))
    left_samples = int(round(max(0.0, left_context_s) * RATE))
    right_samples = int(round(max(0, right_collar_ms) * RATE / 1000.0))

    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    ok_latencies: list[float] = []
    predict_ms: list[float] = []
    decode_ms: list[float] = []
    buckets: dict[int, int] = {}
    empty_count = 0
    failed_unit_count = 0
    missing_timing_count = 0
    error_flags_count: dict[str, int] = {}
    collar_delays: list[float] = []
    peak_mlx = 0.0

    for unit in units:
        t_start = int(unit["start_sample"])
        t_end = min(total_samples, int(unit["end_sample"]))
        in_start = max(0, t_start - left_samples)
        in_end = min(total_samples, t_end + right_samples)
        span = AudioSpan(
            session_id=session_id,
            epoch=0,
            target_start=t_start,
            target_end=t_end,
            input_start=in_start,
            input_end=in_end,
            captured_end=in_end,
            sample_rate=RATE,
        )
        collar_delays.append(right_collar_delay_ms(span))
        hyp = adapter.transcribe(pcm_f32[in_start:in_end], span, options=options)
        txt = hyp.text_ja.strip()
        if not txt:
            empty_count += 1
        flags = [str(fl) for fl in (hyp.flags or [])]
        raw_tot = hyp.timing.get("total_ms")
        valid_tot = (
            isinstance(raw_tot, (int, float))
            and not isinstance(raw_tot, bool)
            and math.isfinite(float(raw_tot))
            and float(raw_tot) >= 0.0
        )
        if not valid_tot:
            missing_timing_count += 1
            if "timing_missing" not in flags:
                flags.append("timing_missing")
            tot_ms: float | None = None
        else:
            tot_ms = float(raw_tot)

        is_failed = any(
            fl.startswith(("ane_error_", "native_error"))
            or fl in {
                "error",
                "ane_retired",
                "ane_too_long",
                "ane_unavailable",
                "timeout",
                "cancelled",
                "backend_error",
                "timing_missing",
            }
            for fl in flags
        )
        if tot_ms is not None:
            latencies.append(tot_ms)
            if not is_failed:
                ok_latencies.append(tot_ms)
        if is_failed:
            failed_unit_count += 1
        for fl in flags:
            error_flags_count[fl] = error_flags_count.get(fl, 0) + 1
        if "predict_ms" in hyp.timing:
            raw_pred = hyp.timing["predict_ms"]
            if (
                isinstance(raw_pred, (int, float))
                and not isinstance(raw_pred, bool)
                and math.isfinite(float(raw_pred))
                and float(raw_pred) >= 0.0
            ):
                predict_ms.append(float(raw_pred))
        if "decode_ms" in hyp.timing:
            raw_dec = hyp.timing["decode_ms"]
            if (
                isinstance(raw_dec, (int, float))
                and not isinstance(raw_dec, bool)
                and math.isfinite(float(raw_dec))
                and float(raw_dec) >= 0.0
            ):
                decode_ms.append(float(raw_dec))
        raw_bm = hyp.timing.get("bucket_mel")
        if (
            isinstance(raw_bm, (int, float))
            and not isinstance(raw_bm, bool)
            and math.isfinite(float(raw_bm))
            and int(raw_bm) > 0
        ):
            bm = int(raw_bm)
            buckets[bm] = buckets.get(bm, 0) + 1
        raw_mlx = hyp.timing.get("peak_mlx_mib")
        if (
            isinstance(raw_mlx, (int, float))
            and not isinstance(raw_mlx, bool)
            and math.isfinite(float(raw_mlx))
            and float(raw_mlx) > 0.0
        ):
            peak_mlx = max(peak_mlx, float(raw_mlx))

        cer_v2_row = score_asr(unit["reference_ja"], txt, "cer_v2")
        rows.append({
            "unit_id": unit["unit_id"],
            "cue_idx": unit.get("cue_idx"),
            "category": unit.get("category"),
            "target_start": t_start,
            "target_end": t_end,
            "input_start": in_start,
            "input_end": in_end,
            "reference_ja": unit["reference_ja"],
            "hyp_ja": txt,
            "cer_v2": cer_v2_row["cer"],
            "S": cer_v2_row["S"],
            "D": cer_v2_row["D"],
            "I": cer_v2_row["I"],
            "N": cer_v2_row["N"],
            "total_ms": tot_ms,
            "timing": hyp.timing,
            "flags": flags,
        })

    ref_all = "".join(str(u["reference_ja"]) for u in units)
    hyp_all = "".join(r["hyp_ja"] for r in rows)
    cer_v2_full = score_asr(ref_all, hyp_all, "cer_v2")
    legacy_full = score_asr(ref_all, hyp_all, "legacy_cer")
    sum_s = sum(int(r["S"]) for r in rows)
    sum_d = sum(int(r["D"]) for r in rows)
    sum_i = sum(int(r["I"]) for r in rows)
    sum_n = sum(int(r["N"]) for r in rows)
    cer_v2_per_unit = {
        "S": sum_s,
        "D": sum_d,
        "I": sum_i,
        "N": sum_n,
        "cer": round((sum_s + sum_d + sum_i) / max(1, sum_n), 4),
    }
    latency_complete = missing_timing_count == 0 and len(latencies) == len(rows)
    summary = {
        "units": len(rows),
        "empty_count": empty_count,
        "empty_unit_count": empty_count,
        "failed_unit_count": failed_unit_count,
        "missing_timing_count": missing_timing_count,
        "latency_complete": latency_complete,
        "error_flags_count": error_flags_count,
        "left_context_s": left_context_s,
        "right_collar_ms": right_collar_ms,
        "extra_collar_delay_ms": round(sum(collar_delays) / max(1, len(collar_delays)), 2),
        "latency_p50_ms": nearest_rank_quantile(latencies, 0.50) if latency_complete and latencies else None,
        "latency_p95_ms": nearest_rank_quantile(latencies, 0.95) if latency_complete and latencies else None,
        "latency_ok_p50_ms": nearest_rank_quantile(ok_latencies, 0.50) if ok_latencies else None,
        "latency_ok_p95_ms": nearest_rank_quantile(ok_latencies, 0.95) if ok_latencies else None,
        "predict_p50_ms": nearest_rank_quantile(predict_ms, 0.50) if predict_ms else None,
        "decode_p50_ms": nearest_rank_quantile(decode_ms, 0.50) if decode_ms else None,
        "buckets": buckets,
        "peak_mlx_mib": round(peak_mlx, 2) if peak_mlx > 0 else None,
        "cer_v2": cer_v2_full,
        "cer_v2_concat": cer_v2_full,
        "cer_v2_per_unit": cer_v2_per_unit,
        "legacy_cer": legacy_full,
    }
    return {"summary": summary, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 8 ASR manifest contract validator (inference runs via run_t5_batch2 / run_round1_nemotron)")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Explicitly confirm manifest/output path validation without running ASR inference",
    )
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    if args.arm != (manifest.get("arm") or {}).get("arm_id"):
        sys.stderr.write(f"arm mismatch: --arm={args.arm} != manifest arm_id\n")
        return 2
    manifest_out = (manifest.get("execution") or {}).get("output_dir")
    if manifest_out and Path(args.out).resolve() != Path(manifest_out).resolve():
        sys.stderr.write(f"out mismatch: --out={args.out} != manifest output_dir={manifest_out}\n")
        return 2
    if not args.validate_only:
        sys.stderr.write(
            "bench_asr CLI is a manifest validator only and does not execute ASR inference. "
            "Pass --validate-only for validation, or use p0.stage8_eval.run_t5_batch2 / run_round1_nemotron for inference.\n"
        )
        return 2

    sys.stderr.write(f"bench_asr CLI validated (--validate-only) for arm={args.arm}.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
