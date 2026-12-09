"""Batch 4B Diagnostics: 6.1 ANE vs speech.cpp Parity, 6.2 Merge-First Beam, 6.3 Top-4 N-best."""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np

from p0.stage8_eval.contracts import sha256_file
from p0.stage8_eval.score import nearest_rank_quantile, score_asr
from subtitle_service.audio_span_contract import RATE
from subtitle_service.config import AsrConfig
from subtitle_service.local_pipeline import (
    NeMoAneBridge,
    SpeechCppNeMoRecognizer,
    _NemoAneTimings,
    _NemoAneToken,
    _collapse_repetition,
)

MAIN_ROOT = Path(__file__).resolve().parents[2]
CACHE_ROOT = MAIN_ROOT / ".model-cache"
ANE_DIR = CACHE_ROOT / "nemo-ane"
DYLIB_PATH = CACHE_ROOT / "speech-cpp/libspeech.dylib"
GGUF_PATH = CACHE_ROOT / "speech-cpp/reazonspeech-nemo-619M-v2-Q8_0.gguf"
VAD_PATH = CACHE_ROOT / "reazonspeech-assets/silero_vad.onnx"
UNITS_60_PATH = MAIN_ROOT / "p0/evidence/stage8-batch2-20261126/ep01_dev60_units.jsonl"
A0_REF_PATH = MAIN_ROOT / "p0/evidence/stage8-batch2-20261126/t4_asr/a0_oracle_hybrid_pad500.json"
DEFAULT_OUT = MAIN_ROOT / "p0/evidence/stage8-batch4b-20261127/b4b_asr_diag_summary.json"
WINDOW_END_S = 600.0
_BEEP = frozenset({"ピッ!", "ピッ", "ピッ。"})


class _NemoAneFeatures(ctypes.Structure):
    _fields_ = [
        ("mel_frames", ctypes.c_int32),
        ("enc_frames", ctypes.c_int32),
        ("bucket_mel", ctypes.c_int32),
        ("mel_mean", ctypes.c_double),
        ("mel_std", ctypes.c_double),
        ("enc_l2_norm", ctypes.c_double),
    ]


def select_parity_cohort(rows: list[dict[str, Any]], *, n_hard: int = 20, n_ctrl: int = 10) -> list[dict[str, Any]]:
    """Deterministically select n_hard highest-error rows plus n_ctrl zero-error control rows."""
    ordered_hard = sorted(
        (r for r in rows if (int(r["S"]) + int(r["D"]) + int(r["I"])) > 0),
        key=lambda r: (
            -(int(r["S"]) + int(r["D"]) + int(r["I"])),
            -float(r["cer_v2"]),
            str(r["unit_id"]),
        ),
    )
    ordered_ctrl = sorted(
        (r for r in rows if (int(r["S"]) + int(r["D"]) + int(r["I"])) == 0 and int(r.get("N", 0)) > 0),
        key=lambda r: (-int(r.get("N", 0)), str(r["unit_id"])),
    )
    chosen = ordered_hard[:n_hard] + ordered_ctrl[:n_ctrl]
    return sorted(chosen, key=lambda r: int(r["target_start"]))


def _aggregate_scored_rows(rows: list[dict[str, Any]], *, text_key: str = "hyp_ja") -> dict[str, Any]:
    s = sum(int(r["S"]) for r in rows)
    d = sum(int(r["D"]) for r in rows)
    i = sum(int(r["I"]) for r in rows)
    n = sum(int(r["N"]) for r in rows)
    dist = s + d + i
    ref_all = "".join(str(r["reference_ja"]) for r in rows)
    hyp_all = "".join(str(r.get(text_key, "")) for r in rows)
    concat = score_asr(ref_all, hyp_all, "cer_v2")
    return {
        "units": len(rows),
        "failed_units": sum(1 for r in rows if int(r.get("rc", 0)) != 0),
        "empty_units": sum(1 for r in rows if not str(r.get(text_key, "")).strip()),
        "per_unit_cer": round(dist / max(1, n), 6),
        "per_unit_counts": {"S": s, "D": d, "I": i, "N": n, "dist": dist},
        "concat_cer": concat["cer"],
        "concat_counts": {"S": concat["S"], "D": concat["D"], "I": concat["I"], "N": concat["N"]},
    }


def summarize_parity(ref_rows: list[dict[str, Any]], cand_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare a candidate ASR backend against a reference backend on aligned units."""
    if len(ref_rows) != len(cand_rows):
        raise ValueError(f"parity row count mismatch: ref={len(ref_rows)} cand={len(cand_rows)}")
    cand_map = {str(r["unit_id"]): r for r in cand_rows}
    if len(cand_map) != len(cand_rows):
        raise ValueError("duplicate unit_id in cand_rows")
    exact_match = 0
    ref_ok_cand_err = 0
    cand_ok_ref_err = 0
    both_ok = 0
    both_err = 0
    better = 0
    worse = 0
    tie = 0
    net_edit_delta = 0
    matched_ref: list[dict[str, Any]] = []
    matched_cand: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []

    for rr in ref_rows:
        uid = str(rr["unit_id"])
        cr = cand_map.get(uid)
        if cr is None:
            raise ValueError(f"missing unit_id in cand_rows: {uid}")
        matched_ref.append(rr)
        matched_cand.append(cr)
        re_ = int(rr["S"]) + int(rr["D"]) + int(rr["I"])
        ce = int(cr["S"]) + int(cr["D"]) + int(cr["I"])
        net_edit_delta += ce - re_
        if str(rr["hyp_ja"]) == str(cr["hyp_ja"]):
            exact_match += 1
        if ce < re_:
            better += 1
        elif ce > re_:
            worse += 1
        else:
            tie += 1
        if re_ == 0 and ce == 0:
            both_ok += 1
        elif re_ == 0 and ce > 0:
            ref_ok_cand_err += 1
        elif re_ > 0 and ce == 0:
            cand_ok_ref_err += 1
        else:
            both_err += 1
        if ce != re_ or str(rr["hyp_ja"]) != str(cr["hyp_ja"]):
            disagreements.append({
                "unit_id": uid,
                "ref_ja": rr["reference_ja"],
                "ref_hyp": rr["hyp_ja"],
                "cand_hyp": cr["hyp_ja"],
                "ref_err": re_,
                "cand_err": ce,
            })

    disagreements.sort(key=lambda x: (-abs(int(x["cand_err"]) - int(x["ref_err"])), str(x["unit_id"])))
    ref_agg = _aggregate_scored_rows(matched_ref)
    cand_agg = _aggregate_scored_rows(matched_cand)
    return {
        "units": len(matched_ref),
        "exact_text_match": exact_match,
        "exact_match_rate": round(exact_match / max(1, len(matched_ref)), 4),
        "ref": ref_agg,
        "cand": cand_agg,
        "cer_delta_per_unit": round(cand_agg["per_unit_cer"] - ref_agg["per_unit_cer"], 6),
        "net_edit_delta": net_edit_delta,
        "better_units": better,
        "worse_units": worse,
        "tie_units": tie,
        "both_ok": both_ok,
        "both_err": both_err,
        "ref_ok_cand_err": ref_ok_cand_err,
        "cand_ok_ref_err": cand_ok_ref_err,
        "top_disagreements": disagreements[:12],
    }


def summarize_nbest(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure Top-1 vs Oracle Top-K N-best recoverable headroom without filtering failures."""
    top1_dist = 0
    oracle_dist = 0
    total_n = 0
    err_units = 0
    recoverable_units = 0
    exact_recover_units = 0
    cand_counts: list[int] = []
    margins: list[float] = []
    recoverable_examples: list[dict[str, Any]] = []

    for r in rows:
        n = int(r["N"])
        total_n += n
        t1_err = int(r["S"]) + int(r["D"]) + int(r["I"])
        top1_dist += t1_err
        nbest = list(r.get("nbest") or [])
        cand_counts.append(len(nbest))
        if len(nbest) >= 2:
            margins.append(float(nbest[0]["norm_score"]) - float(nbest[1]["norm_score"]))

        best_cand = None
        best_err = t1_err
        for cand in nbest:
            sc = score_asr(str(r["reference_ja"]), str(cand.get("text", "")), "cer_v2")
            ce = int(sc["dist"])
            if ce < best_err:
                best_err = ce
                best_cand = {"rank": cand.get("rank"), "text": cand.get("text", ""), "err": ce, "cer": sc["cer"]}
        oracle_dist += best_err

        if t1_err > 0:
            err_units += 1
            if best_cand is not None:
                recoverable_units += 1
                if best_cand["err"] == 0:
                    exact_recover_units += 1
                recoverable_examples.append({
                    "unit_id": r["unit_id"],
                    "ref_ja": r["reference_ja"],
                    "top1_hyp": r["hyp_ja"],
                    "top1_err": t1_err,
                    "oracle_cand": best_cand,
                })

    top1_cer = round(top1_dist / max(1, total_n), 6)
    oracle_cer = round(oracle_dist / max(1, total_n), 6)
    return {
        "units": len(rows),
        "N": total_n,
        "top1_dist": top1_dist,
        "oracle_top4_dist": oracle_dist,
        "edit_reduction": top1_dist - oracle_dist,
        "top1_cer_v2": top1_cer,
        "oracle_top4_cer_v2": oracle_cer,
        "cer_headroom": round(top1_cer - oracle_cer, 6),
        "err_units": err_units,
        "recoverable_err_units": recoverable_units,
        "exact_zero_err_recoverable_units": exact_recover_units,
        "recoverable_rate_on_err_units": round(recoverable_units / max(1, err_units), 4),
        "avg_unique_candidates": round(sum(cand_counts) / max(1, len(cand_counts)), 3),
        "mean_top1_top2_norm_margin": round(sum(margins) / max(1, len(margins)), 6) if margins else None,
        "examples": recoverable_examples[:12],
    }


def summarize_beam_comparison(
    base_rows: list[dict[str, Any]],
    exp_rows: list[dict[str, Any]],
    *,
    triggered_only: bool = False,
) -> dict[str, Any]:
    """Compare base vs experiment decoding strategy, optionally restricted to beam-triggered subset."""
    if len(base_rows) != len(exp_rows):
        raise ValueError(f"beam comparison row count mismatch: base={len(base_rows)} exp={len(exp_rows)}")
    exp_map = {str(r["unit_id"]): r for r in exp_rows}
    if len(exp_map) != len(exp_rows):
        raise ValueError("duplicate unit_id in exp_rows")
    b_sub: list[dict[str, Any]] = []
    e_sub: list[dict[str, Any]] = []
    better = worse = tie = net_edit_delta = 0
    changed_text = 0
    same_text_diff_frames = 0
    base_dec_ms: list[float | None] = []
    exp_dec_ms: list[float | None] = []
    base_tot_ms: list[float | None] = []
    exp_tot_ms: list[float | None] = []
    diffs: list[dict[str, Any]] = []

    for br in base_rows:
        uid = str(br["unit_id"])
        er = exp_map.get(uid)
        if er is None:
            raise ValueError(f"missing unit_id in exp_rows: {uid}")
        if triggered_only and not (br.get("beam_triggered") or er.get("beam_triggered")):
            continue
        b_sub.append(br)
        e_sub.append(er)
        be = int(br["S"]) + int(br["D"]) + int(br["I"])
        ee = int(er["S"]) + int(er["D"]) + int(er["I"])
        net_edit_delta += ee - be
        if ee < be:
            better += 1
        elif ee > be:
            worse += 1
        else:
            tie += 1
        if str(br["hyp_ja"]) != str(er["hyp_ja"]):
            changed_text += 1
            diffs.append({
                "unit_id": uid,
                "ref_ja": br["reference_ja"],
                "base_hyp": br["hyp_ja"],
                "exp_hyp": er["hyp_ja"],
                "base_err": be,
                "exp_err": ee,
            })
        elif br.get("token_frames") != er.get("token_frames"):
            same_text_diff_frames += 1

        bt = br.get("timing") or {}
        et = er.get("timing") or {}
        base_dec_ms.append(float(bt["decode_ms"]) if bt.get("decode_ms") is not None else None)
        exp_dec_ms.append(float(et["decode_ms"]) if et.get("decode_ms") is not None else None)
        base_tot_ms.append(float(bt["total_ms"]) if bt.get("total_ms") is not None else None)
        exp_tot_ms.append(float(et["total_ms"]) if et.get("total_ms") is not None else None)

    b_agg = _aggregate_scored_rows(b_sub)
    e_agg = _aggregate_scored_rows(e_sub)
    return {
        "units": len(b_sub),
        "triggered_only": triggered_only,
        "base": b_agg,
        "exp": e_agg,
        "cer_delta_per_unit": round(e_agg["per_unit_cer"] - b_agg["per_unit_cer"], 6),
        "better_units": better,
        "worse_units": worse,
        "tie_units": tie,
        "net_edit_delta": net_edit_delta,
        "changed_text_units": changed_text,
        "same_text_diff_frames_units": same_text_diff_frames,
        "base_decode_p50_ms": nearest_rank_quantile(base_dec_ms, 0.50),
        "base_decode_p95_ms": nearest_rank_quantile(base_dec_ms, 0.95),
        "exp_decode_p50_ms": nearest_rank_quantile(exp_dec_ms, 0.50),
        "exp_decode_p95_ms": nearest_rank_quantile(exp_dec_ms, 0.95),
        "base_total_p50_ms": nearest_rank_quantile(base_tot_ms, 0.50),
        "base_total_p95_ms": nearest_rank_quantile(base_tot_ms, 0.95),
        "exp_total_p50_ms": nearest_rank_quantile(exp_tot_ms, 0.50),
        "exp_total_p95_ms": nearest_rank_quantile(exp_tot_ms, 0.95),
        "changed_examples": diffs[:12],
    }


def _configure_diag_lib(lib: Any) -> None:
    lib.nemo_ane_transcribe_diag.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        NeMoAneBridge._CANCEL_CB,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_NemoAneToken),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.nemo_ane_transcribe_diag.restype = ctypes.c_int
    lib.nemo_ane_inspect_features.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(_NemoAneFeatures),
    ]
    lib.nemo_ane_inspect_features.restype = ctypes.c_int


def _clean_ja_out(text: str) -> str:
    txt = text.strip()
    if txt in _BEEP:
        return ""
    return _collapse_repetition(txt)


def _run_ane_diag_units(
    bridge: NeMoAneBridge,
    pcm_f32: np.ndarray,
    units: list[dict[str, Any]],
    *,
    mode: int,
    pad_ms: int = 500,
    inspect_features: bool = False,
) -> list[dict[str, Any]]:
    _configure_diag_lib(bridge._lib)
    pad_samples = int(round(pad_ms * RATE / 1000.0))
    rows: list[dict[str, Any]] = []
    out_buf = ctypes.create_string_buffer(8192)
    nbest_buf = ctypes.create_string_buffer(32768)
    max_toks = 1024
    toks = (_NemoAneToken * max_toks)()
    n_toks = ctypes.c_int32(0)
    triggered = ctypes.c_int32(0)
    feat = _NemoAneFeatures()
    t_struct = _NemoAneTimings()

    for u in units:
        st = int(u["start_sample"])
        en = min(len(pcm_f32), int(u["end_sample"]))
        seg = np.ascontiguousarray(pcm_f32[st:en], dtype=np.float32)
        out_buf.value = b""
        nbest_buf.value = b"[]"
        n_toks.value = 0
        triggered.value = 0
        t0 = time.perf_counter()
        rc = bridge._lib.nemo_ane_transcribe_diag(
            bridge._handle,
            seg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(seg.size),
            pad_samples,
            int(mode),
            bridge._CANCEL_CB(),
            None,
            out_buf,
            8192,
            toks,
            max_toks,
            ctypes.byref(n_toks),
            ctypes.byref(triggered),
            nbest_buf,
            32768,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if rc == 0:
            txt = _clean_ja_out(out_buf.value.decode("utf-8", "replace"))
            timing: dict[str, Any] = {"total_ms": round(wall_ms, 2)}
            if bridge._lib.nemo_ane_last_timings(bridge._handle, ctypes.byref(t_struct)) == 0:
                timing.update({
                    "frontend_ms": round(float(t_struct.frontend_ms), 2),
                    "predict_ms": round(float(t_struct.predict_ms), 2),
                    "output_copy_ms": round(float(t_struct.output_copy_ms), 2),
                    "decode_ms": round(float(t_struct.decode_ms), 2),
                    "native_total_ms": round(float(t_struct.total_ms), 2),
                    "bucket_mel": int(t_struct.bucket_mel),
                    "mel_frames": int(t_struct.mel_frames),
                    "enc_frames": int(t_struct.enc_frames),
                })
            raw_nbest = json.loads(nbest_buf.value.decode("utf-8", "replace"))
            nbest = [{**c, "text": _clean_ja_out(str(c.get("text", "")))} for c in raw_nbest]
            cnt = min(max(0, int(n_toks.value)), max_toks)
            token_frames = [int(toks[i].frame) for i in range(cnt)]
            beam_triggered = bool(triggered.value)
        else:
            txt = ""
            timing = {"total_ms": None, "decode_ms": None}
            nbest = []
            token_frames = []
            beam_triggered = False

        feat_dict: dict[str, Any] | None = None
        if inspect_features:
            f_rc = bridge._lib.nemo_ane_inspect_features(
                bridge._handle,
                seg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(seg.size),
                pad_samples,
                ctypes.byref(feat),
            )
            rms = float(np.sqrt(np.mean(seg * seg))) if seg.size > 0 else 0.0
            peak = float(np.max(np.abs(seg))) if seg.size > 0 else 0.0
            feat_dict = {
                "pcm_rms": round(rms, 6),
                "pcm_peak": round(peak, 6),
                "audio_s": round(float(seg.size) / RATE, 3),
                "mel_frames": int(feat.mel_frames) if f_rc == 0 else None,
                "enc_frames": int(feat.enc_frames) if f_rc == 0 else None,
                "bucket_mel": int(feat.bucket_mel) if f_rc == 0 else None,
                "mel_mean": round(float(feat.mel_mean), 4) if f_rc == 0 else None,
                "mel_std": round(float(feat.mel_std), 4) if f_rc == 0 else None,
                "enc_l2_norm": round(float(feat.enc_l2_norm), 4) if f_rc == 0 else None,
            }

        sc = score_asr(str(u["reference_ja"]), txt, "cer_v2")
        rows.append({
            "unit_id": str(u["unit_id"]),
            "cue_idx": u.get("cue_idx"),
            "category": u.get("category"),
            "target_start": st,
            "target_end": en,
            "reference_ja": str(u["reference_ja"]),
            "hyp_ja": txt,
            "S": sc["S"],
            "D": sc["D"],
            "I": sc["I"],
            "N": sc["N"],
            "cer_v2": sc["cer"],
            "rc": int(rc),
            "beam_triggered": beam_triggered,
            "token_frames": token_frames,
            "nbest": nbest,
            "timing": timing,
            "features": feat_dict,
        })
    return rows


def _run_speech_cpp_units(
    device: str,
    decoding: str,
    pcm_f32: np.ndarray,
    units: list[dict[str, Any]],
    *,
    pad_ms: int = 500,
    threads: int = 6,
) -> list[dict[str, Any]]:
    cfg = AsrConfig(
        type="speech_cpp_nemo",
        model_file=GGUF_PATH.name,
        threads=threads,
        decoding=decoding,
        device=device,
        pad_ms=pad_ms,
    )
    rec = SpeechCppNeMoRecognizer(DYLIB_PATH, GGUF_PATH, VAD_PATH, cfg)
    rows: list[dict[str, Any]] = []
    try:
        for u in units:
            st = int(u["start_sample"])
            en = min(len(pcm_f32), int(u["end_sample"]))
            seg = np.ascontiguousarray(pcm_f32[st:en], dtype=np.float32)
            t0 = time.perf_counter()
            txt = rec.decode(seg, start_sample=st, pad_ms_override=pad_ms)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            sc = score_asr(str(u["reference_ja"]), txt, "cer_v2")
            rows.append({
                "unit_id": str(u["unit_id"]),
                "cue_idx": u.get("cue_idx"),
                "category": u.get("category"),
                "target_start": st,
                "target_end": en,
                "reference_ja": str(u["reference_ja"]),
                "hyp_ja": txt,
                "S": sc["S"],
                "D": sc["D"],
                "I": sc["I"],
                "N": sc["N"],
                "cer_v2": sc["cer"],
                "timing": {"total_ms": round(wall_ms, 2)},
            })
    finally:
        rec.close()
        del rec
        gc.collect()
    return rows


def _load_pcm_via_ffmpeg(media_path: Path) -> np.ndarray:
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(media_path), "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"]
    )
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def _build_window_units(jp_srt_path: Path, *, end_s: float = WINDOW_END_S) -> list[dict[str, Any]]:
    sys.path.insert(0, str(MAIN_ROOT / "p0/perf_probe"))
    from analyze_stage6_stage3_accuracy import parse_jp_cues

    cues, _, _ = parse_jp_cues(jp_srt_path)
    out: list[dict[str, Any]] = []
    for c in cues:
        if float(c["end_s"]) > end_s:
            continue
        st_s = float(c["start_s"])
        en_s = float(c["end_s"])
        out.append({
            "unit_id": f"ep01-w{int(c['cue_idx']):04d}",
            "cue_idx": int(c["cue_idx"]),
            "category": "window_0_600s",
            "start_s": st_s,
            "end_s": en_s,
            "start_sample": int(round(st_s * RATE)),
            "end_sample": int(round(en_s * RATE)),
            "reference_ja": str(c["clean_text"]),
        })
    return out


def _resolve_media_and_srt(media_arg: Path | None, srt_arg: Path | None) -> tuple[Path, Path]:
    env_media = os.environ.get("STAGE8_EP01_MKV")
    env_srt = os.environ.get("STAGE8_EP01_JP_SRT")
    media_p = media_arg or (Path(env_media) if env_media else None)
    srt_p = srt_arg or (Path(env_srt) if env_srt else None)
    if media_p is None or srt_p is None:
        sys.path.insert(0, str(MAIN_ROOT / "p0/perf_probe"))
        from analyze_stage6_stage3_accuracy import JP_SRT_PATH

        if srt_p is None:
            srt_p = JP_SRT_PATH
        if media_p is None:
            media_p = JP_SRT_PATH.with_suffix(".mkv")
    if not media_p.is_file() or not srt_p.is_file():
        raise FileNotFoundError(f"missing EP01 media/srt: media={media_p} srt={srt_p}")
    return media_p, srt_p


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 8 Batch 4B zero-download ASR diagnostics")
    parser.add_argument("--media", type=Path, default=None, help="Path to EP01 video/audio file")
    parser.add_argument("--jp-srt", type=Path, default=None, help="Path to EP01 JP SRT")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    media_path, jp_srt_path = _resolve_media_and_srt(args.media, args.jp_srt)
    pcm_f32 = _load_pcm_via_ffmpeg(media_path)
    units_60 = [json.loads(ln) for ln in UNITS_60_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    a0_rows = json.loads(A0_REF_PATH.read_text(encoding="utf-8"))["rows"]
    cohort_30 = select_parity_cohort(a0_rows, n_hard=20, n_ctrl=10)
    hard20_ids = {str(r["unit_id"]) for r in cohort_30 if (int(r["S"]) + int(r["D"]) + int(r["I"])) > 0}
    ctrl10_ids = {str(r["unit_id"]) for r in cohort_30 if (int(r["S"]) + int(r["D"]) + int(r["I"])) == 0}
    units_30 = [u for u in units_60 if str(u["unit_id"]) in (hard20_ids | ctrl10_ids)]
    window_168 = _build_window_units(jp_srt_path, end_s=WINDOW_END_S)

    print(f"[B4B] Loaded PCM ({len(pcm_f32)/RATE:.1f}s), dev60={len(units_60)}, parity30={len(units_30)}, win0_600s={len(window_168)}", flush=True)

    # 1. speech.cpp CPU reference (greedy + beam) on dev60 (close before loading GPU/ANE)
    cpu_greedy_60 = _run_speech_cpp_units("cpu", "greedy", pcm_f32, units_60, pad_ms=500)
    cpu_beam_60 = _run_speech_cpp_units("cpu", "beam", pcm_f32, units_60, pad_ms=500)
    # 2. speech.cpp GPU fallback (greedy + beam) on dev60
    gpu_greedy_60 = _run_speech_cpp_units("gpu", "greedy", pcm_f32, units_60, pad_ms=500)
    gpu_beam_60 = _run_speech_cpp_units("gpu", "beam", pcm_f32, units_60, pad_ms=500)

    # 3. nemo_ane (modes 0..4) + features + N-best
    bridge = NeMoAneBridge(ANE_DIR, GGUF_PATH)
    try:
        # Warmup once
        _ = _run_ane_diag_units(bridge, np.zeros(RATE, dtype=np.float32), [{"unit_id": "w", "start_sample": 0, "end_sample": RATE, "reference_ja": "a"}], mode=2)
        ane_greedy_60 = _run_ane_diag_units(bridge, pcm_f32, units_60, mode=0, pad_ms=500, inspect_features=True)
        ane_cbeam_60 = _run_ane_diag_units(bridge, pcm_f32, units_60, mode=1, pad_ms=500)
        ane_chybrid_60 = _run_ane_diag_units(bridge, pcm_f32, units_60, mode=2, pad_ms=500)
        ane_mfbeam_60 = _run_ane_diag_units(bridge, pcm_f32, units_60, mode=3, pad_ms=500)
        ane_mfhybrid_60 = _run_ane_diag_units(bridge, pcm_f32, units_60, mode=4, pad_ms=500)

        win_greedy = _run_ane_diag_units(bridge, pcm_f32, window_168, mode=0, pad_ms=500)
        win_cbeam = _run_ane_diag_units(bridge, pcm_f32, window_168, mode=1, pad_ms=500)
        win_chybrid = _run_ane_diag_units(bridge, pcm_f32, window_168, mode=2, pad_ms=500)
        win_mfbeam = _run_ane_diag_units(bridge, pcm_f32, window_168, mode=3, pad_ms=500)
        win_mfhybrid = _run_ane_diag_units(bridge, pcm_f32, window_168, mode=4, pad_ms=500)
    finally:
        bridge.close()

    def _flt(rows: list[dict[str, Any]], ids: set[str]) -> list[dict[str, Any]]:
        return [r for r in rows if str(r["unit_id"]) in ids]

    all30 = hard20_ids | ctrl10_ids
    parity_section = {
        "dev60": {
            "cpu_greedy_vs_ane_greedy": summarize_parity(cpu_greedy_60, ane_greedy_60),
            "cpu_beam_vs_ane_current_beam": summarize_parity(cpu_beam_60, ane_cbeam_60),
            "cpu_beam_vs_ane_merge_first_beam": summarize_parity(cpu_beam_60, ane_mfbeam_60),
            "cpu_greedy_vs_gpu_greedy": summarize_parity(cpu_greedy_60, gpu_greedy_60),
            "cpu_beam_vs_gpu_beam": summarize_parity(cpu_beam_60, gpu_beam_60),
            "gpu_beam_vs_ane_current_beam": summarize_parity(gpu_beam_60, ane_cbeam_60),
            "ane_greedy_vs_ane_current_beam": summarize_parity(ane_greedy_60, ane_cbeam_60),
            "cpu_greedy_vs_cpu_beam": summarize_parity(cpu_greedy_60, cpu_beam_60),
        },
        "cohort30_20hard_10ctrl": {
            "cpu_greedy_vs_ane_greedy": summarize_parity(_flt(cpu_greedy_60, all30), _flt(ane_greedy_60, all30)),
            "cpu_beam_vs_ane_current_beam": summarize_parity(_flt(cpu_beam_60, all30), _flt(ane_cbeam_60, all30)),
            "hard20_cpu_beam_vs_ane_beam": summarize_parity(_flt(cpu_beam_60, hard20_ids), _flt(ane_cbeam_60, hard20_ids)),
            "ctrl10_cpu_beam_vs_ane_beam": summarize_parity(_flt(cpu_beam_60, ctrl10_ids), _flt(ane_cbeam_60, ctrl10_ids)),
        },
        "feature_diagnostics_30": [
            {
                "unit_id": r["unit_id"],
                "split": "hard20" if str(r["unit_id"]) in hard20_ids else "ctrl10",
                "cer_v2": r["cer_v2"],
                "features": r["features"],
            }
            for r in _flt(ane_greedy_60, all30)
        ],
    }

    merge_first_section = {
        "dev60": {
            "beam_current_vs_merge_first": summarize_beam_comparison(ane_cbeam_60, ane_mfbeam_60),
            "hybrid_current_vs_merge_first": summarize_beam_comparison(ane_chybrid_60, ane_mfhybrid_60),
            "hybrid_triggered_subset_only": summarize_beam_comparison(ane_chybrid_60, ane_mfhybrid_60, triggered_only=True),
            "ctrl10_beam_current_vs_merge_first": summarize_beam_comparison(
                _flt(ane_cbeam_60, ctrl10_ids), _flt(ane_mfbeam_60, ctrl10_ids)
            ),
        },
        "window_0_600s_168cues": {
            "greedy_summary": _aggregate_scored_rows(win_greedy),
            "beam_current_vs_merge_first": summarize_beam_comparison(win_cbeam, win_mfbeam),
            "hybrid_current_vs_merge_first": summarize_beam_comparison(win_chybrid, win_mfhybrid),
            "hybrid_triggered_subset_only": summarize_beam_comparison(win_chybrid, win_mfhybrid, triggered_only=True),
        },
    }

    nbest_section = {
        "dev60_current_beam": summarize_nbest(ane_cbeam_60),
        "dev60_merge_first_beam": summarize_nbest(ane_mfbeam_60),
        "cohort30_current_beam": summarize_nbest(_flt(ane_cbeam_60, all30)),
        "cohort30_merge_first_beam": summarize_nbest(_flt(ane_mfbeam_60, all30)),
        "window_0_600s_current_beam": summarize_nbest(win_cbeam),
        "window_0_600s_merge_first_beam": summarize_nbest(win_mfbeam),
    }

    summary = {
        "schema_version": "stage8-batch4b-asr-diag-v1",
        "units_60_sha256": sha256_file(UNITS_60_PATH),
        "pad_ms": 500,
        "parity": parity_section,
        "merge_first_beam": merge_first_section,
        "nbest_top4": nbest_section,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[B4B] Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
