"""Stage 8 T7 aggregation: paired Chrome run summarization, DOM flicker stats, and bootstrap CI."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import re
from typing import Any

from p0.stage8_eval.acceptance import evaluate_gates, _worst_verdict
from p0.stage8_eval.asset_receipt import receipt_matches_manifest
from p0.stage8_eval.chrome_alignment import summarize_chrome_units
from p0.stage8_eval.contracts import sha256_file
from p0.stage8_eval.score import erased_chars, nearest_rank_quantile


def paired_bootstrap_ci(
    deltas: list[float],
    *,
    resamples: int = 2000,
    seed: int = 20261126,
) -> dict[str, Any]:
    """Deterministic paired bootstrap 95% CI over per-scene deltas."""
    n = len(deltas)
    if n == 0:
        return {"n": 0, "mean": None, "ci95_low": None, "ci95_high": None}
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(max(1, resamples)):
        sample_sum = sum(deltas[rng.randrange(n)] for _ in range(n))
        means.append(sample_sum / n)
    means.sort()
    lo_idx = max(0, min(len(means) - 1, int(0.025 * len(means))))
    hi_idx = max(0, min(len(means) - 1, int(0.975 * len(means))))
    return {
        "n": n,
        "mean": round(sum(deltas) / n, 6),
        "ci95_low": round(means[lo_idx], 6),
        "ci95_high": round(means[hi_idx], 6),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln:
            out.append(json.loads(ln))
    return out


def _summarize_dom_events(dom_events: list[dict[str, Any]]) -> dict[str, Any]:
    streaming = 0
    final = 0
    status = 0
    empty = 0
    shrink_flickers = 0
    streaming_erased_chars = 0
    prev_stream_text = ""
    in_stream = False

    for ev in dom_events:
        is_status = bool(ev.get("is_status"))
        text = str(ev.get("text_zh") or "")
        is_streaming = bool(ev.get("is_streaming"))
        if is_status:
            status += 1
            in_stream = False
            prev_stream_text = ""
            continue
        if not text:
            empty += 1
            in_stream = False
            prev_stream_text = ""
            continue
        if is_streaming:
            streaming += 1
            if in_stream and prev_stream_text:
                er = erased_chars(prev_stream_text, text)
                streaming_erased_chars += er
                if len(text) < len(prev_stream_text) and er > 0:
                    shrink_flickers += 1
            in_stream = True
            prev_stream_text = text
        else:
            final += 1
            in_stream = False
            prev_stream_text = ""

    return {
        "total": len(dom_events),
        "streaming": streaming,
        "final": final,
        "status": status,
        "empty": empty,
        "shrink_flickers": shrink_flickers,
        "streaming_erased_chars": streaming_erased_chars,
    }


def _summarize_cdp_diagnostics(cdp_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not cdp_rows:
        return None
    by_cue: dict[tuple[str, int, int], tuple[str, str]] = {}
    preview_t: dict[tuple[str, int, int], float] = {}
    final_t: dict[tuple[str, int, int], float] = {}
    dom_visible = 0
    dom_update = 0
    total_erased = 0
    preview_to_fts_shrinks = 0
    kind_counts: dict[str, int] = {"preview": 0, "final_token_stream": 0, "final": 0, "unknown": 0}
    ws_preview = 0
    ws_fts = 0
    withdrawals = 0
    abnormal_removals = 0
    revision_withdrawals = 0
    withdrawal_telemetry_complete = True

    # Preserve order within a cue using the shared absolute browser clock.
    visible_rows = [ev for ev in cdp_rows if ev.get("stage") in {"dom_visible", "dom_update", "dom_removed"}]
    if any(type(ev.get("t")) not in (int, float) or not math.isfinite(ev["t"]) for ev in visible_rows):
        withdrawal_telemetry_complete = False
    else:
        visible_rows.sort(key=lambda ev: ev["t"])

    for ev in [row for row in cdp_rows if row.get("stage") == "ws_received"] + visible_rows:
        stage = ev.get("stage")
        if stage == "ws_received" and ev.get("type") == "caption_delta":
            dk = str(ev.get("delta_kind") or "")
            if dk == "preview":
                ws_preview += 1
            elif dk == "final_token_stream":
                ws_fts += 1
            continue
        if stage == "dom_removed":
            cue = (ev.get("session_id"), ev.get("epoch"), ev.get("seq"))
            reason = ev.get("remove_reason")
            previous = by_cue.get(cue)
            if not isinstance(reason, str) or any(value is None for value in cue) or previous is None:
                withdrawal_telemetry_complete = False
            elif reason not in {"dwell_expired", "replaced"} or previous[0] != "final":
                abnormal_removals += 1
                withdrawals += 1
            by_cue.pop(cue, None)
        if stage not in ("dom_visible", "dom_update"):
            continue
        if stage == "dom_visible":
            dom_visible += 1
        else:
            dom_update += 1
        cue = (ev.get("session_id"), ev.get("epoch"), ev.get("seq"))
        kind = str(ev.get("kind") or "unknown")
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
        if any(value is None for value in cue) or type(ev.get("t")) not in (int, float) or not math.isfinite(ev["t"]):
            withdrawal_telemetry_complete = False
            continue
        txt = str(ev.get("text_zh") or "")
        t_ms = float(ev["t"])
        if kind == "preview":
            preview_t.setdefault(cue, t_ms)
        if kind == "final":
            final_t.setdefault(cue, t_ms)
        if cue in by_cue:
            pk, pt = by_cue[cue]
            er = erased_chars(pt, txt)
            total_erased += er
            if er > 0:
                revision_withdrawals += 1
                withdrawals += 1
            if pk == "preview" and kind == "final_token_stream" and len(txt) < len(pt) and er > 0:
                preview_to_fts_shrinks += 1
        by_cue[cue] = (kind, txt)

    exposures = [round(final_t[c] - preview_t[c], 1) for c in preview_t if c in final_t]
    return {
        "withdrawals": withdrawals if withdrawal_telemetry_complete else None,
        "revision_withdrawals": revision_withdrawals if withdrawal_telemetry_complete else None,
        "abnormal_removals": abnormal_removals if withdrawal_telemetry_complete else None,
        "dom_visible": dom_visible,
        "dom_update": dom_update,
        "dom_kind_counts": kind_counts,
        "ws_delta_preview": ws_preview,
        "ws_delta_final_token_stream": ws_fts,
        "total_erased_chars": total_erased,
        "preview_to_fts_shrinks": preview_to_fts_shrinks,
        "preview_to_final_median_ms": nearest_rank_quantile(exposures, 0.50) if exposures else None,
        "preview_to_final_max_ms": max(exposures) if exposures else None,
    }


def _summarize_model_trace(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    pcm_times_by_sid: dict[str, list[tuple[int, float]]] = {}
    asr_start_by_sid: dict[str, dict[int, float]] = {}
    mt_start_by_sid: dict[str, dict[int, float]] = {}
    asr_ms: list[float] = []
    mt_ms: list[float] = []
    vad_wait_ms: list[float] = []
    seg_end_to_ws_ms: list[float] = []
    draft_sent = 0
    ws_sent = 0
    valid_finals = 0
    length_limit_count = 0
    length_limit_dropped = 0
    cut_reasons: dict[str, int] = {}

    for ev in rows:
        st = ev.get("stage")
        t = float(ev.get("t", 0.0))
        sid_key = str(ev.get("session_id") or "")
        pcm_times = pcm_times_by_sid.setdefault(sid_key, [])
        asr_start = asr_start_by_sid.setdefault(sid_key, {})
        mt_start = mt_start_by_sid.setdefault(sid_key, {})
        if st == "pcm_accepted":
            pcm_times.append((int(ev.get("end_sample", 0)), t))
        elif st == "vad_released":
            cr = str(ev.get("cut_reason") or "unknown")
            cut_reasons[cr] = cut_reasons.get(cr, 0) + 1
            en = int(ev.get("end_sample", 0))
            for s, pt in pcm_times:
                if s >= en:
                    vad_wait_ms.append(round((t - pt) * 1000.0, 2))
                    break
        elif st == "asr_start" and ev.get("segment_id") is not None:
            asr_start[int(ev["segment_id"])] = t
        elif st == "asr_end" and ev.get("segment_id") is not None:
            seg_id = int(ev["segment_id"])
            if seg_id in asr_start:
                asr_ms.append(round((t - asr_start[seg_id]) * 1000.0, 2))
        elif st == "mt_start" and ev.get("segment_id") is not None:
            mt_start[int(ev["segment_id"])] = t
        elif st == "mt_end" and ev.get("segment_id") is not None:
            seg_id = int(ev["segment_id"])
            if seg_id in mt_start:
                mt_ms.append(round((t - mt_start[seg_id]) * 1000.0, 2))
            if ev.get("stop_reason") == "length_limit":
                length_limit_count += 1
            if ev.get("dropped_reason") == "length_limit":
                length_limit_dropped += 1
            if ev.get("valid") is not False and ev.get("text_zh"):
                valid_finals += 1
        elif st == "draft_sent":
            draft_sent += 1
        elif st == "ws_sent":
            ws_sent += 1
            en = int(ev.get("end_sample", 0))
            for s, pt in pcm_times:
                if s >= en:
                    seg_end_to_ws_ms.append(round((t - pt) * 1000.0, 2))
                    break

    return {
        "asr_p50_ms": nearest_rank_quantile(asr_ms, 0.50) if asr_ms else None,
        "mt_p50_ms": nearest_rank_quantile(mt_ms, 0.50) if mt_ms else None,
        "mt_p95_ms": nearest_rank_quantile(mt_ms, 0.95) if mt_ms else None,
        "vad_wait_p50_ms": nearest_rank_quantile(vad_wait_ms, 0.50) if vad_wait_ms else None,
        "seg_end_to_ws_p50_ms": nearest_rank_quantile(seg_end_to_ws_ms, 0.50) if seg_end_to_ws_ms else None,
        "seg_end_to_ws_p95_ms": nearest_rank_quantile(seg_end_to_ws_ms, 0.95) if seg_end_to_ws_ms else None,
        "draft_sent_count": draft_sent,
        "ws_sent_count": ws_sent,
        "valid_final_count": valid_finals,
        "length_limit_count": length_limit_count,
        "length_limit_dropped_count": length_limit_dropped,
        "cut_reasons": cut_reasons,
    }


def _engine_source_digests(summary: dict[str, Any]) -> dict[str, str] | None:
    source = summary.get("engine_source")
    if not isinstance(source, dict) or set(source) != {"config", "local_pipeline"}:
        return None
    digests = {}
    for name, asset in source.items():
        if (not isinstance(asset, dict) or not isinstance(asset.get("path"), str)
                or Path(asset["path"]).name != name + ".py"
                or not isinstance(asset.get("sha256"), str) or not asset["sha256"]):
            return None
        digests[name] = asset["sha256"]
    return digests


def _observed_primary_backend(run_dir: Path, summary: dict[str, Any], primary_native: str) -> bool:
    """Require ASR execution in a real ready session of this run, not only asset presence."""
    sessions = {row["session_id"] for row in _read_jsonl(run_dir / "cdp_diagnostics.jsonl")
                if row.get("stage") == "ws_received" and row.get("type") == "ready"
                and row.get("profile_id") == summary.get("profile_id")
                and isinstance(row.get("session_id"), str) and row["session_id"]}
    expected = "ane" if primary_native == "libnemo_ane.dylib" else "speech_cpp_gpu"
    matching = [row for row in _read_jsonl(run_dir / "model.jsonl")
                if row.get("stage") == "asr_end" and row.get("session_id") in sessions
                and type(row.get("t")) in (int, float) and math.isfinite(row["t"])
                and type(row.get("start_sample")) is int and type(row.get("end_sample")) is int
                and 0 <= row["start_sample"] < row["end_sample"]]
    if expected == "speech_cpp_gpu":
        return any(row.get("asr_backend") == expected and row.get("fallback_reason") == "ane_assets_missing"
                   for row in matching) and not any(row.get("asr_backend") == "ane" for row in matching)
    # A legitimate mid-run fallback is allowed, but the run must have actually used
    # its intended ANE backend. An all-GPU startup failure cannot establish it.
    return any(row.get("asr_backend") == expected for row in matching)


def _runner_digest(manifest: dict[str, Any], summary: dict[str, Any]) -> str | None:
    actual = summary.get("runner_sha256")
    expected = ((manifest.get("arm") or {}).get("parameters") or {}).get("runner_sha256")
    if (not isinstance(actual, str) or re.fullmatch(r"[0-9a-f]{64}", actual) is None
            or (expected is not None and expected != actual)):
        return None
    return actual


def _bundle_identity(
    manifest: dict[str, Any], summary: dict[str, Any], run_dir: Path,
) -> dict[str, Any] | None:
    """Identify the frozen content and observed runtime assets, excluding run-local labels."""
    bundle = manifest.get("bundle") or {}
    engine_source_sha256 = _engine_source_digests(summary)
    runner_sha256 = _runner_digest(manifest, summary)
    if engine_source_sha256 is None or runner_sha256 is None:
        return None
    fields = {key: bundle.get(key) for key in ("extension_sha256", "observer_sha256", "profile_sha256")}
    fields.update(actual_repo_sha=manifest.get("actual_repo_sha"), patch_sha256=manifest.get("patch_sha256"),
                  runner_sha256=runner_sha256,
                  actual_extension_sha256=summary.get("extension_sha256"), profile_id=summary.get("profile_id"),
                  runtime_lock_sha256=(manifest.get("runtime") or {}).get("lock_sha256"),
                  prompt_policy_sha256=(manifest.get("arm") or {}).get("rendered_prompt_policy_sha256"))
    models = manifest.get("models")
    if (manifest.get("template_only") is not False or not manifest.get("run_id")
            or manifest["run_id"] != summary.get("run_id")
            or any(not isinstance(value, str) or not value or value.startswith("REPLACE") for value in fields.values())
            or not isinstance(models, list) or not models):
        return None
    expected_extension = ((manifest.get("arm") or {}).get("parameters") or {}).get("diagnostic_extension_sha256")
    if expected_extension is not None and expected_extension != fields["actual_extension_sha256"]:
        return None

    # Chrome substitutes only its per-run extension origin and cache directory.
    # Verify both profile files against their recorded hashes and the exact substitutions.
    source_profile = Path(bundle["profile_path"]) if bundle.get("profile_path") else None
    effective_profile = run_dir / "profiles.toml"
    if (source_profile is None or not source_profile.is_file() or not effective_profile.is_file()
            or sha256_file(source_profile) != fields["profile_sha256"]
            or sha256_file(effective_profile) != summary.get("effective_profile_sha256")
            or not isinstance(summary.get("extension_id"), str) or not summary["extension_id"]):
        return None
    effective_text = effective_profile.read_text(encoding="utf-8")
    native_assets = summary.get("native_artifacts")
    if not isinstance(native_assets, list) or not native_assets:
        return None
    natives = {}
    roots = set()
    for asset in native_assets:
        if (not isinstance(asset, dict) or not isinstance(asset.get("path"), str)
                or not isinstance(asset.get("sha256"), str) or not asset["sha256"]
                or asset["sha256"].startswith("REPLACE")):
            return None
        path = Path(asset["path"])
        if path.name not in {"libnemo_ane.dylib", "libspeech.4.dylib"} or path.name in natives:
            return None
        if path.parent.name != ("nemo-ane" if path.name == "libnemo_ane.dylib" else "speech-cpp"):
            return None
        natives[path.name] = asset["sha256"]
        roots.add(str(path.parent.parent))
    if len(roots) != 1:
        return None
    cache_root = next(iter(roots))
    expected_profile = re.sub(r'allowed_origin = "[^"]*"', f'allowed_origin = "chrome-extension://{summary["extension_id"]}"',
                              source_profile.read_text(encoding="utf-8"), count=1)
    expected_profile = re.sub(r'cache_root = "[^"]*"', lambda _: f"cache_root = {json.dumps(cache_root, ensure_ascii=False)}",
                              expected_profile, count=1)
    if expected_profile != effective_text:
        return None

    by_model = {}
    for model in models:
        key = model.get("key") if isinstance(model, dict) else None
        if not isinstance(key, str) or not key or key in by_model:
            return None
        artifacts = model.get("artifacts")
        if not isinstance(artifacts, list) or not artifacts:
            return None
        normalized = {}
        for asset in artifacts:
            if (not isinstance(asset, dict) or not isinstance(asset.get("path"), str)
                    or not isinstance(asset.get("sha256"), str) or not asset["sha256"]
                    or asset["sha256"].startswith("REPLACE")):
                return None
            name = Path(asset["path"]).name
            if not name or name in normalized:
                return None
            normalized[name] = asset["sha256"]
        by_model[key] = {**model, "artifacts": normalized}
    roles = manifest.get("roles") or {}
    asr_key, mt_key, fallback_key = (roles.get(key) for key in ("asr_primary", "mt", "asr_gpu_fallback"))
    if any(key not in by_model for key in (asr_key, mt_key, fallback_key)):
        return None
    primary_native = "libnemo_ane.dylib" if asr_key == "nemo-baseline" else (
        "libspeech.4.dylib" if asr_key == "nemo-gpu-fallback" else None)
    if primary_native not in natives or natives[primary_native] != bundle.get("native_sha256"):
        return None
    # Native paths and profile origins are local to each run. The digests remain compared.
    vad_path = Path(cache_root) / "reazonspeech-assets" / "silero_vad.onnx"
    vad_sha256 = sha256_file(vad_path) if vad_path.is_file() else None
    declared_vad = by_model[fallback_key]["artifacts"].get("silero_vad.onnx")
    if declared_vad is not None and declared_vad != vad_sha256:
        return None
    receipt_path = run_dir / "model_asset_receipt.json"
    if (not receipt_path.is_file() or summary.get("model_asset_receipt_status") != "VERIFIED"
            or sha256_file(receipt_path) != summary.get("model_asset_receipt_sha256")):
        return None
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (receipt.get("schema_version") != "stage8-model-assets-v1" or receipt.get("status") != "VERIFIED"
            or receipt.get("run_id") != summary["run_id"] or receipt.get("profile_id") != fields["profile_id"]
            or receipt.get("effective_profile_sha256") != summary.get("effective_profile_sha256")
            or receipt.get("cache_root") != str(Path(cache_root).resolve())
            or receipt.get("native") != natives or receipt.get("vad_sha256") != vad_sha256
            or receipt.get("engine_source") != summary["engine_source"]
            or not receipt_matches_manifest(receipt, manifest)
            or not _observed_primary_backend(run_dir, summary, primary_native)):
        return None
    fields.update(native_artifacts=natives, primary_native=primary_native, vad_sha256=vad_sha256,
                  engine_source_sha256=engine_source_sha256,
                  asr=by_model[asr_key], mt=by_model[mt_key], fallback_asr=by_model[fallback_key],
                  runtime_mt_assets=receipt["mt_files"])
    return fields


def _off_bundle_matches(run_dir: Path, expected: dict[str, Any]) -> bool:
    """Validate the off control's common frozen deployment without requiring a decoder."""
    manifest_path, summary_path = run_dir / "manifest.json", run_dir / "chrome_run_summary.json"
    if not expected or not manifest_path.is_file() or not summary_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text())
    summary = json.loads(summary_path.read_text())
    bundle = manifest.get("bundle") or {}
    profile_path = Path(bundle["profile_path"]) if bundle.get("profile_path") else None
    return (
        manifest.get("template_only") is False and manifest.get("run_id") == summary.get("run_id")
        and bool(manifest.get("run_id"))
        and (manifest.get("arm") or {}).get("baseline_role") == "subtitles_off"
        and summary.get("baseline_role") == "subtitles_off" and summary.get("control_mode") == "subtitles_off"
        and summary.get("profile_id") == expected.get("profile_id")
        and _engine_source_digests(summary) == expected.get("engine_source_sha256")
        and _runner_digest(manifest, summary) == expected.get("runner_sha256")
        and all(manifest.get(key) == expected.get(key) for key in ("actual_repo_sha", "patch_sha256"))
        and all(bundle.get(key) == expected.get(key) for key in ("extension_sha256", "observer_sha256", "profile_sha256"))
        and bundle.get("native_sha256") == expected["native_artifacts"].get(expected["primary_native"])
        and (manifest.get("runtime") or {}).get("lock_sha256") == expected.get("runtime_lock_sha256")
        and profile_path is not None and profile_path.is_file() and sha256_file(profile_path) == expected["profile_sha256"]
        and not any(row.get("stage") == "asr_end" for row in _read_jsonl(run_dir / "model.jsonl"))
        and not summary.get("extension_id")
    )


def _matches_forced_bundle(normal: dict[str, Any], forced: dict[str, Any]) -> bool:
    """Only the explicitly forced NeMo speech.cpp fallback may differ by ASR backend."""
    if not normal or not forced:
        return False
    variant_fields = {"native_artifacts", "primary_native", "asr", "fallback_asr"}
    if ({k: v for k, v in normal.items() if k not in variant_fields}
            != {k: v for k, v in forced.items() if k not in variant_fields}):
        return False
    if (normal["primary_native"] != "libnemo_ane.dylib" or forced["primary_native"] != "libspeech.4.dylib"
            or set(forced["native_artifacts"]) != {"libspeech.4.dylib"}
            or forced["native_artifacts"]["libspeech.4.dylib"]
            != normal["native_artifacts"].get("libspeech.4.dylib")):
        return False
    original, fallback = normal["fallback_asr"], forced["asr"]
    if (forced["fallback_asr"] != fallback or fallback.get("backend") != "speechcpp_metal_gpu"
            or original.get("repository") != fallback.get("repository")
            or not original.get("tokenizer_sha256")
            or original["tokenizer_sha256"] != fallback.get("tokenizer_sha256")):
        return False
    # Normal ANE manifests register the same model's GGUF as their GPU backup;
    # forced manifests may also freeze the fallback-only Silero VAD model.
    if original.get("backend") == "speechcpp_metal_gpu" and original != fallback:
        return False
    original_assets, observed_assets = original["artifacts"], fallback["artifacts"]
    gguf = {name: sha for name, sha in original_assets.items() if name.endswith(".gguf")}
    if not gguf or {name: sha for name, sha in observed_assets.items() if name.endswith(".gguf")} != gguf:
        return False
    return all(sha == original_assets[name] if name in original_assets else
               name == "silero_vad.onnx" and sha == normal.get("vad_sha256")
               for name, sha in observed_assets.items())


def summarize_chrome_run_dir(
    run_dir: Path, *, units: list[dict[str, Any]] | None = None, units_sha: str | None = None,
    max_clock_uncertainty_ms: float = 20.0,
    judgments: list[dict[str, Any]] | None = None,
    scene_spans: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Summarize one self-contained Chrome run directory without dropping failures."""
    run_path = Path(run_dir)
    summary_path = run_path / "chrome_run_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"missing chrome_run_summary.json in {run_path}")
    chrome_doc = json.loads(summary_path.read_text(encoding="utf-8"))
    res = chrome_doc.get("result") or {}
    manifest_path = run_path / "manifest.json"
    manifest_present = manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_present else {}

    dom_events = _read_jsonl(run_path / "dom_events.jsonl")
    cdp_rows = _read_jsonl(run_path / "cdp_diagnostics.jsonl")
    model_rows = _read_jsonl(run_path / "model.jsonl")

    swap_raw = res.get("swap_growth_mib")
    abort_raw = res.get("resource_abort")
    lifecycle_raw = res.get("lifecycle")
    baseline_role = chrome_doc.get("baseline_role") or (manifest.get("arm") or {}).get("baseline_role")
    data = manifest.get("data") or {}
    run_id = chrome_doc.get("run_id") or manifest.get("run_id")
    run_judgments = None if judgments is None else [j for j in judgments if j.get("run_id") == run_id]
    if judgments is not None and (not run_id or manifest.get("run_id") != run_id
            or (manifest.get("arm") or {}).get("baseline_role") != baseline_role):
        run_judgments = []
    unit_dom = None
    if units is not None and baseline_role != "subtitles_off":
        pcm_path = Path(data["pcm_path"]) if data.get("pcm_path") else None
        pcm_sha = data.get("pcm_sha256")
        rate = data.get("sample_rate")
        if not units_sha or units_sha != data.get("semantic_units_sha256"):
            unit_dom = {"status": "BLOCKED", "reason": "RUN_SEMANTIC_UNITS_HASH_MISMATCH"}
        elif not pcm_sha or any(unit.get("pcm_sha256") != pcm_sha for unit in units):
            unit_dom = {"status": "BLOCKED", "reason": "UNITS_SOURCE_PCM_HASH_MISMATCH"}
        elif pcm_path is None or not pcm_path.is_file() or sha256_file(pcm_path) != pcm_sha:
            unit_dom = {"status": "BLOCKED", "reason": "MISSING_OR_MISMATCHED_SOURCE_PCM"}
        elif rate != 16000 or data.get("channels") != 1 or pcm_path.stat().st_size % 2:
            unit_dom = {"status": "BLOCKED", "reason": "INVALID_SOURCE_PCM_FORMAT"}
        else:
            captured = _read_jsonl(run_path / "captured_pcm.jsonl")
            if not isinstance(lifecycle_raw, dict) or lifecycle_raw.get("captured_pcm_frames") != len(captured):
                unit_dom = {"status": "BLOCKED", "reason": "CAPTURED_PCM_FRAME_COUNT_MISMATCH"}
            else:
                unit_dom = summarize_chrome_units(
                    units, cdp_rows, _read_jsonl(run_path / "clock_anchors.jsonl"),
                    captured, pcm_path.read_bytes(), sample_rate=rate,
                    max_clock_uncertainty_ms=max_clock_uncertainty_ms, judgments=run_judgments,
                    scene_spans=scene_spans,
                )

    review = (unit_dom or {}).get("review") or {}
    if not unit_dom or unit_dom.get("status") != "MEASURED" or not unit_dom.get("all_unit_audio_spans_captured"):
        review = {}
    return {
        "availability": review.get("availability"),
        "dom_latency": review.get("dom_latency"),
        "review": review or None,
        "units_sha256": units_sha,
        "dataset_identity": {key: data.get(key) for key in (
            "dataset_id", "episode_id", "split", "holdout_sealed", "reference_human_verified",
            "scene_count", "sample_rate", "media_sha256", "pcm_sha256",
        )},
        "run_dir": str(run_path),
        "manifest_present": manifest_present,
        "run_id": chrome_doc.get("run_id") or manifest.get("run_id"),
        "experiment_id": chrome_doc.get("experiment_id") or manifest.get("experiment_id"),
        "arm_id": chrome_doc.get("arm_id") or (manifest.get("arm") or {}).get("arm_id"),
        "baseline_role": baseline_role,
        "baseline_sha": manifest.get("baseline_sha"),
        "actual_repo_sha": manifest.get("actual_repo_sha"),
        "bundle_identity": _bundle_identity(manifest, chrome_doc, run_path),
        "media_sha256": data.get("media_sha256"),
        "thresholds_sha256": (manifest.get("thresholds") or {}).get("sha256"),
        "duration_s": chrome_doc.get("duration_s"),
        "playback_media_sha256": chrome_doc.get("playback_media_sha256"),
        "media_start_s": res.get("media_start_s"),
        "duration_actual_s": res.get("duration_actual_s"),
        "ended": res.get("ended"),
        "page_visible": res.get("page_visible"),
        "drain_outcome": res.get("drain_outcome"),
        "current_time_s": res.get("current_time"),
        "wall_seconds": res.get("wall_seconds"),
        "total_frames": res.get("total_frames"),
        "dropped_frames": res.get("dropped_frames"),
        "drop_rate_pct": res.get("drop_rate_pct"),
        "srv_peak_rss_mib": res.get("srv_peak_rss_mib"),
        "srv_peak_cpu_pct": res.get("srv_peak_cpu_pct"),
        "chrome_peak_rss_mib": res.get("chrome_peak_rss_mib"),
        "swap_growth_mib": float(swap_raw) if swap_raw is not None else None,
        "resource_abort": abort_raw if isinstance(abort_raw, bool) else None,
        "lifecycle": dict(lifecycle_raw) if isinstance(lifecycle_raw, dict) else None,
        "dom_events": _summarize_dom_events(dom_events),
        "cdp_diagnostics": _summarize_cdp_diagnostics(cdp_rows),
        "model_trace": _summarize_model_trace(model_rows),
        "structural_dom": unit_dom,
    }


def _holdout_coverage(units: list[dict[str, Any]], dep: dict, cand: dict,
                      scene_spans: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    """Count frozen continuous scenes; otherwise report a conservative dialogue-span lower bound."""
    identity = dep.get("dataset_identity") or {}
    if (identity != cand.get("dataset_identity") or identity.get("split") != "holdout"
            or identity.get("holdout_sealed") is not True
            or identity.get("reference_human_verified") is not True
            or identity.get("sample_rate") != 16000
            or any(not isinstance(identity.get(key), str) or not identity[key] for key in ("dataset_id", "episode_id"))):
        return None
    eligible = [u for u in units if u.get("eligible") is True]
    if not eligible or any(
        u.get("dataset_id") != identity["dataset_id"] or u.get("episode_id") != identity["episode_id"]
        or not isinstance(u.get("scene_id"), str) or not u["scene_id"].strip()
        or u.get("human_verified") is not True
        or type(u.get("start_sample")) is not int or type(u.get("end_sample")) is not int
        or not 0 <= u["start_sample"] < u["end_sample"]
        for u in eligible
    ):
        return None
    scene_count = len({u["scene_id"] for u in eligible})
    if type(identity.get("scene_count")) is not int or identity["scene_count"] != scene_count:
        return None
    intervals = [(u["start_sample"], u["end_sample"]) for u in eligible]
    observed_scenes = {}
    for unit in eligible:
        start, end = unit["start_sample"], unit["end_sample"]
        lo, hi = observed_scenes.get(unit["scene_id"], (start, end))
        observed_scenes[unit["scene_id"]] = (min(lo, start), max(hi, end))
    observed_intervals = sorted(observed_scenes.values())
    if any(a[1] > b[0] for a, b in zip(observed_intervals, observed_intervals[1:])):
        return None
    method = "dialogue_union_lower_bound"
    reason = "FROZEN_CONTINUOUS_SCENE_SPANS_UNAVAILABLE"
    if scene_spans is not None:
        by_scene = {}
        for span in scene_spans:
            if (span.get("dataset_id") != identity["dataset_id"] or span.get("episode_id") != identity["episode_id"]
                    or not isinstance(span.get("scene_id"), str) or not span["scene_id"].strip()
                    or span["scene_id"] in by_scene
                    or type(span.get("start_sample")) is not int or type(span.get("end_sample")) is not int
                    or not 0 <= span["start_sample"] < span["end_sample"]):
                return None
            by_scene[span["scene_id"]] = (span["start_sample"], span["end_sample"])
        if set(by_scene) != {u["scene_id"] for u in eligible}:
            return None
        if any(not (by_scene[u["scene_id"]][0] <= u["start_sample"] < u["end_sample"]
                    <= by_scene[u["scene_id"]][1]) for u in eligible):
            return None
        if not all((run.get("structural_dom") or {}).get("all_scene_audio_spans_captured") is True
                   for run in (dep, cand)):
            return None
        intervals = sorted(by_scene.values())
        if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
            return None  # A continuous scene cannot be counted as multiple independent samples.
        method, reason = "frozen_continuous_scene_spans", None
    samples, last_end = 0, 0
    for start, end in sorted(intervals):
        samples += max(0, end - max(start, last_end))
        last_end = max(last_end, end)
    return {
        "duration_minutes": samples / identity["sample_rate"] / 60,
        "duration_measurement": method,
        "duration_measurement_reason": reason,
        "programs_or_episodes": 1,
        "scene_count": scene_count,
    }


def aggregate_runs(
    run_dirs: list[Path],
    units_path: Path | None,
    judgments_path: Path | None,
    thresholds_path: Path,
    *,
    expected_eligible_units: int | None = None,
) -> dict[str, Any]:
    """Aggregate paired Chrome runs, fixed units/judgments metadata, and thresholds hash."""
    t_path = Path(thresholds_path)
    thresholds = json.loads(t_path.read_text(encoding="utf-8"))
    thresholds_sha = sha256_file(t_path)

    units_sha = sha256_file(units_path) if units_path is not None and Path(units_path).is_file() else None
    units = (
        [json.loads(ln) for ln in Path(units_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        if units_sha is not None and str(units_path).endswith(".jsonl")
        else (json.loads(Path(units_path).read_text(encoding="utf-8")) if units_sha is not None else [])
    )
    judgments_sha = sha256_file(judgments_path) if judgments_path is not None and Path(judgments_path).is_file() else None
    judgments = json.loads(Path(judgments_path).read_text(encoding="utf-8")) if judgments_sha is not None else None

    # A frozen JSON envelope can include continuous scene boundaries under the
    # same manifest semantic_units_sha256 as the units themselves. Legacy arrays
    # and JSONL retain only the dialogue-duration lower bound.
    scene_spans = None
    if isinstance(units, dict):
        scene_spans = units.get("scene_spans")
        units = units.get("units")
        if (not isinstance(scene_spans, list) or not scene_spans
                or any(not isinstance(span, dict) for span in scene_spans)):
            raise ValueError("frozen scene_spans must be a nonempty array of scene objects")
    if not isinstance(units, list) or any(not isinstance(unit, dict) for unit in units):
        raise ValueError("semantic units must be an array, JSONL, or frozen units/scene_spans JSON object")
    configured_clock_ms = float((thresholds.get("clock") or {}).get("max_mapping_uncertainty_ms", 20.0))
    finalized = judgments.get("judgments") if isinstance(judgments, dict) and units_sha and judgments.get("units_sha256") == units_sha else None
    if not isinstance(finalized, list) or any(not isinstance(j, dict) for j in finalized):
        finalized = None
    runs = [
        summarize_chrome_run_dir(
            directory, units=units if units_path is not None else None, units_sha=units_sha,
            max_clock_uncertainty_ms=configured_clock_ms, judgments=finalized, scene_spans=scene_spans,
        )
        for directory in run_dirs
    ]
    roles: dict[str, dict[str, Any]] = {}
    for r in runs:
        role = str(r.get("baseline_role") or "")
        if role:
            if role in roles:
                raise ValueError(f"duplicate baseline_role: {role}")
            roles[role] = r

    cand = roles.get("candidate")
    dep = roles.get("deployed")
    sub_off = roles.get("subtitles_off")

    if finalized is not None and ({j.get("run_id") for j in finalized} != {r["run_id"] for r in (dep, cand) if r}
            or (dep and cand and dep["run_id"] == cand["run_id"])):
        for run in (dep, cand):
            if run:
                run.update(availability=None, dom_latency=None, review=None)

    comparison: dict[str, Any] = {}
    if cand and dep:
        c_dom = cand["dom_events"]
        d_dom = dep["dom_events"]
        comparison["dom_shrink_flickers_delta"] = c_dom["shrink_flickers"] - d_dom["shrink_flickers"]
        comparison["dom_streaming_erased_chars_delta"] = (
            c_dom["streaming_erased_chars"] - d_dom["streaming_erased_chars"]
        )
        c_mt = cand.get("model_trace") or {}
        d_mt = dep.get("model_trace") or {}
        if c_mt.get("seg_end_to_ws_p95_ms") is not None and d_mt.get("seg_end_to_ws_p95_ms") is not None:
            comparison["seg_end_to_ws_p95_delta_ms"] = round(
                c_mt["seg_end_to_ws_p95_ms"] - d_mt["seg_end_to_ws_p95_ms"], 2
            )
    if cand and sub_off and cand.get("drop_rate_pct") is not None and sub_off.get("drop_rate_pct") is not None:
        comparison["drop_rate_delta_vs_subtitles_off_pp"] = round(
            float(cand["drop_rate_pct"]) - float(sub_off["drop_rate_pct"]), 3
        )
    if dep and sub_off and dep.get("drop_rate_pct") is not None and sub_off.get("drop_rate_pct") is not None:
        comparison["deployed_drop_rate_delta_vs_subtitles_off_pp"] = round(
            float(dep["drop_rate_pct"]) - float(sub_off["drop_rate_pct"]), 3
        )

    holdout_claim = judgments.get("holdout") if isinstance(judgments, dict) else None
    holdout_data = None
    human_review_data = judgments.get("human_review") if isinstance(judgments, dict) else None
    if dep and cand and all((r.get("review") or {}).get("status") == "MEASURED" for r in (dep, cand)):
        d_rows = {row["unit_id"]: row for row in dep["review"]["units"]}
        c_rows = {row["unit_id"]: row for row in cand["review"]["units"]}
        pairs = [(d_rows[u["unit_id"]], c_rows[u["unit_id"]], u) for u in units if u.get("eligible") is True]
        def critical(row):
            return row["severity_max"] >= 3
        coverage = _holdout_coverage(units, dep, cand, scene_spans)
        scenes = {}
        if coverage is not None:
            for before, after, unit in pairs:
                scenes.setdefault(unit["scene_id"], []).append(int(critical(before)) - int(critical(after)))
        old_errors = sum(critical(d) for d, _, _ in pairs)
        new_errors = sum(critical(c) for _, c, _ in pairs)
        # Never accept manually copied improvements or confidence bounds unrelated to these units.
        if isinstance(holdout_claim, dict) and coverage is not None:
            holdout_data = {
                **holdout_claim,
                **coverage,
                "critical_error_relative_reduction": (old_errors - new_errors) / old_errors if old_errors else None,
                "paired_bootstrap": paired_bootstrap_ci(
                    [sum(values) / len(values) for values in scenes.values()],
                    resamples=int(thresholds.get("paired_bootstrap_resamples", 2000)),
                    seed=int(thresholds.get("paired_bootstrap_seed", 20261126)),
                ),
            }
        human_review_data = {
            "verified": all(u.get("human_verified") is True for _, _, u in pairs),
            "protected_new_e4": sum(c["severity_max"] == 4 and d["severity_max"] != 4
                                    for d, c, u in pairs if u.get("protected") is True)
                if any(u.get("protected") is True for _, _, u in pairs) else None,
            "protected_key_info_regressions": sum(len(set(c["protected_fact_errors"]) - set(d["protected_fact_errors"]))
                                                  for d, c, u in pairs if u.get("protected") is True)
                if any(u.get("protected") is True and u.get("protected_facts") for _, _, u in pairs) else None,
            "semantic_miss_increase": sum(int(c["critical_miss"]) - int(d["critical_miss"]) for d, c, _ in pairs),
            "semantic_flip_increase": sum(int(c["semantic_flip"]) - int(d["semantic_flip"]) for d, c, _ in pairs),
            "critical_error_increase": new_errors - old_errors,
            "withdrawal_increase": cand["cdp_diagnostics"]["withdrawals"] - dep["cdp_diagnostics"]["withdrawals"]
                if all(type(r["cdp_diagnostics"]["withdrawals"]) is int for r in (dep, cand)) else None,
        }


    return {
        "schema_version": "stage8-t7-aggregate-v1",
        "thresholds_sha256": thresholds_sha,
        "thresholds_schema": thresholds.get("schema_version"),
        "units_sha256": units_sha,
        "units_count": len(units) if isinstance(units, list) else 0,
        "expected_eligible_units": expected_eligible_units,
        "judgments_sha256": judgments_sha,
        "roles_present": sorted(roles.keys()),
        "runs": runs,
        "roles": roles,
        "comparison": comparison,
        "holdout": holdout_data,
        "human_review": human_review_data,
    }


def _source_identity(data: dict[str, Any]) -> tuple[str, str, str, str] | None:
    values = tuple(data.get(key) for key in ("dataset_id", "episode_id", "media_sha256", "pcm_sha256"))
    if any(not isinstance(value, str) or not value.strip() or value.startswith("REPLACE") for value in values):
        return None
    return values


def _holdout_is_independent(
    roles: list[dict[str, Any]], development_manifests: list[Path] | None,
) -> tuple[str, str]:
    """Compare frozen source identities, irrespective of split labels and unit hashes."""
    if not development_manifests:
        return "BLOCKED", "DEVELOPMENT_SOURCE_IDENTITIES_REQUIRED"
    sources = []
    for role_map in roles:
        paired = [_source_identity((role_map.get(role) or {}).get("dataset_identity") or {})
                  for role in ("deployed", "candidate")]
        if paired[0] is None or paired[0] != paired[1]:
            return "BLOCKED", "COHORT_SOURCE_IDENTITIES_MISSING_OR_MISMATCHED"
        sources.append(paired[0])
    for path in development_manifests:
        if not path.is_file():
            return "BLOCKED", "DEVELOPMENT_SOURCE_MANIFEST_MISSING"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        data = manifest.get("data") or {}
        source = _source_identity(data)
        if manifest.get("template_only") is not False or data.get("split") != "dev" or source is None:
            return "BLOCKED", "DEVELOPMENT_SOURCE_IDENTITY_UNVERIFIED"
        sources.append(source)
    holdout = sources[0]
    if any(holdout[:2] == other[:2] or holdout[2] == other[2] or holdout[3] == other[3]
           for other in sources[1:]):
        return "FAIL", "HOLDOUT_SOURCE_REUSED"
    return "PASS", "HOLDOUT_SOURCE_INDEPENDENT"


def _strict_visible_terminals(run_dir: Path) -> dict[str, Any]:
    """Formal cue closure check from complete, unfiltered Chrome CDP evidence."""
    summary_path = run_dir / "chrome_run_summary.json"
    events_path = run_dir / "cdp_diagnostics.jsonl"

    def blocked(reason: str) -> dict[str, Any]:
        return {"status": "BLOCKED", "reason": reason}

    if not summary_path.is_file() or not events_path.is_file():
        return blocked("CDP_TERMINAL_EVIDENCE_MISSING")
    try:
        summary = json.loads(summary_path.read_text())
        events = _read_jsonl(events_path)
    except (OSError, json.JSONDecodeError):
        return blocked("CDP_TERMINAL_EVIDENCE_UNREADABLE")
    result = summary.get("result") if isinstance(summary, dict) else None
    counts = result.get("diag_counts") if isinstance(result, dict) else None
    if (not isinstance(counts, dict) or not events
            or any(not isinstance(row, dict) or not isinstance(row.get("stage"), str) for row in events)):
        return blocked("CDP_TERMINAL_EVIDENCE_COUNTS_MISSING")
    actual_counts = Counter(row.get("stage") for row in events)
    stages = ("dom_visible", "dom_update", "dom_removed", "ws_received")
    if any(type(counts.get(stage)) is not int or counts[stage] != actual_counts[stage] for stage in stages):
        return blocked("CDP_TERMINAL_EVIDENCE_INCOMPLETE")
    visible = defaultdict(list)
    removed = defaultdict(list)
    terminals = defaultdict(list)
    wire_deltas = defaultdict(list)
    terminal_types = Counter()
    for row in events:
        rendered = row.get("stage") in {"dom_visible", "dom_update"}
        removal = row.get("stage") == "dom_removed"
        terminal = row.get("stage") == "ws_received" and row.get("type") in {"caption", "caption_discard"}
        delta = row.get("stage") == "ws_received" and row.get("type") == "caption_delta"
        if not rendered and not removal and not terminal and not delta:
            continue
        sid, epoch, seq = (row.get(field) for field in ("session_id", "epoch", "seq"))
        if (not isinstance(sid, str) or not sid or type(epoch) is not int or epoch < 0
                or type(seq) is not int or seq <= 0):
            return blocked("CDP_TERMINAL_CUE_IDENTITY_MISSING")
        if type(row.get("t")) not in (int, float) or not math.isfinite(row["t"]):
            return blocked("CDP_TERMINAL_CLOCK_MISSING")
        key = sid, epoch, seq
        if rendered:
            if (row.get("kind") not in {"preview", "final_token_stream", "final"}
                    or not isinstance(row.get("text_zh"), str) or not row["text_zh"]):
                return blocked("CDP_VISIBLE_CUE_CONTENT_MISSING")
            visible[key].append(row)
        if removal:
            removed[key].append(row)
        if delta:
            wire_deltas[key].append(row)
        if terminal:
            if row["type"] == "caption" and (not isinstance(row.get("text_zh"), str) or not row["text_zh"]):
                return blocked("CDP_WIRE_FINAL_CONTENT_MISSING")
            terminals[key].append(row)
            terminal_types[row["type"]] += 1
    if not visible or not actual_counts["ws_received"]:
        return blocked("CDP_TERMINAL_CUES_UNMEASURED")
    missing = sorted(key for key in visible if len(terminals[key]) == 0)
    duplicate = sorted(key for key in visible if len(terminals[key]) > 1)
    invalid = []
    network_rows = None

    def reset_cancel_proof(key, revisions, terminal):
        """A player reset needs both extension and independent CDP custody evidence."""
        nonlocal network_rows
        sid, epoch, seq = key
        removals = removed[key]
        if (len(removals) != 1 or removals[0].get("remove_reason") != "player_reset"
                or not all(row["t"] < removals[0]["t"] for row in revisions)):
            return "FAIL", "VISIBLE_DRAFT_NOT_RETRACTED_BY_DISCARD"
        is_discard = terminal["type"] == "caption_discard"
        if is_discard and not isinstance(terminal.get("reason"), str):
            return "BLOCKED", "RESET_CANCEL_DISCARD_REASON_MISSING"
        if is_discard and terminal["reason"] != "cancelled":
            return "FAIL", "VISIBLE_DRAFT_NOT_RETRACTED_BY_DISCARD"
        if type(counts.get("cancel_sent")) is not int or counts["cancel_sent"] != actual_counts["cancel_sent"]:
            return "BLOCKED", "RESET_CANCEL_DIAGNOSTIC_COUNTS_MISSING_OR_INCOMPLETE"
        controls = [
            row for row in events if row.get("stage") == "cancel_sent"
            or (row.get("stage") == "ws_received" and row.get("type") in {"ready", "finished"})
        ]
        if any(not isinstance(row.get("session_id"), str) or not row["session_id"]
               or type(row.get("epoch")) is not int or type(row.get("t")) not in (int, float)
               or not math.isfinite(row["t"]) for row in controls):
            return "BLOCKED", "RESET_CANCEL_CONTROL_IDENTITY_OR_CLOCK_MISSING"
        by_session = [row for row in controls if row["session_id"] == sid]
        ready = [row for row in by_session if row.get("type") == "ready"]
        cancel = [row for row in by_session if row["stage"] == "cancel_sent"]
        finished = [row for row in by_session if row.get("type") == "finished"]
        if (any(len(rows) != 1 for rows in (ready, cancel, finished))
                or any(rows[0]["epoch"] != epoch for rows in (ready, cancel, finished))):
            return "FAIL", "RESET_CANCEL_CONTROL_CHAIN_MISSING_OR_WRONG_EPOCH"
        ready_t, cancel_t, finish_t = (rows[0]["t"] for rows in (ready, cancel, finished))
        # Retirement times out at 3s in offscreen. A timeout/abort is not a terminal.
        if (not ready_t < min(row["t"] for row in revisions)
                or not max(row["t"] for row in revisions) < cancel_t < finish_t
                or not max(row["t"] for row in revisions) < terminal["t"] < finish_t
                or (is_discard and not cancel_t < terminal["t"])
                or finish_t - cancel_t > 3000):
            return "FAIL", "RESET_CANCEL_CONTROL_ORDER_OR_TIMEOUT"

        if network_rows is None:
            network_path = run_dir / "websocket_lifecycle.jsonl"
            if not network_path.is_file():
                return "BLOCKED", "RESET_CANCEL_NETWORK_EVIDENCE_MISSING"
            try:
                network_rows = _read_jsonl(network_path)
            except (OSError, json.JSONDecodeError):
                return "BLOCKED", "RESET_CANCEL_NETWORK_EVIDENCE_UNREADABLE"
        if (not network_rows or any(not isinstance(row, dict)
                or not isinstance(row.get("request_id"), str) or not row["request_id"]
                or type(row.get("t_monotonic_s")) not in (int, float)
                or not math.isfinite(row["t_monotonic_s"]) or row["t_monotonic_s"] < 0
                or not isinstance(row.get("type"), str) for row in network_rows)):
            return "BLOCKED", "RESET_CANCEL_NETWORK_IDENTITY_OR_CLOCK_MISSING"
        network_ready = [row for row in network_rows
                         if row["type"] == "ready" and row.get("session_id") == sid]
        if len(network_ready) != 1:
            return "FAIL", "RESET_CANCEL_NETWORK_READY_MISSING_OR_DUPLICATE"
        request_id = network_ready[0]["request_id"]
        request = [row for row in network_rows if row["request_id"] == request_id]
        if any(a["t_monotonic_s"] > b["t_monotonic_s"] for a, b in zip(request, request[1:])):
            return "FAIL", "RESET_CANCEL_NETWORK_CLOCK_NONMONOTONIC"
        # Socket closure and frame errors may have no session_id; all actual
        # typed server/control frames on the selected request must retain its SID.
        request_ready = [row for row in request if row["type"] == "ready"]
        request_cancel = [row for row in request if row["type"] == "cancel"]
        request_finished = [row for row in request if row["type"] == "finished"]
        request_terminal = [row for row in request if row["type"] in {"caption", "caption_discard"}
                            and row.get("seq") == seq]
        chain = (request_ready, request_cancel, request_terminal, request_finished)
        if any(len(rows) != 1 for rows in chain):
            return "FAIL", "RESET_CANCEL_NETWORK_CHAIN_MISSING_OR_WRONG_IDENTITY"
        if (any(not isinstance(rows[0].get("session_id"), str) or not rows[0]["session_id"] for rows in chain)
                or (request_terminal[0]["type"] == "caption_discard" and not isinstance(request_terminal[0].get("reason"), str))):
            return "BLOCKED", "RESET_CANCEL_NETWORK_CHAIN_METADATA_MISSING"
        if (any(rows[0]["session_id"] != sid for rows in chain)
                or request_terminal[0]["type"] != terminal["type"]
                or (is_discard and request_terminal[0].get("reason") != "cancelled")):
            return "FAIL", "RESET_CANCEL_NETWORK_CHAIN_MISSING_OR_WRONG_IDENTITY"
        if not is_discard:
            wire_text = request_terminal[0].get("text_zh")
            if not isinstance(wire_text, str) or not wire_text:
                return "BLOCKED", "RESET_CANCEL_NETWORK_FINAL_TEXT_MISSING"
            if wire_text != terminal["text_zh"]:
                return "FAIL", "RESET_CANCEL_NETWORK_FINAL_TEXT_MISMATCH"
        ready_s, cancel_s, terminal_s, finish_s = (rows[0]["t_monotonic_s"] for rows in chain)
        if (not ready_s < cancel_s < finish_s or not ready_s < terminal_s < finish_s
                or (is_discard and not cancel_s < terminal_s) or finish_s - cancel_s > 3
                or any(row["type"] in {"socket_closed", "frame_error", "error", "malformed_protocol_frame"}
                       and row["t_monotonic_s"] <= finish_s for row in request)):
            return "FAIL", "RESET_CANCEL_NETWORK_ORDER_OR_TIMEOUT"
        return "PASS", None

    for key, revisions in sorted(visible.items()):
        if len(terminals[key]) != 1:
            continue
        terminal = terminals[key][0]
        finals = [row for row in revisions if row["kind"] == "final"]
        if finals:
            if terminal["type"] != "caption":
                invalid.append({"cue": key, "reason": "FINAL_DOM_TERMINATED_BY_DISCARD"})
            elif any(row["text_zh"] != terminal["text_zh"] for row in finals):
                invalid.append({"cue": key, "reason": "FINAL_DOM_WIRE_TEXT_MISMATCH"})
            elif any(row["t"] <= terminal["t"] for row in finals):
                invalid.append({"cue": key, "reason": "FINAL_DOM_PRECEDES_WIRE_FINAL"})
        else:
            # A terminal cannot precede a visible provisional revision, regardless
            # of whether it is a final or discard. No cleared cue may reappear.
            if (any(row["t"] >= terminal["t"] for row in revisions)
                    or any(revision["t"] >= removal["t"] for revision in revisions for removal in removed[key])):
                invalid.append({"cue": key, "reason": "VISIBLE_DRAFT_NOT_RETRACTED_BY_DISCARD"})
                continue
            if any(row.get("remove_reason") == "player_reset" for row in removed[key]):
                # The renderer samples removal on a later animation frame; it can
                # observe clearing slightly before or after the received discard.
                # In either case this is a player reset and needs the old socket proof.
                status, reason = reset_cancel_proof(key, revisions, terminal)
                if status == "BLOCKED":
                    return blocked(reason)
                if status == "FAIL":
                    invalid.append({"cue": key, "reason": reason})
                    continue
            elif terminal["type"] == "caption_discard" and not any(row["t"] >= terminal["t"] for row in removed[key]):
                invalid.append({"cue": key, "reason": "VISIBLE_DRAFT_NOT_RETRACTED_BY_DISCARD"})
                continue
            if (terminal["type"] == "caption_discard"
                    or any(row.get("remove_reason") == "player_reset" for row in removed[key])) and any(not any(delta["t"] <= row["t"] and delta.get("text_zh") == row["text_zh"]
                           and delta.get("delta_kind") == row["kind"] for delta in wire_deltas[key])
                   for row in revisions):
                invalid.append({"cue": key, "reason": "DISCARDED_DOM_NOT_LINKED_TO_WIRE_DELTA"})
    failed = bool(missing or duplicate or invalid)
    return {
        "status": "FAIL" if failed else "PASS",
        "reason": ("VISIBLE_CUE_TERMINAL_CARDINALITY" if missing or duplicate
                   else "VISIBLE_CUE_TERMINAL_CONTENT_OR_ORDER" if invalid else "VISIBLE_CUE_TERMINALS_COMPLETE"),
        "visible_cues": len(visible),
        "ws_caption_count": terminal_types["caption"],
        "ws_discard_count": terminal_types["caption_discard"],
        "missing_cues": missing, "duplicate_cues": duplicate, "invalid_terminal_cues": invalid,
    }


def evaluate_release(
    holdout: dict[str, Any], thresholds_path: Path, *,
    promotion_tier: str = "default_quality",
    regression: dict[str, Any] | None = None,
    soak: dict[str, Any] | None = None,
    interaction_dir: Path | None = None,
    fallback_dir: Path | None = None,
    bgm_srt: Path | None = None,
    development_manifests: list[Path] | None = None,
) -> dict[str, Any]:
    """Combine independent paired cohorts with the existing raw long-play analyzer."""
    from p0.stage8_eval.analyze_soak import analyze_soak

    thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
    statuses = []
    reasons = []
    terminal_checks = {}
    joined = {**holdout, "human_review": dict(holdout.get("human_review") or {})}
    independent = regression is not None and soak is not None and interaction_dir is not None and fallback_dir is not None
    if not independent:
        statuses.append("BLOCKED")
        reasons.append("INDEPENDENT_REGRESSION_AND_SOAK_EVIDENCE_REQUIRED")
    else:
        roles = [cohort.get("roles") or {} for cohort in (holdout, regression, soak)]
        source_status, source_reason = _holdout_is_independent(roles, development_manifests)
        statuses.append(source_status)
        reasons.append(source_reason)
        for split, role_map in zip(("holdout", "regression", "soak"), roles):
            for role in ("deployed", "candidate"):
                run = role_map.get(role) or {}
                identity = run.get("bundle_identity")
                base = roles[0].get(role) or {}
                if not identity or identity != base.get("bundle_identity"):
                    statuses.append("BLOCKED")
                    reasons.append(f"BUNDLE_IDENTITY_UNVERIFIED_{split.upper()}_{role.upper()}")
                if ((run.get("dataset_identity") or {}).get("split") != split
                        or (run.get("review") or {}).get("status") != "MEASURED"):
                    statuses.append("BLOCKED")
                    reasons.append(f"COHORT_REVIEW_UNVERIFIED_{split.upper()}_{role.upper()}")
        all_runs = [role_map.get(role) or {} for role_map in roles for role in ("deployed", "candidate")]
        run_ids = [r.get("run_id") for r in all_runs]
        unit_hashes = [cohort.get("units_sha256") for cohort in (holdout, regression, soak)]
        if (any(not run_id for run_id in run_ids) or len(set(run_ids)) != len(run_ids)
                or any(not sha for sha in unit_hashes) or len(set(unit_hashes)) != 3):
            statuses.append("BLOCKED")
            reasons.append("NONINDEPENDENT_COHORTS")
        if any(cohort.get("thresholds_sha256") != sha256_file(thresholds_path)
               for cohort in (holdout, regression, soak)):
            statuses.append("BLOCKED")
            reasons.append("COHORT_THRESHOLDS_MISMATCH")

        # Formal release additionally requires content/causality and explicit
        # closure for every candidate's visible cues, independent of D-soak stability.
        for name, path in (
            ("holdout", (roles[0].get("candidate") or {}).get("run_dir")),
            ("regression", (roles[1].get("candidate") or {}).get("run_dir")),
            ("soak", (roles[2].get("candidate") or {}).get("run_dir")),
            ("interaction", interaction_dir),
            ("fallback", fallback_dir),
        ):
            check = (_strict_visible_terminals(Path(path)) if path is not None
                     else {"status": "BLOCKED", "reason": "CDP_TERMINAL_EVIDENCE_MISSING"})
            terminal_checks[name] = check
            statuses.append(check["status"])
            if check["status"] != "PASS":
                reasons.append(name.upper() + "_" + check["reason"])

        regression_review = regression.get("human_review") or {}
        if regression_review.get("verified") is not True:
            statuses.append("BLOCKED")
            reasons.append("INDEPENDENT_PROTECTED_REVIEW_MISSING")
        else:
            for field in ("protected_new_e4", "protected_key_info_regressions"):
                joined["human_review"][field] = regression_review.get(field)

        soak_candidate = roles[2].get("candidate") or {}
        soak_deployed = roles[2].get("deployed") or {}
        soak_off = roles[2].get("subtitles_off") or {}
        if not soak_off.get("run_dir") or not _off_bundle_matches(Path(soak_off["run_dir"]), soak_candidate.get("bundle_identity")):
            statuses.append("BLOCKED")
            reasons.append("SOAK_SUBTITLES_OFF_COMMON_BUNDLE_UNVERIFIED")
        def enough_soak(run):
            start, end, wall = (run.get(key) for key in ("media_start_s", "current_time_s", "wall_seconds"))
            return (all(type(v) in (int, float) and math.isfinite(v) for v in (start, end, wall))
                    and end - start >= 2700 and wall >= 2700 and run.get("ended") is True)
        if not all(enough_soak(run) for run in (soak_candidate, soak_deployed, soak_off)):
            statuses.append("BLOCKED")
            reasons.append("INSUFFICIENT_SOAK_DURATION")
        soak_gates = evaluate_gates(soak, thresholds, promotion_tier=promotion_tier)["gates"]
        for name in ("g0_identity_and_dom", "g1_lifecycle", "g2_availability_and_latency", "g3_resources"):
            statuses.append(soak_gates[name]["status"])
            if soak_gates[name]["status"] != "PASS":
                reasons.extend("SOAK_" + reason for reason in soak_gates[name]["reasons"])

        # Recompute the analyzer verdict from original directories, never trust a copied PASS.
        for name, path in (("interaction", interaction_dir), ("fallback", fallback_dir)):
            manifest_path = path / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
            summary_path = path / "chrome_run_summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
            observed = _bundle_identity(manifest, summary, path)
            expected = soak_candidate.get("bundle_identity")
            matches_bundle = (_matches_forced_bundle(expected, observed) if name == "fallback"
                              else bool(expected) and expected == observed)
            if (not matches_bundle or not manifest.get("run_id") or manifest["run_id"] in run_ids):
                statuses.append("BLOCKED")
                reasons.append(f"{name.upper()}_BUNDLE_OR_RUN_ID_UNVERIFIED")
            run_ids.append(manifest.get("run_id"))
        if (soak_candidate.get("run_dir") and soak_off.get("run_dir")
                and soak_candidate.get("bundle_identity")):
            analyzer = analyze_soak(
                thresholds_path=thresholds_path,
                candidate_45m_dir=Path(soak_candidate["run_dir"]),
                subtitles_off_45m_dir=Path(soak_off["run_dir"]),
                interactive_10m_dir=interaction_dir,
                forced_fallback_60s_dir=fallback_dir,
                bgm_srt_path=bgm_srt, require_forced_fallback=True,
            )
            statuses.append(analyzer["soak_verdict"])
            reasons.extend(analyzer["reasons"])
            fallback_trace = _read_jsonl(fallback_dir / "model.jsonl")
            if not fallback_trace:
                statuses.append("BLOCKED")
                reasons.append("FORCED_FALLBACK_TRACE_MISSING")
            elif not any(event.get("stage") == "asr_end" and event.get("session_id")
                         and event.get("asr_backend") == "speech_cpp_gpu"
                         and event.get("fallback_reason") == "ane_assets_missing" for event in fallback_trace):
                statuses.append("FAIL")
                reasons.append("FORCED_FALLBACK_CORRELATED_ASR_EVENT_MISSING")
        else:
            statuses.append("BLOCKED")
            reasons.append("RAW_SOAK_EVIDENCE_REQUIRED")

    screening = evaluate_gates(joined, thresholds, promotion_tier=promotion_tier)
    return {**screening, "scope": "formal_release", "cohort_screening_verdict": screening["verdict"],
            "verdict": _worst_verdict([screening["verdict"], *statuses]),
            "independent_evidence": {"status": _worst_verdict(statuses), "reasons": reasons,
                                     "visible_terminal_checks": terminal_checks}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate existing Stage 8 Chrome recordings.")
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument("--units", type=Path)
    parser.add_argument("--judgments", type=Path)
    parser.add_argument("--expected-eligible-units", type=int)
    parser.add_argument("--promotion-tier", choices=("default_quality", "default_latency", "opt_in_quality"),
                        default="default_quality")
    for cohort in ("regression", "soak"):
        parser.add_argument(f"--{cohort}-runs", nargs="+", type=Path)
        parser.add_argument(f"--{cohort}-units", type=Path)
        parser.add_argument(f"--{cohort}-judgments", type=Path)
    parser.add_argument("--development-manifests", nargs="+", type=Path)
    parser.add_argument("--interaction-run", type=Path)
    parser.add_argument("--fallback-run", type=Path)
    parser.add_argument("--bgm-intervals-srt", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    report = aggregate_runs(
        args.runs, args.units, args.judgments, args.thresholds,
        expected_eligible_units=args.expected_eligible_units,
    )
    additional = {}
    for cohort in ("regression", "soak"):
        runs, units, judgments = (getattr(args, f"{cohort}_{field}") for field in ("runs", "units", "judgments"))
        if runs and units and judgments:
            additional[cohort] = aggregate_runs(runs, units, judgments, args.thresholds)
    report["acceptance"] = evaluate_release(
        report, args.thresholds, promotion_tier=args.promotion_tier,
        regression=additional.get("regression"), soak=additional.get("soak"),
        interaction_dir=args.interaction_run, fallback_dir=args.fallback_run, bgm_srt=args.bgm_intervals_srt,
        development_manifests=args.development_manifests,
    )
    report["independent_cohorts"] = additional
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(report, destination, ensure_ascii=False, allow_nan=False, indent=2)
        destination.write("\n")
    print(json.dumps(report["acceptance"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
