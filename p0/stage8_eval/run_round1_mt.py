"""Paired Stage 8 MT screening on frozen clean-Japanese and historical ASR inputs."""

from __future__ import annotations

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import subprocess
import time
from typing import Any

from p0.stage8_eval.bench_mt import CHRF2_STANDARD_SIGNATURE
from p0.stage8_eval.contracts import canonical_json_sha256, sha256_file
from p0.stage8_eval.run_p2_index2b_screen import _score_predictions
from p0.stage8_eval.score import nearest_rank_quantile
from subtitle_service.app import chinese as gateway_chinese
from subtitle_service.local_pipeline import Qwen3Translator
from subtitle_service.mt_cache_contract import canonical_prompt_ids


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "p0/evidence"
P2 = EVIDENCE / "stage8-batch3-20261127/p2_index2b_screen/p2_index2b_screen_summary.json"
STAGE6 = EVIDENCE / "stage6-ep01-20261126"
CLEAN_HISTORY = EVIDENCE / "stage8-batch2-20261126/t3_mt/b_corrected_654.json"
LIVE_HISTORY = STAGE6 / "run_a_aligned_captions.json"
LIVE_SPANS = STAGE6 / "stratified_120_audit.json"
TRACKS = ("clean_jp", "live_asr_ja")
ARMS = ("qwen3", "hy_mt3")
MAX_TOKENS = 256
HY_EOS = 120020
KANA = re.compile(r"[\u3041-\u309f\u30a1-\u30ff\u31f0-\u31ff\uff66-\uff9f]")
MODELS = {
    "qwen3": (
        "mlx-community/Qwen3-4B-Instruct-2507-4bit",
        "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b",
        "2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f",
    ),
    "hy_mt3": (
        "Xylolabs/Hy-MT3-1.8B-MLX-8bit",
        "9ea878388559a65f3750c8635ff489ad1d916029",
        "2ee37ba4307b1e7e6d21d84878a78cbaade7b216ae4672d9c52a218541308330",
    ),
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def build_inputs() -> dict[str, Any]:
    source = read_json(P2)
    old_live = {r["cue_idx"]: r for r in source["live_asr_rows"]}
    live_spans = {r["cue_idx"]: r["arm_a_items"] for r in read_json(LIVE_SPANS)}
    clean_prior = read_json(CLEAN_HISTORY)["rows"]
    live_prior = read_json(LIVE_HISTORY)["captions"]
    units = []
    for row in sorted(source["clean_jp_rows"], key=lambda r: r["start_s"]):
        unit = {k: row[k] for k in ("cue_idx", "category", "primary_tag", "note", "start_s", "end_s", "gold_zh", *TRACKS)}
        cue_id = unit["cue_idx"]
        if old_live[cue_id]["live_asr_ja"] != unit["live_asr_ja"]:
            raise ValueError(f"Different archived ASR inputs for cue {cue_id}")
        clean_start = unit["start_s"]
        live_sources = live_spans[cue_id]
        if "".join(str(item["asr_ja"] or "") for item in live_sources).strip() != unit["live_asr_ja"]:
            raise ValueError(f"Different archived ASR spans for cue {cue_id}")
        live_start = min((r["seg_start_s"] for r in live_sources), default=clean_start)
        # Reuse only preceding valid translations. A near-simultaneous live cue can
        # overlap a matched subtitle span, so gate it at actual final DOM visibility.
        clean = sorted(
            (r for r in clean_prior if r["valid"] and r["stop_reason"] == "eos"
             and r["jp"].strip() and r["oracle_zh"].strip() and r["cue_idx"] != cue_id
             and r["end_s"] <= clean_start),
            key=lambda r: r["end_s"],
        )
        live = sorted(
            (r for r in live_prior if r["final_vis_media_s"] is not None
             and r["text_ja"].strip() and r["text_zh"].strip()
             and r["seg_end_s"] <= live_start and r["final_vis_media_s"] <= live_start
             and cue_id not in r["matched_cue_ids"]),
            key=lambda r: r["final_vis_media_s"],
        )
        clean = clean[-4:] if clean and clean_start - clean[-1]["end_s"] <= 12 else []
        live = live[-4:] if live and live_start - live[-1]["seg_end_s"] <= 12 else []
        unit["history"] = {
            "clean_jp": [[r["jp"], r["oracle_zh"]] for r in clean],
            "live_asr_ja": [[r["text_ja"], r["text_zh"]] for r in live],
        }
        unit["history_provenance"] = {
            "clean_jp": {"target_start_s": clean_start, "entries": [
                {"cue_idx": r["cue_idx"], "source_end_s": r["end_s"]} for r in clean
            ]},
            "live_asr_ja": {"target_start_s": live_start, "entries": [
                {"seq": r["seq"], "source_end_s": r["seg_end_s"], "final_visible_s": r["final_vis_media_s"]} for r in live
            ]},
        }
        units.append(unit)
    counts = Counter(r["primary_tag"] for r in units)
    if len(units) != 26 or len({r["cue_idx"] for r in units}) != 26 or counts["OK"] != 8 or counts["E3"] + counts["E4"] != 18:
        raise ValueError(f"Unexpected Stage 8 source cohort: {counts}")
    return {
        "source_files": {str(p.relative_to(ROOT)): sha256_file(p) for p in (P2, CLEAN_HISTORY, LIVE_HISTORY, LIVE_SPANS)},
        "history_policy": "At most four immediately preceding accepted pairs, identical across arms, reset after a 12-second gap. Clean from B-corrected. Live from archived Stage 6 final DOM captions visible before the target ASR span starts.",
        "units": units,
    }


def hy_mt3_request(text: str, history: list[list[str]]) -> list[dict[str, str]]:
    prompt = "将以下日语台词翻译为简体中文，注意只需要输出翻译后的结果，不要额外解释：\n\n" + text
    if history:
        background = "\n".join(f"日文：{ja}\n中文：{zh}" for ja, zh in history)
        prompt = f"【背景信息】\n{background}\n\n请结合背景信息。{prompt}"
    return [{"role": "user", "content": prompt}]


def hy_mt3_output(text: str, raw: str, stop_reason: str) -> dict[str, Any]:
    kana = bool(KANA.search(text))
    gateway_result = gateway_chinese(text) if text else None
    return {
        "text_zh": text, "stop_reason": stop_reason,
        "valid": stop_reason == "eos" and gateway_result is not None and not kana,
        "kana_leak": kana, "think_leak": "<think>" in raw or "</think>" in raw,
    }


def model_identity(arm: str, snapshot: Path) -> dict[str, Any]:
    repo, revision, weights_sha = MODELS[arm]
    filenames = ("config.json", "generation_config.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "model.safetensors", "model.safetensors.index.json")
    hashes = {name: sha256_file(snapshot / name) for name in filenames}
    if hashes["model.safetensors"] != weights_sha:
        raise ValueError(f"Weights mismatch for {repo}@{revision}")
    if arm == "hy_mt3":
        manifest = {
            name: digest for digest, name in (
                line.split() for line in (snapshot / "MANIFEST").read_text(encoding="utf-8").splitlines()
            )
        }
        if any(manifest.get(name) != digest for name, digest in hashes.items()):
            raise ValueError(f"Config, tokenizer or model manifest mismatch for {repo}@{revision}")
        config = read_json(snapshot / "config.json")
        if config["quantization"]["bits"] != 8 or config["eos_token_id"] != HY_EOS or read_json(snapshot / "generation_config.json")["eos_token_id"] != HY_EOS:
            raise ValueError("Unexpected Hy-MT3 quantization or EOS")
    return {"repository": repo, "revision": revision, "files_sha256": hashes}


class HyMt3Adapter:
    def __init__(self, snapshot: Path) -> None:
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.generate import generate_step
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        self.mx = mx
        self.generate_step = generate_step
        self.model, self.tokenizer = load(snapshot, tokenizer_config={"trust_remote_code": False})
        if self.tokenizer.eos_token_ids != {HY_EOS}:
            raise ValueError(f"Unexpected loaded Hy-MT3 EOS: {self.tokenizer.eos_token_ids}")
        self.sampler = make_sampler(temp=0.0)
        self.logits_processors = make_logits_processors(repetition_penalty=1.05, repetition_context_size=32)

    def translate(self, text: str, history: list[list[str]]) -> dict[str, Any]:
        tokens = canonical_prompt_ids(self.tokenizer, hy_mt3_request(text, history))
        self.mx.synchronize()
        start = time.perf_counter()
        output_ids = []
        stop_reason = "length_limit"
        for token, _ in self.generate_step(
            self.mx.array(tokens, dtype=self.mx.int32), self.model, max_tokens=MAX_TOKENS,
            sampler=self.sampler, logits_processors=self.logits_processors, prefill_step_size=512,
        ):
            tid = int(token)
            if tid == HY_EOS:
                stop_reason = "eos"
                break
            output_ids.append(tid)
        raw = self.tokenizer.decode(output_ids)
        out = Qwen3Translator._clean_output(raw)
        self.mx.synchronize()
        latency = (time.perf_counter() - start) * 1000
        return {
            **hy_mt3_output(out, raw, stop_reason),
            "latency_ms": round(latency, 2), "mem_mib": round(self.mx.get_peak_memory() / 2**20, 2),
            "prompt_tokens": len(tokens), "fed_tokens": len(tokens), "reused_tokens": 0,
            "gen_tokens": len(output_ids),
        }


def qwen_translate(adapter: Any, text: str, history: list[list[str]]) -> dict[str, Any]:
    result = adapter.translate_turn(text, history=[tuple(pair) for pair in history], max_tokens=MAX_TOKENS)
    return {
        "text_zh": result.text_zh, "stop_reason": result.stop_reason, "valid": result.valid,
        "mem_mib": result.metrics["peak_mlx_mib"],
        **{key: result.metrics.get(key) for key in ("latency_ms", "prompt_tokens", "fed_tokens", "reused_tokens", "gen_tokens", "kana_leak")},
        "think_leak": "<think>" in result.text_zh or "</think>" in result.text_zh,
    }


def run_arm(arm: str, snapshot: Path, inputs: dict[str, Any], *, device: str) -> dict[str, Any]:
    import mlx.core as mx
    from p0.stage8_eval.model_adapters import Qwen3MlxMTAdapter

    identity = model_identity(arm, snapshot)
    mx.set_default_device(mx.gpu if device == "gpu" else mx.cpu)
    if device == "gpu" and not mx.metal.is_available():
        raise RuntimeError("GPU comparison requires an available Metal device")
    if arm == "qwen3":
        adapter = Qwen3MlxMTAdapter(snapshot, model_key=arm, context_turns=4, use_kv_cache=True)
        def translate(text: str, history: list[list[str]]) -> dict[str, Any]:
            return qwen_translate(adapter, text, history)
        eos = sorted(adapter.translator._eos_ids)
    else:
        adapter = HyMt3Adapter(snapshot)
        translate = adapter.translate
        eos = [HY_EOS]
    warmup = translate("明日、二時に来てください。", [])
    if not warmup["valid"]:
        raise RuntimeError(f"{arm} tokenizer/inference warmup failed: {warmup}")
    mx.reset_peak_memory()
    results = {}
    for track in TRACKS:
        if arm == "qwen3":
            adapter.translator._reset_cache()
        rows = []
        for row in inputs["units"]:
            text = row[track].strip()
            result = translate(text, row["history"][track]) if text else {
                "text_zh": "", "stop_reason": "empty_input", "valid": False, "latency_ms": None, "mem_mib": None,
            }
            rows.append({"cue_idx": row["cue_idx"], **result})
        results[track] = rows
        print(f"{arm} {track}: {sum(r['valid'] for r in rows)}/{len(rows)} delivered", flush=True)
    return {
        "arm": arm, "inputs_sha256": canonical_json_sha256(inputs), "identity": identity, "runtime": {
            "device": device, "machine": platform.machine(), "macos": platform.mac_ver()[0],
            "mlx": version("mlx"), "mlx_lm": version("mlx-lm"), "transformers": version("transformers"),
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "runner_sha256": sha256_file(Path(__file__)), "pipeline_sha256": sha256_file(ROOT / "engine/src/subtitle_service/local_pipeline.py"),
        },
        "decode": {
            "temperature": 0, "max_tokens": MAX_TOKENS, "eos_token_ids": eos,
            "kv_cache": "canonical replay" if arm == "qwen3" else "fresh prompt per cue",
            "repetition_penalty": 1.08 if arm == "qwen3" else 1.05,
            "kana_logits_mask": arm == "qwen3",
            "kana_repair": False,
        },
        "rows": results,
    }


def summarize(inputs: dict[str, Any], runs: dict[str, Any]) -> dict[str, Any]:
    input_sha = canonical_json_sha256(inputs)
    if any(run["arm"] != arm or run["inputs_sha256"] != input_sha for arm, run in runs.items()):
        raise ValueError("Runs are not paired to this frozen input cohort")
    if len({run["runtime"]["device"] for run in runs.values()}) != 1:
        raise ValueError("Latency comparison requires both arms on the same device")
    units = inputs["units"]
    summary = {"schema_version": "stage8-round1-mt-v1", "inputs_sha256": input_sha,
               "chrf2_signature": CHRF2_STANDARD_SIGNATURE, "tracks": {}}
    for track in TRACKS:
        if any([r["cue_idx"] for r in run["rows"][track]] != [r["cue_idx"] for r in units] for run in runs.values()):
            raise ValueError(f"Incomplete or reordered arm rows in {track}")
        rows = [
            {**unit, **{arm: runs[arm]["rows"][track][index] for arm in ARMS}}
            for index, unit in enumerate(units)
        ]
        metrics = {}
        for cohort, tags in (("all26", None), ("hard18", {"E3", "E4"}), ("protected8", {"OK"})):
            sample = [row for row in rows if tags is None or row["primary_tag"] in tags]
            metrics[cohort] = {}
            for arm in ARMS:
                scores = _score_predictions(sample, field=arm)
                attempts = [r[arm]["latency_ms"] for r in sample if r[arm].get("latency_ms") is not None]
                memory = [r[arm]["mem_mib"] for r in sample if r[arm].get("mem_mib") is not None]
                scores["diagnostic_raw"].update({
                    "attempt_count": len(attempts),
                    "attempt_p50_ms": nearest_rank_quantile(attempts, 0.50),
                    "attempt_p95_ms": nearest_rank_quantile(attempts, 0.95),
                })
                scores["peak_mem_mib"] = max(memory) if memory else None
                scores["stop_reasons"] = dict(Counter(r[arm]["stop_reason"] for r in sample))
                metrics[cohort][arm] = scores
        summary["tracks"][track] = {"metrics": metrics, "paired_rows": rows}
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "qwen3", "hy_mt3", "summarize"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "inputs.json"
    if args.action == "prepare":
        write_json(path, build_inputs())
    elif args.action == "summarize":
        write_json(args.out / "summary.json", summarize(read_json(path), {arm: read_json(args.out / f"{arm}.json") for arm in ARMS}))
    else:
        if args.snapshot is None:
            parser.error("--snapshot is required to run an arm")
        write_json(args.out / f"{args.action}.json", run_arm(args.action, args.snapshot, read_json(path), device=args.device))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
