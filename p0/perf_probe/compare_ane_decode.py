"""Compare the production NeMo ANE C ABI on fixed, real PCM release windows."""

import argparse
import base64
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

RATE = 16000
MODES = {"greedy": 0, "beam": 1, "hybrid": 2}
BUCKETS = ("fc_S256_w8a16.mlmodelc", "fc_M560_w8a16.mlmodelc", "fc_L1024_w8a16.mlmodelc")
TIMES = ("frontend_ms", "predict_ms", "output_copy_ms", "decode_ms", "total_ms")
CANCEL_POINTS = (1, 3, 4, 16)


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest_model(model_dir):
    files = {}
    for bucket in BUCKETS:
        root = model_dir / bucket
        if not root.is_dir() or root.resolve() != root:
            raise ValueError(f"Expected canonical compiled model bucket {root}")
        for file in sorted(root.rglob("*")):
            if file.is_file():
                files[str(file.relative_to(model_dir))] = file_sha(file)
    if not files:
        raise ValueError("No compiled model files")
    return files


def decode(source, root):
    media = root / source["media"]
    start = source.get("media_start_sample", 0)
    end = source.get("media_end_sample")
    media_format = source["format"]
    if media_format == "captured_pcm_jsonl":
        pcm = b"".join(base64.b64decode(row["pcm_b64"], validate=True) for row in lines(media))
        pcm = pcm[start * 2: None if end is None else end * 2]
    elif media_format == "s16le":
        pcm = media.read_bytes()[start * 2: None if end is None else end * 2]
    elif media_format == "ffmpeg":
        end_filter = "" if end is None else f":end_sample={end}"
        pcm = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(media), "-map", "0:a:0",
            "-ac", "1", "-ar", str(RATE), "-af",
            f"aresample={RATE},atrim=start_sample={start}{end_filter}",
            "-acodec", "pcm_s16le", "-f", "s16le", "-",
        ])
    else:
        raise ValueError(f"Unsupported format {media_format}")
    if not pcm or len(pcm) % 2 or (end is not None and len(pcm) != 2 * (end - start)):
        raise ValueError(f"Invalid PCM: {media}")
    if sha(pcm) != source["pcm_sha256"]:
        raise ValueError(f"PCM digest mismatch: {media}")
    return pcm


def prepare(args):
    spec = read(args.spec)
    if not spec["sources"]:
        raise ValueError("No sources")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    windows = []
    sources = []
    seen = set()
    for index, source in enumerate(spec["sources"]):
        name = source["id"]
        if name in seen:
            raise ValueError(f"Duplicate source {name}")
        seen.add(name)
        pcm = decode(source, args.spec.parent)
        trace = args.spec.parent / source["trace"]
        if "trace_sha256" in source and file_sha(trace) != source["trace_sha256"]:
            raise ValueError(f"{name}: trace digest mismatch")
        releases = [r for r in lines(trace) if r.get("stage") == "vad_released"
                    and r["session_id"] == source["session_id"]]
        if not releases or len(releases) != source["expected_windows"]:
            raise ValueError(f"{name}: unexpected release count {len(releases)}")
        segments = set()
        pcm_path = f"source-{index:03d}.s16le"
        (out / pcm_path).write_bytes(pcm)
        for row in releases:
            start, end = row["start_sample"], row["end_sample"]
            segment = row["segment_id"]
            if segment in segments or not 0 <= start < end <= len(pcm) // 2:
                raise ValueError(f"{name}: duplicate or invalid release {segment} {start}:{end}")
            segments.add(segment)
            windows.append({
                "source": name, "session_id": source["session_id"], "segment_id": segment,
                "start_sample": start, "end_sample": end,
                "pad_samples": source["pad_samples"], "pcm_path": pcm_path,
                "window_sha256": sha(pcm[2*start:2*end]),
            })
        sources.append({"id": name, "trace_sha256": file_sha(trace), "pcm_sha256": sha(pcm),
                        "pcm_path": pcm_path, "sample_count": len(pcm)//2, "window_count": len(releases)})
    with (out/"windows.jsonl").open("x") as f:
        for row in windows:
            f.write(json.dumps(row, ensure_ascii=False)+"\n")
    write(out/"receipt.json", {"source_spec_sha256": file_sha(args.spec), "rate": RATE,
          "windows_sha256": file_sha(out/"windows.jsonl"), "sources": sources, "window_count": len(windows)})


class Token(ct.Structure):
    _fields_ = [("token_id", ct.c_int32), ("frame", ct.c_int32)]


class Timings(ct.Structure):
    _fields_ = [(key, ct.c_double) for key in TIMES] + [
        (key, ct.c_int32) for key in ("bucket_mel", "mel_frames", "enc_frames")]


Cancel = ct.CFUNCTYPE(ct.c_int, ct.c_void_p)


class Native:
    def __init__(self, dylib, model_dir, gguf):
        self.lib = lib = ct.CDLL(str(dylib))
        lib.nemo_ane_create.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_char_p, ct.c_size_t]
        lib.nemo_ane_create.restype = ct.c_void_p
        lib.nemo_ane_destroy.argtypes = [ct.c_void_p]
        lib.nemo_ane_destroy.restype = None
        lib.nemo_ane_eval_count.argtypes = [ct.c_void_p]
        lib.nemo_ane_eval_count.restype = ct.c_uint64
        lib.nemo_ane_last_timings.argtypes = [ct.c_void_p, ct.POINTER(Timings)]
        lib.nemo_ane_last_timings.restype = ct.c_int
        lib.nemo_ane_transcribe.argtypes = [
            ct.c_void_p, ct.POINTER(ct.c_float), ct.c_int32, ct.c_int32, ct.c_int32,
            Cancel, ct.c_void_p, ct.c_char_p, ct.c_size_t, ct.POINTER(Token),
            ct.c_int32, ct.POINTER(ct.c_int32), ct.c_char_p, ct.c_size_t,
        ]
        lib.nemo_ane_transcribe.restype = ct.c_int
        error = ct.create_string_buffer(512)
        start = time.perf_counter()
        self.handle = lib.nemo_ane_create(os.fsencode(model_dir), os.fsencode(gguf), error, len(error))
        self.create_ms = (time.perf_counter()-start)*1000
        if not self.handle:
            raise RuntimeError(f"nemo_ane_create failed: {error.value.decode(errors='replace')}")

    def close(self):
        self.lib.nemo_ane_destroy(self.handle)

    def transcribe(self, samples, pad, mode, cancel_at=None):
        text = ct.create_string_buffer(8192)
        n = ct.c_int32()
        tokens = (Token*1024)()
        cancel_calls = 0

        def check(_):
            nonlocal cancel_calls
            cancel_calls += 1
            return int(cancel_calls >= cancel_at)

        cb = Cancel(check) if cancel_at is not None else Cancel()
        before = self.lib.nemo_ane_eval_count(self.handle)
        start = time.perf_counter()
        rc = self.lib.nemo_ane_transcribe(
            self.handle, samples.ctypes.data_as(ct.POINTER(ct.c_float)), len(samples), pad,
            mode, cb, None, text, len(text), tokens, len(tokens), ct.byref(n), None, 0)
        elapsed_ms = (time.perf_counter()-start)*1000
        after = self.lib.nemo_ane_eval_count(self.handle)
        count = n.value
        pairs = [[t.token_id, t.frame] for t in tokens[:max(0, min(count, len(tokens)))]]
        timings = None
        status = "FAIL"
        if cancel_at is not None:
            if rc == 1 and count == 0 and not text.value and cancel_calls == cancel_at:
                status = "PASS"
        elif rc == 0 and after > before and 0 <= count < len(tokens) and len(text.value) < len(text)-1:
            raw = Timings()
            if self.lib.nemo_ane_last_timings(self.handle, ct.byref(raw)) == 0:
                timings = {key: getattr(raw, key) for key, _ in raw._fields_}
                if (raw.mel_frames >= 2 and raw.enc_frames > 0 and raw.bucket_mel >= raw.mel_frames
                        and all(math.isfinite(timings[key]) and timings[key] >= 0 for key in TIMES)
                        and raw.total_ms > 0 and all(t >= 0 and 0 <= f < raw.enc_frames for t,f in pairs)):
                    status = "PASS"
        return {"status": status, "rc": rc, "token_count": count, "tokens": pairs,
                "text": text.value.decode("utf-8"), "wall_ms": elapsed_ms,
                "eval_count_delta": after-before, "cancel_calls": cancel_calls,
                "cancel_at": cancel_at, "timings": timings}


def load_windows(directory):
    import numpy as np

    receipt = read(directory/"receipt.json")
    path = directory/"windows.jsonl"
    if file_sha(path) != receipt["windows_sha256"] or receipt["rate"] != RATE:
        raise ValueError("Window receipt digest or rate mismatch")
    pcm = {}
    for source in receipt["sources"]:
        data = (directory/source["pcm_path"]).read_bytes()
        if len(data) != 2*source["sample_count"] or sha(data) != source["pcm_sha256"]:
            raise ValueError("Source PCM receipt mismatch")
        pcm[source["pcm_path"]] = data
    windows = list(lines(path))
    if not windows or len(windows) != receipt["window_count"]:
        raise ValueError("Window count mismatch")
    keys = set()
    for row in windows:
        key = row["source"], row["session_id"], row["segment_id"]
        start, end = row["start_sample"], row["end_sample"]
        data = pcm[row["pcm_path"]]
        if key in keys or not 0 <= start < end <= len(data)//2 or row["pad_samples"] < 0:
            raise ValueError(f"Invalid window: {key}")
        keys.add(key)
        part = data[2*start:2*end]
        if sha(part) != row["window_sha256"]:
            raise ValueError(f"Window digest mismatch: {key}")
        yield row, np.frombuffer(part, dtype="<i2").astype(np.float32)/32768.0


def longest_window(windows):
    return max(windows, key=lambda item: item[0]["end_sample"] - item[0]["start_sample"])


def worker(args):
    windows = list(load_windows(args.windows))
    native = Native(args.library, args.model_dir, args.gguf)
    failures = 0
    try:
        # Real windows, same deterministic warm-up and cancellation cases in both arms.
        first, samples = longest_window(windows)
        warmup = {name: native.transcribe(samples, first["pad_samples"], mode)
                  for name, mode in MODES.items()}
        if any(row["status"] != "PASS" for row in warmup.values()):
            raise RuntimeError("Warm-up failed")
        cancels = []
        for name, mode in MODES.items():
            for cancel_at in CANCEL_POINTS:
                result = native.transcribe(samples, first["pad_samples"], mode, cancel_at)
                cancels.append({"arm": args.arm, "repeat": args.repeat, "mode": name, **first, **result})
                failures += result["status"] != "PASS"
        with args.output.open("x") as f:
            for row, samples in windows:
                for name, mode in MODES.items():
                    result = native.transcribe(samples, row["pad_samples"], mode)
                    record = {"arm": args.arm, "repeat": args.repeat, "mode": name, **row, **result}
                    f.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+"\n")
                    f.flush()
                    failures += result["status"] != "PASS"
        write(args.output.with_suffix(".receipt.json"), {
            "arm": args.arm, "repeat": args.repeat, "library_sha256": file_sha(args.library),
            "windows_receipt_sha256": file_sha(args.windows/"receipt.json"),
            "cancel_window": first, "create_ms": native.create_ms, "max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "warmup": warmup, "cancel": cancels, "failures": failures,
        })
    finally:
        native.close()
    return int(failures > 0)


def quantiles(values, expected):
    if len(values) != expected or not values:
        return {"n": len(values), "expected": expected, "p50": None, "p95": None}
    ordered = sorted(values)
    return {"n": len(values), "expected": expected,
            "p50": ordered[math.ceil(len(ordered)*.5)-1], "p95": ordered[math.ceil(len(ordered)*.95)-1]}


def run(args):
    windows = list(load_windows(args.windows))
    if args.repeats < 2:
        raise ValueError("At least two repeats are required for AB/BA")
    libraries = {"A": args.a.resolve(strict=True), "B": args.b.resolve(strict=True)}
    library_hashes = {arm: file_sha(path) for arm, path in libraries.items()}
    if library_hashes["A"] == library_hashes["B"]:
        raise ValueError("A and B must be different dylib binaries")
    freeze_sha = None
    if args.freeze is not None:
        freeze = read(args.freeze)
        if library_hashes != {"A": freeze["baseline"], "B": freeze["candidate"]}:
            raise ValueError("Dylib fingerprints do not match candidate freeze")
        freeze_sha = file_sha(args.freeze)
    model = args.model_dir.resolve(strict=True)
    gguf = args.gguf.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output/"configuration.json", {
        "system": platform.platform(), "tool_sha256": file_sha(Path(__file__)),
        "libraries": {k: {"path": str(v), "sha256": library_hashes[k]} for k,v in libraries.items()},
        "freeze_sha256": freeze_sha,
        "model_dir": str(model), "model_files": digest_model(model), "gguf_path": str(gguf),
        "gguf_sha256": file_sha(gguf), "windows_receipt_sha256": file_sha(args.windows/"receipt.json"),
        "window_count": len(windows), "repeats": args.repeats,
        "schedule": "One fresh worker/model per arm/repeat, AB then BA alternating; warmup before each block",
    })
    arms = {}
    failed_workers = []
    for repeat in range(args.repeats):
        for arm in ("AB" if repeat % 2 == 0 else "BA"):
            output = args.output/f"repeat-{repeat}-{arm}.jsonl"
            command = [
                sys.executable, str(Path(__file__).resolve()), "worker",
                "--windows", str(args.windows.resolve()), "--output", str(output.resolve()),
                "--library", str(libraries[arm]), "--model-dir", str(model), "--gguf", str(gguf),
                "--arm", arm, "--repeat", str(repeat),
            ]
            start = time.perf_counter()
            with output.with_suffix(".log").open("x") as log:
                process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            if process.returncode != 0:
                failed_workers.append({"repeat": repeat, "arm": arm, "rc": process.returncode})
            print(f"repeat={repeat} arm={arm} rc={process.returncode} wall_s={time.perf_counter()-start:.2f}", flush=True)
            arms[repeat, arm] = list(lines(output)) if output.is_file() else []
    results = summarize(windows, arms, args.repeats, args.output, failed_workers,
                        library_hashes, file_sha(args.windows/"receipt.json"))
    write(args.output/"summary.json", results)
    return int(results["status"] != "PASS")


def index_key(row):
    return row["source"], row["session_id"], row["segment_id"], row["mode"]


def same_window(row, expected):
    return all(row.get(key) == value for key, value in expected.items())


def valid_cancel(record, arm, repeat, window):
    return (record.get("arm") == arm and record.get("repeat") == repeat
            and same_window(record, window)
            and record.get("status") == "PASS" and record.get("rc") == 1
            and record.get("cancel_calls") == record.get("cancel_at")
            and record.get("token_count") == 0 and record.get("tokens") == []
            and record.get("text") == "" and record.get("timings") is None
            and isinstance(record.get("wall_ms"), (int, float))
            and math.isfinite(record["wall_ms"]) and record["wall_ms"] >= 0
            and isinstance(record.get("eval_count_delta"), int)
            and (record["cancel_at"] < 3 or record["eval_count_delta"] > 0))


def valid_receipt(receipt, arm, repeat, window, library_hashes, windows_hash):
    cancels = receipt.get("cancel", [])
    keys = {(r.get("mode"), r.get("cancel_at")) for r in cancels}
    expected = {(mode, point) for mode in MODES for point in CANCEL_POINTS}
    warmup = receipt.get("warmup", {})
    return (receipt.get("arm") == arm and receipt.get("repeat") == repeat
            and receipt.get("library_sha256") == library_hashes[arm]
            and receipt.get("windows_receipt_sha256") == windows_hash
            and receipt.get("failures") == 0 and receipt.get("cancel_window") == window
            and len(cancels) == len(expected) and keys == expected
            and all(valid_cancel(r, arm, repeat, window) for r in cancels)
            and set(warmup) == set(MODES)
            and all(valid_success(r) for r in warmup.values()))


def valid_success(row):
    timings = row.get("timings")
    if not isinstance(timings, dict):
        return False
    try:
        tokens = row["tokens"]
        return (row["status"] == "PASS" and row["rc"] == 0
                and row["cancel_at"] is None and row["cancel_calls"] == 0
                and row["eval_count_delta"] > 0
                and isinstance(row["text"], str) and row["token_count"] == len(tokens) < 1024
                and timings["mel_frames"] >= 2
                and timings["enc_frames"] > 0 and timings["bucket_mel"] >= timings["mel_frames"]
                and all(t >= 0 and 0 <= f < timings["enc_frames"] for t,f in tokens)
                and all(math.isfinite(v) and v >= 0 for v in
                        [row["wall_ms"], *(timings[key] for key in TIMES)])
                and timings["total_ms"] > 0)
    except (KeyError, TypeError, ValueError):
        return False


def valid_row(row, arm, repeat, expected):
    return (expected is not None and same_window(row, expected)
            and row.get("arm") == arm and row.get("repeat") == repeat
            and valid_success(row))


def summarize(windows, arms, repeats, out, failed_workers, library_hashes, windows_hash):
    expected = {(w["source"], w["session_id"], w["segment_id"], mode): w
                for w,_ in windows for mode in MODES}
    keys = set(expected)
    cancel_window, _ = longest_window(windows)
    differences = []
    invalid = []
    groups = {}
    counts = {}
    for repeat in range(repeats):
        indexes = {}
        for arm in "AB":
            items = arms[repeat, arm]
            index = {index_key(r): r for r in items}
            indexes[arm] = {}
            if set(index) != keys or len(index) != len(items):
                invalid.append({"repeat": repeat, "arm": arm, "observed": len(items), "expected": len(keys)})
            for row in items:
                key = index_key(row)
                if not valid_row(row, arm, repeat, expected.get(key)):
                    invalid.append({"repeat": repeat, "arm": arm, "row": key, "rc": row.get("rc")})
                    continue
                indexes[arm][key] = row
                for source in (row["source"], "*"):
                    group = groups.setdefault((arm, source, row["mode"]), [])
                    group.append(row)
            receipt = out/f"repeat-{repeat}-{arm}.receipt.json"
            if not receipt.is_file() or not valid_receipt(
                    read(receipt), arm, repeat, cancel_window, library_hashes, windows_hash):
                invalid.append({"repeat": repeat, "arm": arm, "invalid_receipt": True})
        for key in sorted(keys):
            a,b = (indexes[arm].get(key) for arm in "AB")
            if a is None or b is None or a["status"] != "PASS" or b["status"] != "PASS":
                continue
            counts[key[3]] = counts.get(key[3], 0)+1
            fields = [field for field in ("text", "tokens", "token_count") if a[field] != b[field]]
            fields += [field for field in ("mel_frames", "enc_frames", "bucket_mel")
                       if a["timings"][field] != b["timings"][field]]
            if fields:
                differences.append({"repeat": repeat, "key": key, "fields": fields})
    summary = {}
    sources = {row["source"] for row,_ in windows}
    for arm in "AB":
        for source in sorted(sources | {"*"}):
            for mode in MODES:
                rows = groups.get((arm, source, mode), [])
                expected = repeats * sum(source == "*" or w["source"] == source for w,_ in windows)
                metrics = {m: quantiles([r["timings"][m] for r in rows], expected) for m in TIMES}
                metrics["wall_ms"] = quantiles([r["wall_ms"] for r in rows], expected)
                summary.setdefault(arm, {}).setdefault(source, {})[mode] = metrics
    return {"status": "PASS" if not differences and not invalid and not failed_workers else "FAIL",
            "fixed_pairs_per_mode": len(windows)*repeats, "compared_pairs": counts,
            "differences": differences, "invalid": invalid, "failed_workers": failed_workers,
            "timing": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(fn=prepare)
    for action, function in (("run", run), ("worker", worker)):
        p = sub.add_parser(action)
        for option in ("windows", "output", "model-dir", "gguf"):
            p.add_argument(f"--{option}", type=Path, required=True)
        if action == "run":
            p.add_argument("--a", type=Path, required=True)
            p.add_argument("--b", type=Path, required=True)
            p.add_argument("--repeats", type=int, default=2)
            p.add_argument("--freeze", type=Path)
        else:
            p.add_argument("--library", type=Path, required=True)
            p.add_argument("--arm", choices=("A", "B"), required=True)
            p.add_argument("--repeat", type=int, required=True)
        p.set_defaults(fn=function)
    args = parser.parse_args()
    return args.fn(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
