"""Hash the actual model assets resolved by the selected engine profile before playback."""

from __future__ import annotations

import argparse
import json
import hashlib
from pathlib import Path
from typing import Any

from p0.stage8_eval.contracts import sha256_file


class Fingerprints:
    def __init__(self, cache: Path, frozen: Path | None, frozen_cache: Path | None):
        self.cache = cache
        self.frozen_cache = frozen_cache
        self.frozen = json.loads(frozen.read_text()) if frozen is not None else {}
        self.source_sha = sha256_file(frozen) if frozen is not None else None
        self.files: dict[str, dict[str, Any]] = {}

    def file(self, path: Path) -> str:
        logical = path.relative_to(self.cache).as_posix()
        if logical in self.files:
            return self.files[logical]["sha256"]
        resolved = path.resolve(strict=True)
        before = resolved.stat()
        prior = self.frozen.get(logical)
        if (self.frozen_cache is not None and isinstance(prior, dict)
                and isinstance(prior.get("resolved"), str)
                and (self.frozen_cache / prior["resolved"]).resolve() == resolved
                and prior.get("size") == before.st_size and prior.get("mtime_ns") == before.st_mtime_ns
                and isinstance(prior.get("sha256"), str) and len(prior["sha256"]) == 64):
            digest, method = prior["sha256"], "frozen_fingerprint"
        else:
            digest, method = sha256_file(path), "sha256_file"
        after = resolved.stat()
        if (path.resolve(strict=True) != resolved
                or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)):
            raise ValueError(f"Asset changed during fingerprint collection: {logical}")
        self.files[logical] = {
            "resolved": str(resolved), "size": before.st_size, "mtime_ns": before.st_mtime_ns,
            "sha256": digest, "method": method,
        }
        return digest

    def directory(self, path: Path) -> str:
        entries = []
        for child in sorted(path.rglob("*")):
            if child.is_file():
                digest = self.file(child)
                entries.append({"path": child.relative_to(path).as_posix(),
                                "size": self.files[child.relative_to(self.cache).as_posix()]["size"],
                                "sha256": digest})
        if not entries:
            raise ValueError(f"Empty model directory: {path.name}")
        # Match contracts.sha256_dir_manifest, including its ASCII JSON serialization.
        return hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def model_receipt(manifest: dict, profile_path: Path, profile_id: str, *,
                  frozen: Path | None = None, frozen_cache: Path | None = None) -> dict[str, Any]:
    from subtitle_service import config as engine_config, local_pipeline as engine_pipeline
    from subtitle_service.config import LocalProfile, load_settings
    from subtitle_service.local_pipeline import LocalBackend, NeMoAneBridge, VAD_SHA

    result = {"schema_version": "stage8-model-assets-v1", "run_id": manifest.get("run_id"),
              "profile_id": profile_id, "effective_profile_sha256": sha256_file(profile_path),
              "status": "BLOCKED",
              "engine_source": {
                  name: {"path": str(Path(module.__file__).resolve()), "sha256": sha256_file(Path(module.__file__))}
                  for name, module in (("config", engine_config), ("local_pipeline", engine_pipeline))
              }}
    try:
        settings = load_settings(profile_path)
        profile = settings.profiles.get(profile_id)
        if not isinstance(profile, LocalProfile) or not profile.enabled or profile.asr.type != "speech_cpp_nemo":
            raise ValueError("Asset receipt requires a supported local speech.cpp NeMo profile")
        backend = LocalBackend(Path(settings.cache_root), profile)
        try:
            if backend.missing:
                raise ValueError("Selected profile has missing model assets")
            cache = Path(settings.cache_root)
            fp = Fingerprints(cache, frozen, frozen_cache)
            ane_dir = backend.speech_dylib_path.parent.parent / "nemo-ane"
            ane_ready = backend.uses_ane_asr and NeMoAneBridge.is_ready(ane_dir)
            asr_artifacts = {backend.asr_path.name: fp.file(backend.asr_path)}
            asr_model = asr_artifacts[backend.asr_path.name]
            native = {"libspeech.4.dylib": fp.file(backend.speech_dylib_path)}
            vad = fp.file(backend.vad_path)
            if vad != VAD_SHA:
                raise ValueError("VAD does not match the engine checksum")
            if ane_ready:
                native["libnemo_ane.dylib"] = fp.file(ane_dir / "libnemo_ane.dylib")
                for bucket in NeMoAneBridge._ANE_BUCKETS:
                    asr_artifacts[bucket] = fp.directory(ane_dir / bucket)
            else:
                asr_artifacts[backend.vad_path.name] = vad
            # MLX resolves files from this pinned local snapshot, including configuration,
            # weight shards and tokenizer/template metadata. Inventory all its files.
            mt_files = {}
            for path in sorted(backend.mt_path.rglob("*")):
                relative = path.relative_to(backend.mt_path)
                # Hugging Face's download locks/cache metadata are not model inputs.
                if path.is_file() and ".cache" not in relative.parts:
                    mt_files[relative.as_posix()] = fp.file(path)
            if not mt_files.get("tokenizer.json") or not mt_files.get("config.json"):
                raise ValueError("Incomplete MT tokenizer or configuration")
            template = mt_files.get("chat_template.jinja") or mt_files.get("tokenizer_config.json")
            if not template:
                raise ValueError("Missing MT template")
            asr_role = "nemo-baseline" if ane_ready else "nemo-gpu-fallback"
            speaker_enabled = bool(getattr(profile.mt, "pass_speaker", False))
            speaker_dir = cache / "wespeaker"
            speaker_artifacts = None
            if speaker_enabled:
                if backend.speaker_dylib_path is None or backend.speaker_model_path is None:
                    raise ValueError("Selected profile requires WeSpeaker assets")
                native["libspeaker_coreml.dylib"] = fp.file(backend.speaker_dylib_path)
                speaker_artifacts = {backend.speaker_model_path.name: fp.directory(backend.speaker_model_path)}
            result.update(
                cache_root=str(cache), asr_key=asr_role, asr_artifacts=asr_artifacts,
                asr_tokenizer_sha256=asr_model, native=native, vad_sha256=vad,
                mt_revision=profile.mt.model_revision, mt_repository=backend.mt_path.parent.parent.name.removeprefix("models--").replace("--", "/", 1),
                mt_files=mt_files, mt_tokenizer_sha256=mt_files["tokenizer.json"], mt_template_sha256=template,
                files=fp.files, fingerprint_source_sha256=fp.source_sha,
                fingerprint_source_path=str(frozen.resolve()) if frozen is not None else None,
                fingerprint_cache_root=str(frozen_cache.resolve()) if frozen_cache is not None else None,
                asr_file=backend.asr_path.relative_to(cache).as_posix(),
                mt_snapshot=backend.mt_path.relative_to(cache).as_posix(),
                vad_file=backend.vad_path.relative_to(cache).as_posix(),
                speech_native=backend.speech_dylib_path.relative_to(cache).as_posix(),
                ane_directory=ane_dir.relative_to(cache).as_posix() if ane_ready else None,
            )
            if speaker_enabled:
                result["speaker_directory"] = speaker_dir.relative_to(cache).as_posix()
                result["speaker_artifacts"] = speaker_artifacts
            refiner_cfg = getattr(profile, "refiner", None)
            refiner_enabled = bool(refiner_cfg is not None and refiner_cfg.enabled)
            if refiner_enabled:
                from subtitle_service.cohere_asr.refiner import REQUIRED_SNAPSHOT_FILES, quant_cache_filename

                if backend.refiner_path is None:
                    raise ValueError("Selected profile requires Cohere refiner assets")
                refiner_files = {fname: fp.file(backend.refiner_path / fname) for fname in REQUIRED_SNAPSHOT_FILES}
                result["refiner_snapshot"] = backend.refiner_path.relative_to(cache).as_posix()
                result["refiner_revision"] = refiner_cfg.model_revision
                result["refiner_quant_mode"] = refiner_cfg.quant_mode
                result["refiner_compute_dtype"] = refiner_cfg.compute_dtype
                result["refiner_files"] = refiner_files
                result["refiner_tokenizer_sha256"] = refiner_files["tokenizer.json"]
                if backend.refiner_quant_dir is not None:
                    qname = quant_cache_filename(
                        backend.refiner_path, refiner_cfg.quant_mode, refiner_cfg.compute_dtype
                    )
                    qpath = backend.refiner_quant_dir / qname
                    if qpath.is_file():
                        result["refiner_quant_file"] = qpath.relative_to(cache).as_posix()
                        result["refiner_quant_sha256"] = fp.file(qpath)
            if not receipt_matches_manifest(result, manifest):
                raise ValueError("Resolved model assets do not match frozen manifest")
            result["status"] = "VERIFIED"
        finally:
            # LocalBackend constructs executor objects but has not warmed up or started a model.
            for pool in (backend.vad_pool, backend.asr_pool, backend.mt_pool):
                pool.shutdown()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result["reason"] = str(exc)
    return result


def _receipt_files_consistent(receipt: dict) -> bool:
    """Check the recorded aggregate digests against the underlying per-file receipt."""
    files = receipt.get("files")
    if not isinstance(files, dict) or not files:
        return False
    for key, item in files.items():
        if (not isinstance(key, str) or not isinstance(item, dict) or type(item.get("size")) is not int
                or item["size"] < 0 or type(item.get("mtime_ns")) is not int
                or not isinstance(item.get("sha256"), str) or len(item["sha256"]) != 64
                or not isinstance(item.get("resolved"), str)
                or item.get("method") not in {"sha256_file", "frozen_fingerprint"}):
            return False
    reused = [key for key, item in files.items() if item["method"] == "frozen_fingerprint"]
    if reused:
        source = Path(receipt["fingerprint_source_path"]) if receipt.get("fingerprint_source_path") else None
        cache = Path(receipt["fingerprint_cache_root"]) if receipt.get("fingerprint_cache_root") else None
        if (source is None or cache is None or not source.is_file()
                or sha256_file(source) != receipt.get("fingerprint_source_sha256")):
            return False
        prior = json.loads(source.read_text())
        for key in reused:
            original, item = prior.get(key), files[key]
            if (not isinstance(original, dict) or not isinstance(original.get("resolved"), str)
                    or str((cache / original["resolved"]).resolve()) != item["resolved"]
                    or any(original.get(field) != item[field] for field in ("size", "mtime_ns", "sha256"))):
                return False

    asr_file, mt_snapshot, vad_file, speech_native = (receipt.get(key) for key in (
        "asr_file", "mt_snapshot", "vad_file", "speech_native",
    ))
    if any(not isinstance(key, str) or key not in files for key in (asr_file, vad_file, speech_native)):
        return False
    if not isinstance(mt_snapshot, str) or not mt_snapshot:
        return False
    mt_files = {key.removeprefix(mt_snapshot + "/"): item["sha256"]
                for key, item in files.items() if key.startswith(mt_snapshot + "/")}
    if (not mt_files or mt_files != receipt.get("mt_files")
            or mt_files.get("tokenizer.json") != receipt.get("mt_tokenizer_sha256")
            or (mt_files.get("chat_template.jinja") or mt_files.get("tokenizer_config.json"))
            != receipt.get("mt_template_sha256")):
        return False
    asr_artifacts = {Path(asr_file).name: files[asr_file]["sha256"]}
    native = {"libspeech.4.dylib": files[speech_native]["sha256"]}
    vad = files[vad_file]["sha256"]
    ane_dir = receipt.get("ane_directory")
    if ane_dir is None:
        asr_artifacts[Path(vad_file).name] = vad
    elif isinstance(ane_dir, str):
        native_file = ane_dir + "/libnemo_ane.dylib"
        if native_file not in files:
            return False
        native["libnemo_ane.dylib"] = files[native_file]["sha256"]
        buckets = {key.removeprefix(ane_dir + "/").split("/")[0] for key in files
                   if key.startswith(ane_dir + "/") and ".mlmodelc/" in key}
        if not buckets:
            return False
        for bucket in buckets:
            prefix = f"{ane_dir}/{bucket}/"
            entries = [{"path": key.removeprefix(prefix), "size": item["size"], "sha256": item["sha256"]}
                       for key, item in sorted(files.items()) if key.startswith(prefix)]
            asr_artifacts[bucket] = hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    else:
        return False
    speaker_dir = receipt.get("speaker_directory")
    if speaker_dir is not None:
        if not isinstance(speaker_dir, str) or not speaker_dir:
            return False
        spk_native = f"{speaker_dir}/libspeaker_coreml.dylib"
        if spk_native not in files:
            return False
        native["libspeaker_coreml.dylib"] = files[spk_native]["sha256"]
        spk_prefix = f"{speaker_dir}/speaker.mlmodelc/"
        spk_entries = [
            {"path": key.removeprefix(spk_prefix), "size": item["size"], "sha256": item["sha256"]}
            for key, item in sorted(files.items())
            if key.startswith(spk_prefix)
        ]
        if not spk_entries:
            return False
        spk_digest = hashlib.sha256(
            json.dumps(spk_entries, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if receipt.get("speaker_artifacts") != {"speaker.mlmodelc": spk_digest}:
            return False
    elif receipt.get("speaker_artifacts") is not None:
        return False
    refiner_snapshot = receipt.get("refiner_snapshot")
    if refiner_snapshot is not None:
        if not isinstance(refiner_snapshot, str) or not refiner_snapshot:
            return False
        refiner_files = {
            key.removeprefix(refiner_snapshot + "/"): item["sha256"]
            for key, item in files.items()
            if key.startswith(refiner_snapshot + "/")
        }
        if (
            not refiner_files
            or refiner_files != receipt.get("refiner_files")
            or refiner_files.get("tokenizer.json") != receipt.get("refiner_tokenizer_sha256")
            or set(refiner_files) != {"config.json", "processor_config.json", "tokenizer.json", "model.safetensors"}
            or receipt.get("refiner_quant_mode") not in {"q4", "q8-q6"}
            or receipt.get("refiner_compute_dtype") not in {"float16", "bfloat16"}
        ):
            return False
        qfile = receipt.get("refiner_quant_file")
        if qfile is not None:
            from subtitle_service.cohere_asr.refiner import quant_cache_filename

            expected_qname = quant_cache_filename(
                Path(refiner_snapshot),
                receipt["refiner_quant_mode"],
                receipt["refiner_compute_dtype"],
            )
            if (
                not isinstance(qfile, str)
                or qfile != f"cohere-asr/quantized/{expected_qname}"
                or qfile not in files
                or not isinstance(receipt.get("refiner_quant_sha256"), str)
                or len(receipt["refiner_quant_sha256"]) != 64
                or files[qfile]["sha256"] != receipt.get("refiner_quant_sha256")
            ):
                return False
        elif receipt.get("refiner_quant_sha256") is not None:
            return False
    elif any(
        receipt.get(field) is not None
        for field in (
            "refiner_files",
            "refiner_revision",
            "refiner_quant_mode",
            "refiner_compute_dtype",
            "refiner_tokenizer_sha256",
            "refiner_quant_file",
            "refiner_quant_sha256",
        )
    ):
        return False
    return (asr_artifacts == receipt.get("asr_artifacts") and native == receipt.get("native")
            and vad == receipt.get("vad_sha256") and files[asr_file]["sha256"] == receipt.get("asr_tokenizer_sha256")
            and (ane_dir is not None) == (receipt.get("asr_key") == "nemo-baseline"))


def receipt_matches_manifest(receipt: dict, manifest: dict) -> bool:
    roles = manifest.get("roles") or {}
    if receipt.get("asr_key") != roles.get("asr_primary") or not _receipt_files_consistent(receipt):
        return False
    actual_native = "libnemo_ane.dylib" if receipt.get("asr_key") == "nemo-baseline" else "libspeech.4.dylib"
    if (receipt.get("native") or {}).get(actual_native) != (manifest.get("bundle") or {}).get("native_sha256"):
        return False
    models = {m.get("key"): m for m in manifest.get("models", []) if isinstance(m, dict)}
    asr, mt = models.get(roles.get("asr_primary")), models.get(roles.get("mt"))
    if asr is None or mt is None:
        return False
    if receipt.get("mt_revision") != mt.get("revision") or receipt.get("mt_repository") != mt.get("repository"):
        return False
    if (not receipt.get("asr_tokenizer_sha256") or receipt["asr_tokenizer_sha256"] != asr.get("tokenizer_sha256")
            or not receipt.get("mt_tokenizer_sha256") or receipt["mt_tokenizer_sha256"] != mt.get("tokenizer_sha256")
            or not receipt.get("mt_template_sha256") or receipt["mt_template_sha256"] != mt.get("template_sha256")):
        return False
    def matching_assets(model, observed):
        assets = model.get("artifacts")
        if not isinstance(assets, list) or not assets or not isinstance(observed, dict):
            return False
        return all(isinstance(asset, dict) and isinstance(asset.get("path"), str)
                   and observed.get(Path(asset["path"]).name) == asset.get("sha256")
                   and isinstance(asset.get("sha256"), str) and bool(asset["sha256"]) for asset in assets)
    # Every actual ASR artifact must be frozen; for MT, all actual snapshot files
    # are preserved in the observed identity and all manifest weights must match.
    asr_observed = receipt.get("asr_artifacts") or {}
    mt_observed = receipt.get("mt_files") or {}
    fallback = models.get(roles.get("asr_gpu_fallback"))
    if fallback is None:
        return False
    if fallback is not asr and (
        fallback.get("tokenizer_sha256") != receipt.get("asr_tokenizer_sha256")
        or not matching_assets(fallback, {**asr_observed, "silero_vad.onnx": receipt.get("vad_sha256")})
    ):
        return False
    has_speaker_receipt = receipt.get("speaker_directory") is not None
    has_speaker_manifest = roles.get("speaker") is not None
    if has_speaker_receipt != has_speaker_manifest:
        return False
    if has_speaker_receipt:
        speaker_model = models.get(roles["speaker"])
        speaker_observed = {
            **(receipt.get("speaker_artifacts") or {}),
            "libspeaker_coreml.dylib": (receipt.get("native") or {}).get("libspeaker_coreml.dylib"),
        }
        if speaker_model is None or not matching_assets(speaker_model, speaker_observed):
            return False
        if {Path(a["path"]).name for a in speaker_model["artifacts"]} != {"speaker.mlmodelc", "libspeaker_coreml.dylib"}:
            return False
    has_refiner_receipt = receipt.get("refiner_snapshot") is not None
    has_refiner_manifest = roles.get("asr_refiner") is not None
    if has_refiner_receipt != has_refiner_manifest:
        return False
    if has_refiner_receipt:
        refiner_model = models.get(roles["asr_refiner"])
        refiner_observed = receipt.get("refiner_files") or {}
        if (
            refiner_model is None
            or receipt.get("refiner_revision") != refiner_model.get("revision")
            or not receipt.get("refiner_tokenizer_sha256")
            or receipt["refiner_tokenizer_sha256"] != refiner_model.get("tokenizer_sha256")
            or not matching_assets(refiner_model, refiner_observed)
            or {Path(a["path"]).name for a in refiner_model["artifacts"]} != set(refiner_observed)
        ):
            return False
        expected_qmode = refiner_model.get("quant_mode")
        if expected_qmode is not None and receipt.get("refiner_quant_mode") != expected_qmode:
            return False
        expected_cdtype = refiner_model.get("compute_dtype")
        if expected_cdtype is not None and receipt.get("refiner_compute_dtype") != expected_cdtype:
            return False
        # Bidirectional quant cache check: any materialized pre-quantized cache loaded at
        # runtime must match the frozen manifest quant_sha256, and vice versa.
        expected_qsha = refiner_model.get("quant_sha256")
        observed_qsha = receipt.get("refiner_quant_sha256")
        if (expected_qsha is not None or observed_qsha is not None) and observed_qsha != expected_qsha:
            return False
    return (matching_assets(asr, asr_observed) and matching_assets(mt, mt_observed)
            and {Path(a["path"]).name for a in asr["artifacts"]} == set(asr_observed)
            and {name for name in mt_observed if name.endswith(".safetensors")}
            == {Path(a["path"]).name for a in mt["artifacts"] if a["path"].endswith(".safetensors")}
            and bool(receipt.get("vad_sha256")) and bool(receipt.get("native"))
            and bool(receipt.get("files")))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--profile-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fingerprints", type=Path)
    parser.add_argument("--fingerprint-cache", type=Path)
    args = parser.parse_args()
    receipt = model_receipt(json.loads(args.manifest.read_text()), args.profile, args.profile_id,
                            frozen=args.fingerprints, frozen_cache=args.fingerprint_cache)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(receipt, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
