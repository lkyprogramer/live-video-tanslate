#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT}/.model-cache/wespeaker"
MODEL_DIR="${OUT_DIR}/speaker.mlmodelc"
SRC="${ROOT}/engine/native/speaker_coreml.mm"
PY="${ROOT}/engine/.venv/bin/python"
HF_REPO="luokelabs/MOSS-Transcribe-Diarize-CoreAI-ANE"
HF_REV="2a4cb3253a6ed5dee9593efa3037ef1766b2af0d"
FORCE="${1:-}"
if [[ $# -gt 1 || ( -n "${FORCE}" && "${FORCE}" != "--force" ) ]]; then
  echo "Usage: $0 [--force]" >&2
  exit 2
fi

mkdir -p "${OUT_DIR}"

if [[ "${FORCE}" == "--force" || ! -f "${MODEL_DIR}/coremldata.bin" || ! -f "${MODEL_DIR}/metadata.json" || ! -f "${MODEL_DIR}/model.mil" ]]; then
  echo "[1/2] Downloading ane/speaker.mlmodelc from ${HF_REPO}@${HF_REV}..."
  "${PY}" - "${HF_REPO}" "${HF_REV}" "${OUT_DIR}" <<'PY'
import shutil
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

repo, rev, out_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
staging = out_dir / "_hf_staging"
backup = out_dir / "speaker.mlmodelc.bak"
if staging.exists():
    shutil.rmtree(staging)
if backup.exists():
    shutil.rmtree(backup)
try:
    local = Path(
        snapshot_download(
            repo_id=repo,
            revision=rev,
            allow_patterns=["ane/speaker.mlmodelc/**"],
            local_dir=str(staging),
        )
    )
    src = local / "ane/speaker.mlmodelc"
    for req in ("coremldata.bin", "metadata.json", "model.mil"):
        if not (src / req).is_file():
            raise RuntimeError(f"Missing {req} in {src}")
    dst = out_dir / "speaker.mlmodelc"
    moved_old = False
    try:
        if dst.exists():
            shutil.move(str(dst), str(backup))
            moved_old = True
        shutil.move(str(src), str(dst))
    except Exception:
        if moved_old and backup.exists() and not dst.exists():
            shutil.move(str(backup), str(dst))
        raise
    else:
        if backup.exists():
            shutil.rmtree(backup)
    print(f"Downloaded speaker.mlmodelc -> {dst}")
finally:
    if staging.exists():
        shutil.rmtree(staging)
PY
else
  echo "[1/2] Reusing existing ${MODEL_DIR} (pass --force to re-download)."
fi

echo "[2/2] Compiling libspeaker_coreml.dylib (CPU-only CoreML + Accelerate)..."
TMP_DYLIB="${OUT_DIR}/libspeaker_coreml.dylib.tmp.$$"
trap 'rm -f "${TMP_DYLIB}"' EXIT
clang++ -O3 -std=c++20 -fobjc-arc -shared \
  -framework Foundation -framework CoreML -framework Accelerate \
  "${SRC}" -o "${TMP_DYLIB}"
mv -f "${TMP_DYLIB}" "${OUT_DIR}/libspeaker_coreml.dylib"
trap - EXIT

ls -lh "${OUT_DIR}"
du -sh "${MODEL_DIR}"
