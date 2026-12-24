#!/usr/bin/env bash
# Prepare local Cohere Transcribe 2.0 assets under <repo>/.model-cache/cohere-asr/
# Reuses existing Hugging Face hub cache or pre-quantized cache if present;
# otherwise downloads the pinned revision atomically. Zero hardcoded user paths.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CACHE_ROOT="${MODEL_CACHE_ROOT:-$REPO_ROOT/.model-cache}"

REPO_ID="CohereLabs/cohere-transcribe-2.0"
REPO_DIR_NAME="models--CohereLabs--cohere-transcribe-2.0"
REVISION="e7a14c47621a0b2f905fe22e42f601ac0e218201"
REQUIRED_FILES=("config.json" "processor_config.json" "tokenizer.json" "model.safetensors")

COHERE_DIR="$CACHE_ROOT/cohere-asr"
DEST_SNAP="$COHERE_DIR/$REPO_DIR_NAME/snapshots/$REVISION"
DEST_QUANT_DIR="$COHERE_DIR/quantized"

mkdir -p "$DEST_SNAP" "$DEST_QUANT_DIR"

ACTIVE_TMP=""
cleanup_tmp() {
  if [[ -n "$ACTIVE_TMP" && -e "$ACTIVE_TMP" ]]; then
    rm -f "$ACTIVE_TMP"
  fi
}
trap cleanup_tmp EXIT INT TERM

HF_HUB="${HF_HOME:-$HOME/.cache/huggingface}/hub"
HF_SNAP="$HF_HUB/$REPO_DIR_NAME/snapshots/$REVISION"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
HF_ENDPOINT="${HF_ENDPOINT%/}"

for fname in "${REQUIRED_FILES[@]}"; do
  dest_file="$DEST_SNAP/$fname"
  if [[ -f "$dest_file" && ! -L "$dest_file" && -s "$dest_file" ]]; then
    echo "[ok] already present: $dest_file"
    continue
  fi
  src_file="$HF_SNAP/$fname"
  if [[ -e "$src_file" ]]; then
    resolved_src="$(python3 -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve(strict=True))' "$src_file")"
    if [[ ! -f "$resolved_src" || ! -s "$resolved_src" ]]; then
      echo "[error] local source asset is not a non-empty regular file: $resolved_src" >&2
      exit 1
    fi
    ACTIVE_TMP="$DEST_SNAP/.${fname}.$$.tmp"
    cp -c "$resolved_src" "$ACTIVE_TMP" 2>/dev/null || cp "$resolved_src" "$ACTIVE_TMP"
    mv -f "$ACTIVE_TMP" "$dest_file"
    ACTIVE_TMP=""
    echo "[copied] $fname from local HF cache"
  else
    ACTIVE_TMP="$DEST_SNAP/.${fname}.$$.tmp"
    echo "[download] $REPO_ID@$REVISION/$fname"
    curl_args=(-fSL --retry 3 --retry-delay 2 -o "$ACTIVE_TMP")
    if [[ -n "${HF_TOKEN:-}" ]]; then
      curl_args+=(-H "Authorization: Bearer $HF_TOKEN")
    fi
    curl "${curl_args[@]}" "$HF_ENDPOINT/$REPO_ID/resolve/$REVISION/$fname"
    mv -f "$ACTIVE_TMP" "$dest_file"
    ACTIVE_TMP=""
    echo "[downloaded] $fname"
  fi
done

# Reuse pre-quantized q4 FP16 safetensors cache if available so warmup is < 1s.
QUANT_NAME="${REPO_DIR_NAME}_${REVISION:0:12}_q4_fp16_v1.safetensors"
DEST_QUANT="$DEST_QUANT_DIR/$QUANT_NAME"
SRC_QUANT="${COHERE_QUANT_CACHE_DIR:-$HOME/.cache/cohere-asr/quantized}/$QUANT_NAME"
if [[ -f "$DEST_QUANT" && ! -L "$DEST_QUANT" && -s "$DEST_QUANT" ]]; then
  echo "[ok] pre-quantized cache present: $DEST_QUANT"
elif [[ -f "$SRC_QUANT" && -s "$SRC_QUANT" ]]; then
  ACTIVE_TMP="$DEST_QUANT_DIR/.${QUANT_NAME}.$$.tmp"
  cp -c "$SRC_QUANT" "$ACTIVE_TMP" 2>/dev/null || cp "$SRC_QUANT" "$ACTIVE_TMP"
  mv -f "$ACTIVE_TMP" "$DEST_QUANT"
  ACTIVE_TMP=""
  echo "[copied] pre-quantized cache: $QUANT_NAME"
else
  echo "[info] pre-quantized cache $QUANT_NAME not found locally; engine will build it on first warmup."
fi

echo "[done] Cohere assets ready under $COHERE_DIR"
