#!/bin/bash
# Run once on the worker host, before main.py (about 175 GB of free disk, on an SSD).
# 1. The prebuilt llama.cpp release, where the worker looks for it, together with the
#    CUDA runtime libraries of the same release: without them the server starts and
#    silently runs on the CPU.
# 2. The model: one build, the shared Engram table and the vision projector.
#    Add the drafter with DRAFT=1.
set -euo pipefail
TAG=${LLAMACPP_TAG:-b13880}
ASSET=${LLAMACPP_ASSET:-ubuntu-cuda-13.5-x64}
BUILD=${HY41_BUILD:-IQ2_XXS}
MODELS=${HY41_DIR:-/opt/inferencekey/models/hy41-flash}
REPO=ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF
REVISION=3391f58804da748d8eb037a9c9be68d99726088e
DIR=${INFERENCEKEY_RUNTIME_DIR:-/opt/inferencekey}/llamacpp/$TAG
URL=https://github.com/ggml-org/llama.cpp/releases/download/$TAG
if [ ! -x "$DIR/llama-server" ]; then
  mkdir -p "$DIR/cudart"
  curl -fsSL "$URL/llama-$TAG-bin-$ASSET.tar.gz" | tar xz -C "$DIR" --strip-components=1
  curl -fsSL "$URL/cudart-llama-$TAG-bin-$ASSET.tar.gz" | tar xz -C "$DIR/cudart"
  find "$DIR/cudart" -name 'lib*.so*' -exec cp -a {} "$DIR/" \;
  rm -rf "$DIR/cudart"
fi
"$DIR/llama-server" --list-devices

command -v hf >/dev/null || pip install -q -U "huggingface_hub" || pip install -q --break-system-packages -U "huggingface_hub"
mkdir -p "$MODELS"
FILES=("Hy4.1-flash-GSQ-RCO-$BUILD.gguf" Hy4.1-flash-Engram-BF16.gguf mmproj-Hy4.1-flash-Q8_0.gguf)
[ "${DRAFT:-0}" = 1 ] && FILES+=(dfly-Hy4.1-flash-Q8_0.gguf)
HF_XET_HIGH_PERFORMANCE=1 hf download "$REPO" "${FILES[@]}" --revision "$REVISION" --local-dir "$MODELS"
ls -l "$MODELS"
