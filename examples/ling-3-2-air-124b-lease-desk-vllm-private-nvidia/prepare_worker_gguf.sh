#!/bin/bash
# Run once on the worker host, only for the GGUF variant (LING_VARIANT=gguf).
# Puts the prebuilt llama.cpp release where the worker looks for it, together with
# the CUDA runtime libraries of the same release: without them the server starts
# and silently runs on the CPU.
set -euo pipefail
TAG=${LLAMACPP_TAG:-b13683}
ASSET=${LLAMACPP_ASSET:-ubuntu-cuda-13.5-x64}
DIR=${INFERENCEKEY_RUNTIME_DIR:-/opt/inferencekey}/llamacpp/$TAG
URL=https://github.com/ggml-org/llama.cpp/releases/download/$TAG
mkdir -p "$DIR/cudart"
curl -fsSL "$URL/llama-$TAG-bin-$ASSET.tar.gz" | tar xz -C "$DIR" --strip-components=1
curl -fsSL "$URL/cudart-llama-$TAG-bin-$ASSET.tar.gz" | tar xz -C "$DIR/cudart"
find "$DIR/cudart" -name 'lib*.so*' -exec cp -a {} "$DIR/" \;
rm -rf "$DIR/cudart"
"$DIR/llama-server" --list-devices
