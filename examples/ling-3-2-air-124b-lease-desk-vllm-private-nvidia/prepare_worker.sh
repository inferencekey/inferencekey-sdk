#!/usr/bin/env bash
# Prepare a self-hosted InferenceKey worker (Linux x86_64, NVIDIA Blackwell,
# CUDA 13 driver) to serve primitive-ai/Ling-3.2-air-NVFP4A16 with the stock
# `vllm` backend. Run it once ON the worker host, as the user the worker runs
# as, BEFORE `python main.py`.
#
# Why: the model card names one vLLM nightly (commit a2bcb565), which is not on
# PyPI. This installs that exact wheel into the venv path the worker derives
# from the workload's vllm_version, so the worker finds it and skips its own
# pip install.
set -euo pipefail

VLLM_VERSION="0.33.0rc1.dev806+ga2bcb5657"
COMMIT="a2bcb5657a881a002e79d0adab3c6b5e39436121"
RUNTIME_DIR="${INFERENCEKEY_RUNTIME_DIR:-/opt/inferencekey}"
# Install key of {backend: vllm, version: VLLM_VERSION} on a CUDA host. Change
# it only together with VLLM_VERSION.
VENV="$RUNTIME_DIR/venvs/vllm-eae8fd15aeccd10f"
WHEEL="vllm-${VLLM_VERSION}-cp38-abi3-manylinux_2_28_x86_64.whl"
PYTHON="${PYTHON:-python3.12}"

command -v "$PYTHON" >/dev/null || { echo "$PYTHON is required (set PYTHON=...)" >&2; exit 1; }
mkdir -p "$RUNTIME_DIR/venvs"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
[ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV"
"$VENV/bin/pip" install -q uv
curl -fsSL -o "$TMP/$WHEEL" "https://wheels.vllm.ai/$COMMIT/${WHEEL//+/%2B}"
"$VENV/bin/uv" pip install --python "$VENV/bin/python" "$TMP/$WHEEL" "transformers==5.22.1" ninja bitsandbytes \
  --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
ln -sf "$VENV/bin/ninja" /usr/local/bin/ninja 2>/dev/null || true   # vLLM JIT-builds a few kernels
"$VENV/bin/python" -c "import vllm, torch; assert vllm.__version__ == '$VLLM_VERSION', vllm.__version__; \
print('ready: vllm', vllm.__version__, 'torch', torch.__version__)"
echo "venv: $VENV"
