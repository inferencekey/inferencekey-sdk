#!/usr/bin/env bash
# Prepare an InferenceKey worker to serve WeMM-Video with the vllm backend.
#
# WeMM-Video needs the authors' patched vLLM 0.18.0 (new model classes, audio
# and video loaders). Stock `pip install vllm==0.18.0` does not have them, so
# this script follows the authors' manual install and patch recipe
# (https://github.com/Tencent/WeMM-Video/blob/main/patch/README.md) inside the
# venv the worker derives for this workload (backend vllm, vllm_version 0.18.0).
# The worker then finds vLLM 0.18.0 importable and skips its own install.
#
# Run it ON the worker host (or inside the worker container), once, as root:
#   bash prepare_worker.sh
#
# Needs: Linux x86_64, Python 3.12, git, an NVIDIA driver for CUDA 12.9 or newer.
# Installs ffmpeg with apt if it is missing. About 80 s on a fast network.
set -euo pipefail

WEMM_COMMIT=c076ad2b6b58d5233e5d103f5b0d504755898d1c   # Tencent/WeMM-Video main, 2026-12-03
VENV_NAME=vllm-e5f801aef551b9a9                         # vllm-<key of backend + vllm_version 0.18.0>, as the worker computes it
RUNTIME_DIR=${INFERENCEKEY_RUNTIME_DIR:-/opt/inferencekey}
PYTHON=${PYTHON:-python3.12}

VENV="$RUNTIME_DIR/venvs/$VENV_NAME"
SRC=${WEMM_SRC:-/tmp/WeMM-Video}
echo "venv: $VENV"

if ! command -v ffmpeg >/dev/null 2>&1; then
  DEBIAN_FRONTEND=noninteractive apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg
fi

rm -rf "$SRC"
git clone -q https://github.com/Tencent/WeMM-Video.git "$SRC"
git -C "$SRC" checkout -q "$WEMM_COMMIT"

mkdir -p "$RUNTIME_DIR/venvs"
[ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV"   # a pip venv: the worker uses its pip
"$VENV/bin/python" -m pip install -q --index-url https://pypi.org/simple uv==0.12.0

profile="$SRC/patch/vllm/0.18.0"
"$VENV/bin/python" -m uv --no-config pip install --python "$VENV/bin/python" \
  --default-index https://pypi.org/simple --index https://download.pytorch.org/whl/cu129 \
  --index-strategy unsafe-best-match --prerelease allow \
  --overrides "$profile/overrides.txt" -r "$profile/requirements.txt" -r "$SRC/patch/media.txt" \
  nvidia-npp-cu12==12.4.1.87 ninja bitsandbytes

(cd "$SRC" && "$VENV/bin/python" patch/apply.py vllm 0.18.0 --dry-run && "$VENV/bin/python" patch/apply.py vllm 0.18.0)

# TorchCodec needs CUDA 12 NPP on the linker path; the worker does not pass
# LD_LIBRARY_PATH to vLLM, so register the directory with ldconfig.
npp_lib=$("$VENV/bin/python" -c 'from importlib.metadata import distribution; print(distribution("nvidia-npp-cu12").locate_file("nvidia/npp/lib"))')
echo "$npp_lib" > /etc/ld.so.conf.d/zz-wemm-npp.conf
ldconfig

"$VENV/bin/python" - <<'PY'
import torch, transformers, vllm
from torchcodec.decoders import AudioDecoder, VideoDecoder  # noqa: F401
import vllm.model_executor.models.wemm_omni  # noqa: F401  (the patch overlay)
assert vllm.__version__ == "0.18.0", vllm.__version__
print("vllm", vllm.__version__, "torch", torch.__version__, "transformers", transformers.__version__,
      "cuda", torch.cuda.is_available())
PY
echo "ready: the worker will use $VENV for the WeMM-Video workload"
