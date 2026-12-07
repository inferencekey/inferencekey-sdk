#!/usr/bin/env bash
# Prepare an InferenceKey worker to serve Unlimited-SVG with the vllm backend.
#
# The model card's vLLM recipe pins vLLM 0.33.0 with torch 2.14.0 and cuDNN
# 9.24, and changes one file of vLLM: the DeepSeek-OCR image processor must
# read the whole image as one 2048 x 2048 global view, without tiling
# (BASE_SIZE = 2048, IMAGE_SIZE = 2048, CROP_MODE = False). Stock vLLM reads
# 1024 + 640 tiles and the SVGs come out wrong. This script follows that recipe
# (https://huggingface.co/baidu/Unlimited-SVG#vllm) inside the venv the worker
# derives for this workload (backend vllm, vllm_version 0.33.0). The worker
# then finds vLLM 0.33.0 importable and skips its own install.
#
# Run it ON the worker host (or inside the worker container), once, as root:
#   bash prepare_worker.sh
#
# Needs: Linux x86_64, Python 3.12, an NVIDIA driver for CUDA 13.
set -euo pipefail

VENV_NAME=vllm-1d30aa76631d8b75   # vllm-<key of backend vllm + vllm_version 0.33.0>, as the worker computes it
RUNTIME_DIR=${INFERENCEKEY_RUNTIME_DIR:-/opt/inferencekey}
PYTHON=${PYTHON:-python3.12}
VENV="$RUNTIME_DIR/venvs/$VENV_NAME"
echo "venv: $VENV"

mkdir -p "$RUNTIME_DIR/venvs"
[ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV"   # a pip venv: the worker uses its pip
"$VENV/bin/python" -m pip install -q --index-url https://pypi.org/simple uv==0.12.0
"$VENV/bin/python" -m uv --no-config pip install --python "$VENV/bin/python" \
  vllm==0.33.0 torch==2.14.0 nvidia-cudnn-cu13==9.24.0.43 openai==3.60.0 pillow==13.0.0 ninja requests

# The card's processor setting: 2048 x 2048 global view, no tiling.
"$VENV/bin/python" - <<'PY'
import re
import sysconfig
from pathlib import Path

path = Path(sysconfig.get_path("purelib")) / "vllm/transformers_utils/processors/deepseek_ocr.py"
source = path.read_text()
for name, value in {"BASE_SIZE": 2048, "IMAGE_SIZE": 2048, "CROP_MODE": False}.items():
    source, count = re.subn(rf"^{name} = .+$", f"{name} = {value}", source, flags=re.M)
    if count != 1:
        raise RuntimeError(f"Cannot configure {name}")
temporary = path.with_suffix(".py.tmp")
temporary.write_text(source)
temporary.replace(path)
print("patched", path)
PY

# The card puts the venv's cuDNN on LD_LIBRARY_PATH; the worker does not pass
# LD_LIBRARY_PATH to vLLM, so register the directory with ldconfig instead.
cudnn=$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/cudnn/lib")')
echo "$cudnn" > /etc/ld.so.conf.d/zz-unlimited-svg-cudnn.conf
ldconfig

"$VENV/bin/python" - <<'PY'
import torch, vllm
assert vllm.__version__ == "0.33.0", vllm.__version__
assert torch.cuda.is_available(), "no CUDA device visible"
print("vllm", vllm.__version__, "torch", torch.__version__, "cudnn", torch.backends.cudnn.version())
PY
echo "ready: the worker will use $VENV for the Unlimited-SVG workload"
