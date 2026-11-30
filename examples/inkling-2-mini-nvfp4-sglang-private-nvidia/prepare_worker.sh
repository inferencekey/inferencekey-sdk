#!/usr/bin/env bash
# Prepare an InferenceKey worker to serve Inkling 2 Mini with the sglang backend.
#
# Inkling 2 support (sgl-project/sglang#51926) is merged in sglang main but is
# not in a PyPI release yet, so the worker cannot `pip install sglang` for it.
# This script builds sglang from the merge commit into the venv the worker
# derives for this workload (backend sglang, sglang_version below), so the
# worker finds it installed and skips its own install.
#
# Run it ON the worker host (or inside the worker container), once:
#   bash prepare_worker.sh
# Optional: SGLANG_WHEEL=/path/to/sglang-*.whl to install a wheel you already
# built from the same commit (skips the Rust build, about 10 minutes).
#
# Needs: python3 (3.11 or newer), curl, a C compiler. Installs uv, rustup
# (minimal profile) and cmake if they are missing.
set -euo pipefail

SGLANG_COMMIT=48177212585eeaabca4db7e434c00a9c8a7ae604   # merge of sgl-project/sglang#51926
SGLANG_VERSION=0.5.24.dev2310+g481772125                       # what that commit reports; main.py pins it
VENV_NAME=sglang-3ddd690fd39e0e89                                 # sglang-<key of backend + version>, as the worker computes it
RUNTIME_DIR=${INFERENCEKEY_RUNTIME_DIR:-/opt/inferencekey}
PYTHON=${PYTHON:-python3}

VENV="$RUNTIME_DIR/venvs/$VENV_NAME"
echo "venv: $VENV"
mkdir -p "$RUNTIME_DIR/venvs"
[ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV"
"$VENV/bin/python" -m pip -q install -U pip uv

if [ -n "${SGLANG_WHEEL:-}" ]; then
  "$VENV/bin/uv" pip install --python "$VENV/bin/python" "$SGLANG_WHEEL" --prerelease=allow
else
  # sglang builds PyO3 extensions with cargo; one of them needs cmake.
  if ! command -v cargo >/dev/null 2>&1; then
    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    # shellcheck disable=SC1091
    . "$HOME/.cargo/env"
  fi
  command -v cmake >/dev/null 2>&1 || "$VENV/bin/python" -m pip -q install cmake
  export PATH="$VENV/bin:$PATH"
  "$VENV/bin/uv" pip install --python "$VENV/bin/python" --prerelease=allow \
    "sglang @ git+https://github.com/sgl-project/sglang.git@${SGLANG_COMMIT}#subdirectory=python"
fi

"$VENV/bin/python" - <<PY
import sglang, torch
import sglang.srt.models.inkling2 as m
print("sglang", sglang.__version__, "torch", torch.__version__, "cuda", torch.version.cuda)
assert sglang.__version__ == "${SGLANG_VERSION}", f"expected ${SGLANG_VERSION}, got {sglang.__version__}"
print("Inkling 2 model classes:", [c.__name__ for c in m.EntryClass])
PY
echo "ready: the worker will use $VENV for the Inkling 2 Mini workload"
