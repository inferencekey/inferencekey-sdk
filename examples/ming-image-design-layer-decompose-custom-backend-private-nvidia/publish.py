"""Package backend.py and publish it to your tenant as a custom backend.

    python publish.py            # the authors' code in BF16, one 80 GB card
    python publish.py --small    # quantized files on ComfyUI, small cards

Run once per backend (and again whenever you change backend.py: bump VERSION
first). Reads INFERENCEKEY_BASE_URL, INFERENCEKEY_TENANT_ID and
INFERENCEKEY_USER_TOKEN (a dashboard session token: the upload is a
tenant-level action, so it is authenticated as a user, not with the project's
ik_sdk_ token). You can also skip this script and drag the .tar.gz into
Dashboard -> Custom backends.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from inferencekey import publish_custom_backend
from inferencekey.backend import package_backend

HERE = Path(__file__).resolve().parent
VERSION = "0.1.0"
#: slug, class in backend.py, requirements file, Python, description
FULL = ("ming-image-layer", "MingLayerBackend", "requirements.txt", ">=3.11,<3.12",
        "Ming-Image-0.2-Design-Layer (inclusionAI, MIT) in BF16: a flat picture in, transparent RGBA layers out")
SMALL = ("ming-image-layer-small", "MingLayerSmallBackend", "requirements-small.txt", ">=3.12,<3.13",
         "Ming-Image-0.2-Design-Layer, quantized files on ComfyUI: a flat picture in, transparent RGBA layers out")


def main() -> int:
    slug, cls, requirements, python, description = SMALL if "--small" in sys.argv[1:] else FULL
    pkg = package_backend(
        src=str(HERE / "backend.py"),
        entrypoint=f"backend:{cls}",
        requirements=str(HERE / requirements),
        name=slug,
        slug=slug,
        version=VERSION,
        task_type="text2image",
        requires_python=python,
        description=description,
        out_dir=str(HERE / "dist"),
    )
    print(f"packaged {pkg.path} ({pkg.size_bytes} bytes, sha256 {pkg.sha256[:12]})")

    tenant_id = os.environ.get("INFERENCEKEY_TENANT_ID")
    token = os.environ.get("INFERENCEKEY_USER_TOKEN")
    if not tenant_id or not token:
        print(
            "INFERENCEKEY_TENANT_ID / INFERENCEKEY_USER_TOKEN not set: upload the "
            "package from Dashboard -> Custom backends instead.",
            file=sys.stderr,
        )
        return 0

    result = publish_custom_backend(tenant_id=tenant_id, package_path=str(pkg.path), token=token)
    print(f"published custom backend slug={result.get('slug')} id={result.get('id')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
