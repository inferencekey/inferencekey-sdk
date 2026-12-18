"""Package backend.py and publish it to your tenant as a custom backend.

Run once (and again whenever you change backend.py: bump VERSION first).

    python publish.py                    # slug haru-122b-nvfp4-full-duplex (vLLM-Omni, 96 GB Blackwell)
    python publish.py --variant gguf     # slug haru-122b-gguf-full-duplex (llama.cpp, 24 GB GPU + RAM)

Reads INFERENCEKEY_BASE_URL, INFERENCEKEY_TENANT_ID and INFERENCEKEY_USER_TOKEN
(a dashboard session token: the upload is a tenant-level action, so it is
authenticated as a user, not with the project's ik_sdk_ token). You can also
skip this script and drag the .tar.gz into Dashboard -> Custom backends.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

from inferencekey import publish_custom_backend
from inferencekey.backend import package_backend

HERE = Path(__file__).resolve().parent
VERSION = "0.1.0"
VARIANTS = {
    # variant: (backend slug, entrypoint, description, source files, requirements file)
    "default": (
        "haru-122b-nvfp4-full-duplex",
        "backend:Haru122BDuplexBackend",
        "Haru-122B-A10B-Preview NVFP4 (Apache-2.0): full-duplex spoken dialogue on one 96 GB Blackwell GPU",
        ["backend.py"],
        "requirements.txt",
    ),
    "gguf": (
        "haru-122b-gguf-full-duplex",
        "backend_gguf:Haru122BGgufBackend",
        "Haru-122B-A10B-Preview GGUF (Apache-2.0): full-duplex speech on a 24 GB GPU, experts in RAM",
        ["backend.py", "backend_gguf.py"],
        "requirements-gguf.txt",
    ),
}


def _load_dotenv() -> None:
    env = HERE / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def main() -> int:
    _load_dotenv()
    variant = sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--variant" else "default"
    slug, entrypoint, description, files, requirements = VARIANTS[variant]
    src = Path(tempfile.mkdtemp(prefix="haru122b-"))
    for name in files:  # only the backend sources, never .env or outputs
        shutil.copy2(HERE / name, src / name)
    pkg = package_backend(
        src=str(src if len(files) > 1 else src / files[0]),
        entrypoint=entrypoint,
        requirements=str(HERE / requirements),
        name=slug,
        slug=slug,
        version=VERSION,
        task_type="text2audio",
        requires_python=">=3.10,<3.14",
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
