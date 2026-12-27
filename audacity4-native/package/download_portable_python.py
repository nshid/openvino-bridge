"""Fetch the portable Windows CPython archive used by the bridge installer."""

from __future__ import annotations

import hashlib
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "release" / "tooling" / "cpython-3.12.16-windows-portable.tar.gz"
URL = (
    "https://github.com/astral-sh/python-build-standalone/releases/download/"
    "20261026/cpython-3.12.16%2B20261026-x86_64-pc-windows-msvc-"
    "install_only_stripped.tar.gz"
)
SHA256 = "1f2ab53880fc67ea323398c6388e05af28addc99a8e389209f08a51fdff4b149"

TARGET.parent.mkdir(parents=True, exist_ok=True)
if not TARGET.is_file() or hashlib.sha256(TARGET.read_bytes()).hexdigest() != SHA256:
    pending = TARGET.with_suffix(".download")
    try:
        urllib.request.urlretrieve(URL, pending)
        actual = hashlib.sha256(pending.read_bytes()).hexdigest()
        if actual != SHA256:
            raise ValueError(f"Portable Python SHA-256 mismatch: {actual}")
        pending.replace(TARGET)
    finally:
        pending.unlink(missing_ok=True)
print(TARGET, TARGET.stat().st_size, SHA256)
