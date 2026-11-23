"""Fetch the pinned WeSpeaker ONNX model into the private runtime directory."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen


MODEL_URL = ("https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34/"
             "resolve/main/voxceleb_resnet34.onnx")
MODEL_SHA256 = "9fea6516d7ad6bf0a76c7689f5a49b65d330fad6dde96c91bb4435ffbfe056a1"


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def ensure_model(target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        if digest(target) != MODEL_SHA256:
            raise ValueError(f"Existing WeSpeaker model hash mismatch: {target}")
        print(f"WeSpeaker model verified: {target}")
        return
    descriptor, temporary = tempfile.mkstemp(prefix="wespeaker-", suffix=".download",
                                             dir=target.parent)
    try:
        with os.fdopen(descriptor, "wb") as output, urlopen(MODEL_URL, timeout=60) as response:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                output.write(chunk)
        if digest(Path(temporary)) != MODEL_SHA256:
            raise ValueError("Downloaded WeSpeaker model failed SHA-256 verification")
        os.replace(temporary, target)
        print(f"WeSpeaker model ready: {target}")
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("target", type=Path)
    ensure_model(parser.parse_args().target)
