"""Build a portable Linux x86_64 Audacity 4 bridge bundle from a staged tree."""

from __future__ import annotations

import argparse
import io
import os
import tarfile
from pathlib import Path


VERSION = os.environ.get("OPENVINO_BRIDGE_PACKAGE_VERSION", "1.0.0")
README = """OpenVINO Bridge for Audacity 4 (Linux x86_64 portable bundle)

Extract the archive, then run as the Audacity user:

    bash openvino-bridge/audacity4-native/setup_package_linux.sh

For unattended setup, pass --audacity-exe, --effects, and model options.
Run the script with --help for the complete option list. Supply existing model
roots or fetch models first with audacity4-native/fetch_models.py. Setup creates
the Python inference environments. Audacity 4 program files are not modified;
extensions go into the user's Audacity profile.
"""


def build(stage: Path, output: Path) -> None:
    stage = stage.resolve(strict=True)
    native = stage / "audacity4-native/build/linux/x86_64/openvino_bridge_native.so"
    setup = stage / "audacity4-native/setup_package_linux.sh"
    if not native.is_file() or not setup.is_file():
        raise FileNotFoundError("staged Linux native library or setup is missing")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz", format=tarfile.PAX_FORMAT) as archive:
        for path in sorted(stage.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"portable stage contains a symlink: {path.relative_to(stage)}")
            if not (path.is_file() or path.is_dir()):
                raise ValueError(f"portable stage contains an unsupported entry: {path}")
            relative = path.relative_to(stage)
            info = archive.gettarinfo(str(path), arcname=str(Path("openvino-bridge") / relative))
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 0
            if path.is_file():
                with path.open("rb") as stream:
                    archive.addfile(info, stream)
            else:
                archive.addfile(info)
        data = README.encode("utf-8")
        info = tarfile.TarInfo("openvino-bridge/INSTALL-PORTABLE.txt")
        info.size = len(data)
        info.mode = 0o644
        info.mtime = 0
        archive.addfile(info, io.BytesIO(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.stage, args.output)
    print(args.output)
