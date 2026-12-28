#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Install the tested CPU noise effect into the current macOS Audacity 4 profile."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--extension-root", type=Path, default=Path.home() /
                        "Library/Application Support/Audacity/Audacity4/extensions")
    parser.add_argument("--runtime-root", type=Path, default=Path.home() /
                        "Library/Application Support/OpenVINO-Bridge")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    payload = args.payload.resolve(strict=True)
    native = args.native.resolve(strict=True)
    # A venv's python is often a symlink. Resolving it escapes the venv.
    python = args.python.expanduser().absolute()
    if not python.is_file():
        raise FileNotFoundError(python)
    models = args.models.resolve(strict=True)
    if not (models / "deepfilternet3/enc.xml").is_file():
        raise FileNotFoundError("DeepFilterNet3 model is missing; fetch noise-df3 first")
    subprocess.run([str(python), "-c", "import openvino, numpy, torch, torchaudio; "
                    "assert 'CPU' in openvino.Core().available_devices"], check=True)
    files = ["ov_bridge.py", "awake_clock.py", "effects/audio_sr/audio_sr_eta_history.py",
             "job_expiry.py", "job_sleep_guard.py", "openvino_effect_assets.py",
             "wsl_windows_offload.py", "wsl_windows_job_host.py",
             "effects/noise_suppression/deepfilternet3_worker.py",
             "effects/noise_suppression/denseunet_noise_probe.py"]
    for relative in files + ["audacity4-native/manifest_noise.json",
                             "audacity4-native/effects/noise_suppression.js"]:
        if not (payload / relative).is_file():
            raise FileNotFoundError(payload / relative)
    if args.check_only:
        print("Mac noise setup prerequisites: OK")
        return
    root = args.extension_root.expanduser()
    root.mkdir(parents=True, exist_ok=True)
    target = root / "openvino-bridge-noise-suppression"
    runtime = args.runtime_root.expanduser()
    (runtime / "work/audacity4-jobs").mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".openvino-bridge-noise-stage-", dir=root))
    try:
        for relative in files:
            source = payload / relative
            destination = stage / source.name
            shutil.copy2(source, destination)
        (stage / "effects").mkdir()
        shutil.copy2(payload / "audacity4-native/manifest_noise.json", stage / "manifest.json")
        shutil.copy2(payload / "audacity4-native/effects/noise_suppression.js", stage / "effects/noise_suppression.js")
        for arch in ("arm64", "x86_64"):
            library = stage / "platform/macos" / arch / "openvino_bridge_native.dylib"
            library.parent.mkdir(parents=True)
            shutil.copy2(native, library)
        shutil.copy2(native, stage / "openvino_bridge_native.dylib")
        config = {
            "model_root": str(models),
            "noise_suppression": {
                "openvino_python": str(python), "device": "CPU",
                "available_devices": ["CPU"],
                "available_models": ["deepfilternet3"],
                "job_root": str(runtime / "work/audacity4-jobs"),
                "prevent_sleep_during_job": True,
                "max_job_duration_hours": 12,
            },
        }
        (stage / "bridge_config.json").write_text(json.dumps(config, indent=2) + "\n")
        if target.exists():
            backup_root = runtime / "extension-backups"
            backup_root.mkdir(parents=True, exist_ok=True)
            backup = Path(tempfile.mkdtemp(prefix="openvino-bridge-noise-previous-", dir=backup_root))
            backup.rmdir()
            target.rename(backup)
            try:
                stage.rename(target)
            except BaseException:
                backup.rename(target)
                raise
        else:
            stage.rename(target)
        print("Installed macOS CPU noise suppression:", target)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


if __name__ == "__main__":
    main()
