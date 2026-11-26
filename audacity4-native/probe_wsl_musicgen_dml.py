"""Discover the installed Windows MusicGen DirectML route from WSL."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


CONFIG = r"""
$p = Join-Path $env:LOCALAPPDATA 'Audacity\Audacity4\extensions\openvino-bridge-music-generation\bridge_config.json'
if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { throw 'Windows MusicGen is not installed' }
Get-Content -LiteralPath $p -Raw
"""


def linux_path(windows: str) -> Path:
    result = subprocess.run(["wslpath", "-u", windows], check=True,
                            capture_output=True, text=True, timeout=15)
    return Path(result.stdout.strip())


def probe() -> dict:
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", CONFIG],
        check=True, capture_output=True, text=True, timeout=45)
    config = json.loads(result.stdout.lstrip("\ufeff"))["music_generation"]
    gpu = config.get("gpu", {})
    if config.get("gpu_stereo_available") is not True or not gpu.get("decoder_onnx"):
        raise RuntimeError("The Windows MusicGen stereo GPU route is not installed")
    python = linux_path(config["python"])
    model = linux_path(config["model_root"])
    decoder = linux_path(gpu["decoder_onnx"])
    if (not python.is_file() or not (model / "t5.xml").is_file()
            or not decoder.is_file() or not Path(str(decoder) + ".data").is_file()):
        raise FileNotFoundError("Windows MusicGen GPU runtime or model is inaccessible from WSL")
    check = subprocess.run(
        [str(python), "-c", "import openvino, onnxruntime as ort; "
         "assert 'DmlExecutionProvider' in ort.get_available_providers()"],
        capture_output=True, text=True, timeout=45)
    if check.returncode:
        raise RuntimeError("Windows Python cannot load the MusicGen DirectML runtime: "
                           + (check.stderr or check.stdout)[-500:])
    return {"windows_python_wsl": str(python),
            "windows_model_root": config["model_root"],
            "windows_decoder_onnx": gpu["decoder_onnx"],
            "device_id": int(gpu.get("device_id", 0))}


if __name__ == "__main__":
    try:
        print(json.dumps(probe()))
    except (OSError, KeyError, ValueError, RuntimeError,
            subprocess.SubprocessError) as error:
        print(f"WSL MusicGen AMD GPU unavailable: {error}", file=sys.stderr)
        raise SystemExit(2) from error
