"""Find a working Windows DirectML music worker from inside WSL.

Print a JSON object with Linux paths for the Windows Python and ONNX model.
The probe does not load the large model or install an extension.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


CONFIG_SCRIPT = r"""
$p = Join-Path $env:LOCALAPPDATA 'Audacity\Audacity4\extensions\openvino-bridge-music-separation\bridge_config.json'
if (Test-Path -LiteralPath $p -PathType Leaf) {
    Get-Content -LiteralPath $p -Raw
}
"""


def converted(path: str, flag: str) -> str:
    result = subprocess.run(["wslpath", flag, path], text=True,
                            capture_output=True, check=True, timeout=15)
    return result.stdout.strip()


def probe(runtime_dir: Path) -> dict[str, str]:
    if not (os.environ.get("WSL_DISTRO_NAME") or
            "microsoft" in Path("/proc/sys/kernel/osrelease").read_text().lower()):
        raise RuntimeError("Windows DirectML interop requires WSL")
    result = subprocess.run(["powershell.exe", "-NoProfile", "-Command", CONFIG_SCRIPT],
                            text=True, capture_output=True, timeout=30, check=True)
    if not result.stdout.strip():
        raise RuntimeError("Windows Audacity 4 music extension is not installed")
    config = json.loads(result.stdout.lstrip("\ufeff"))["music_separation"]
    windows_python = config.get("onnx_python_dml")
    windows_model = config.get("onnx_model_dml")
    if not windows_python or not windows_model:
        raise RuntimeError("Windows music extension has no DirectML route")
    python = Path(converted(windows_python, "-u"))
    model = Path(converted(windows_model, "-u"))
    if not python.is_file() or not model.is_file():
        raise RuntimeError("Windows DirectML Python or ONNX model is inaccessible from WSL")
    result = subprocess.run(
        [str(python), "-c", "import onnxruntime as ort; "
         "assert 'DmlExecutionProvider' in ort.get_available_providers()"],
        capture_output=True, text=True, timeout=45,
    )
    if result.returncode:
        raise RuntimeError("Windows Python cannot load ONNX Runtime DirectML: " +
                           (result.stderr or result.stdout).strip()[:400])
    runtime_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="music-dml-probe-", dir=runtime_dir) as temp:
        marker = Path(temp) / "readable.txt"
        marker.write_text("WSL_DML_OK", encoding="ascii")
        windows_marker = converted(str(marker), "-w")
        result = subprocess.run(
            [str(python), "-c", "import pathlib,sys; "
             "assert pathlib.Path(sys.argv[1]).read_text() == 'WSL_DML_OK'",
             windows_marker], capture_output=True, text=True, timeout=30,
        )
        if result.returncode:
            raise RuntimeError("Windows Python cannot read a WSL job file: " +
                               (result.stderr or result.stdout).strip()[:400])
        script = Path(temp) / "serve_probe.py"
        script.write_text("import pathlib,sys\n"
                          "value = sys.stdin.readline().strip()\n"
                          "pathlib.Path(sys.argv[1]).write_text(value)\n"
                          "print(value, flush=True)\n",
                          encoding="ascii")
        windows_output = converted(str(Path(temp)), "-w") + "\\writable.txt"
        result = subprocess.run([str(python), converted(str(script), "-w"), windows_output],
                                input="WSL_DML_OK\n", capture_output=True,
                                text=True, timeout=30)
        written = Path(temp) / "writable.txt"
        if (result.returncode or result.stdout.strip() != "WSL_DML_OK" or
                not written.is_file() or written.read_text() != "WSL_DML_OK"):
            raise RuntimeError("Windows Python cannot run a WSL script with pipes and output: " +
                               (result.stderr or result.stdout).strip()[:400])
    return {"onnx_python_dml": str(python), "onnx_model_dml": str(model),
            "wsl_directml": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(probe(args.runtime_dir)))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, RuntimeError) as exc:
        print("WSL DirectML unavailable: " + str(exc), file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
