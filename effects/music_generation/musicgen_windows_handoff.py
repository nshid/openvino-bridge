"""Launch one persistent Windows DirectML MusicGen worker from WSL."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def _converted(path: str, flag: str) -> str:
    result = subprocess.run(["wslpath", flag, path], check=True,
                            capture_output=True, text=True, timeout=15)
    return result.stdout.strip()


def run_windows_handoff(args, gpu: dict, max_hours: float) -> None:
    python = Path(gpu["windows_python_wsl"])
    model = gpu["windows_model_root"]
    decoder = gpu["windows_decoder_onnx"]
    if not python.is_file() or not Path(_converted(model, "-u"), "t5.xml").is_file():
        raise FileNotFoundError("Windows MusicGen Python or model is unavailable from WSL")
    if not Path(_converted(decoder, "-u")).is_file():
        raise FileNotFoundError("Windows DirectML decoder ONNX model is unavailable from WSL")
    worker = Path(__file__).with_name("musicgen_mono_worker.py")
    command = [str(python), _converted(str(worker.resolve()), "-w"),
               "--model-root", model, "--decoder-backend", "directml",
               "--decoder-onnx", decoder, "--device-id", str(gpu.get("device_id", 0)),
               "--channels", "2", "--tokens", str(args.tokens),
               "--seed", str(args.seed), "--guidance", str(args.guidance),
               "--top-k", str(args.top_k), "--threads", str(args.threads or 2),
               "--max-hours", str(max_hours), "--prompt", args.prompt,
               "--output", _converted(str(args.output.resolve()), "-w"),
               "--owner-stdin"]
    if args.prevent_sleep_during_job == "off":
        command.append("--no-prevent-system-sleep")
    print("stage=musicgen-wsl-directml-launch "
          f"distro={os.environ.get('WSL_DISTRO_NAME', 'unknown')} "
          f"python={python} model={model} decoder={decoder}", flush=True)
    child = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        code = child.wait(timeout=max_hours * 3600)
        if code:
            raise subprocess.CalledProcessError(code, command)
    finally:
        if child.stdin:
            child.stdin.close()
        if child.poll() is None:
            child.kill()
            child.wait(timeout=30)
    if not args.output.is_file():
        raise RuntimeError("Windows DirectML MusicGen worker produced no WAV")
    print("stage=musicgen-wsl-directml-complete", flush=True)
