"""Run a bounded Windows DirectML MusicGen decoder trial from WSL.

The Windows Python process stays alive for the whole generation. This probe
uses the Windows Audacity MusicGen configuration and an explicitly supplied
validated ONNX decoder. It does not enable a GPU menu choice in Audacity.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from job_sleep_guard import _is_wsl


CONFIG_COMMAND = r"""
$p = Join-Path $env:LOCALAPPDATA 'Audacity\Audacity4\extensions\openvino-bridge-music-generation\bridge_config.json'
if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { throw 'Windows MusicGen is not installed' }
Get-Content -LiteralPath $p -Raw
"""


def windows_path(path: Path) -> str:
    result = subprocess.run(["wslpath", "-w", str(path.resolve())], check=True,
                            capture_output=True, text=True, timeout=15)
    return result.stdout.strip()


def linux_path(path: str) -> Path:
    result = subprocess.run(["wslpath", "-u", path], check=True,
                            capture_output=True, text=True, timeout=15)
    return Path(result.stdout.strip())


def run(args: argparse.Namespace) -> None:
    if not _is_wsl():
        raise RuntimeError("This DirectML handoff probe must run inside WSL")
    if args.resume_first_segment:
        if args.seconds != 21 or not args.resume_first_segment.is_file():
            raise ValueError("Continuation probe requires a 20-second segment and --seconds 21")
    elif not 1 <= args.seconds <= 5:
        raise ValueError("Bounded WSL probe duration must be 1–5 seconds")
    if not args.decoder_onnx.is_file():
        raise FileNotFoundError(args.decoder_onnx)
    if not args.output.parent.is_dir():
        raise FileNotFoundError(args.output.parent)
    config_result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", CONFIG_COMMAND],
        check=True, capture_output=True, text=True, timeout=45)
    config = json.loads(config_result.stdout.lstrip("\ufeff"))["music_generation"]
    python = linux_path(config["python"])
    if not python.is_file():
        raise FileNotFoundError(f"Windows MusicGen Python is missing: {python}")
    model_root = linux_path(config["model_root"])
    if not (model_root / "stereo" / "musicgen_decoder_static_int8.xml").is_file():
        raise FileNotFoundError("Windows stereo INT8 decoder model is missing")
    command = [str(python),
               windows_path(ROOT / "effects/music_generation/musicgen_mono_worker.py"),
               "--model-root", config["model_root"],
               "--decoder-backend", "directml",
               "--decoder-onnx", windows_path(args.decoder_onnx),
               "--device-id", str(args.device_id),
               "--channels", "2", "--tokens", str(args.seconds * 50),
               "--seed", str(args.seed), "--guidance", str(args.guidance),
               "--top-k", str(args.top_k), "--threads", "2",
               "--max-hours", str(args.max_hours),
               "--prompt", args.prompt, "--output", windows_path(args.output)]
    if args.resume_first_segment:
        command.extend(("--resume-first-segment", windows_path(args.resume_first_segment)))
    print(f"stage=wsl-directml-launch distro={Path('/proc/sys/kernel/osrelease').read_text().strip()} "
          f"python={python} seconds={args.seconds}", flush=True)
    # The Windows worker itself owns the power request. The WSL parent only
    # imposes the deadline and waits, so ending the parent cannot leave a
    # short-lived Linux power holder as the sole protection for a Windows job.
    subprocess.run(command, check=True, timeout=args.max_hours * 3600)
    if not args.output.is_file():
        raise RuntimeError("Windows DirectML worker exited without a WAV")
    print(f"stage=wsl-directml-complete output={args.output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoder-onnx", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=1)
    parser.add_argument("--resume-first-segment", type=Path,
                        help="Validated 20-second stereo WAV for a bounded continuation probe")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--prompt", default="Warm piano with a steady gentle drum groove")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--guidance", type=float, default=3)
    parser.add_argument("--top-k", type=int, default=250)
    parser.add_argument("--max-hours", type=float, default=1)
    args = parser.parse_args()
    if not 0 < args.max_hours <= 12:
        parser.error("--max-hours must be in (0, 12]")
    run(args)


if __name__ == "__main__":
    main()
