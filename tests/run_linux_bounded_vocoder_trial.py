"""Isolated CPU/WSL DirectML vocoder tile check; never installs an Audacity effect.

The synthetic mel checks model loading, GPU execution, memory guards, and
numerical agreement. It is not an audio quality or full-pipeline test.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "effects/audio_sr/audio_sr_hybrid_vocoder_probe.py"


def fixture(folder: Path, frames: int) -> None:
    bands = np.linspace(-7.0, -4.0, 256, dtype=np.float32)
    phase = np.arange(frames, dtype=np.float32)[:, None]
    lowpass = bands[None, :] + 0.15 * np.sin(phase * 0.31)
    decoded = lowpass[None, :, :] + 0.08 * np.cos(phase[None, :, :] * 0.43)
    np.savez_compressed(folder / "prepared.npz", lowpass_mel=lowpass.astype(np.float32))
    np.savez_compressed(folder / "decoded.npz", decoded=decoded.astype(np.float32))


def arm(folder: Path, checkpoint: Path, frames: int, backend: str,
        timeout: float) -> dict:
    output = folder / f"{backend}.npz"
    command = [
        sys.executable, str(WORKER), "--checkpoint", str(checkpoint),
        "--work-dir", str(folder), "--backend", backend,
        "--frames", str(frames), "--output-npz", str(output),
        "--threads", "2", "--timeout-seconds", str(timeout),
        "--min-free-gib", "3", "--min-running-free-gib", "2.5",
        "--heartbeat-seconds", "5",
    ]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join((
        str(ROOT), str(ROOT / "effects/audio_sr"),
        environment.get("PYTHONPATH", "")))
    started = time.monotonic()
    with (folder / f"{backend}.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                env=environment, check=False,
                                timeout=timeout + 20)
    return {"exit_code": result.returncode,
            "wall_seconds": round(time.monotonic() - started, 3),
            "log": str(folder / f"{backend}.log"),
            "output": str(output) if output.is_file() else None}


def reuse_arm(folder: Path, checkpoint: Path, timeout: float) -> dict:
    inputs = folder / "inputs"
    inputs.mkdir()
    fixture(inputs, 256)
    tiles = folder / "tiles"
    tiles.mkdir()
    command = [
        sys.executable, str(WORKER), "--checkpoint", str(checkpoint),
        "--work-dir", str(inputs), "--backend", "directml",
        "--frames", "256", "--tile-count", "128", "--tile-context", "64",
        "--tile-starts", "0", "128", "--tile-output-dir", str(tiles),
        "--threads", "2", "--timeout-seconds", str(timeout),
        "--min-free-gib", "3", "--min-running-free-gib", "2.5",
        "--heartbeat-seconds", "5",
    ]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join((
        str(ROOT), str(ROOT / "effects/audio_sr"),
        environment.get("PYTHONPATH", "")))
    started = time.monotonic()
    log_path = folder / "directml_reuse.log"
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                env=environment, check=False, timeout=timeout + 20)
    outputs = sorted(tiles.glob("vocoder_tile_*.npz"))
    return {"exit_code": result.returncode,
            "wall_seconds": round(time.monotonic() - started, 3),
            "log": str(log_path), "outputs": [str(path) for path in outputs]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--timeout-seconds", type=float, default=180)
    parser.add_argument("--mode", choices=("single", "reuse-two"), default="single")
    args = parser.parse_args()
    if sys.platform != "linux" or (args.mode == "single" and not 8 <= args.frames <= 128):
        parser.error("This trial requires Linux and 8–128 mel frames")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    try:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Use a fresh output directory: {args.output_dir}")
    frames = 256 if args.mode == "reuse-two" else args.frames
    if args.mode == "single":
        fixture(args.output_dir, frames)
    report = {"scope": "isolated synthetic mel tile", "frames": args.frames,
              "production_modified": False, "arms": {}}
    if args.mode == "reuse-two":
        report["scope"] = "two sequential 128-frame DirectML vocoder tiles with one model"
        report["frames"] = frames
        result = reuse_arm(args.output_dir, args.checkpoint, args.timeout_seconds)
        report["arms"]["directml_reuse"] = result
        valid = result["exit_code"] == 0 and len(result["outputs"]) == 2
        for path in result["outputs"]:
            with np.load(path, allow_pickle=False) as packed:
                waveform = packed["waveform"]
            valid &= waveform.shape == (1, 1, 128 * 480) and np.isfinite(waveform).all()
        report["status"] = "measured" if valid else "failed"
        destination = args.output_dir / "report.json"
        destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        return 0 if valid else 1
    for backend in ("directml", "cpu"):
        print(f"trial=arm-start backend={backend}", flush=True)
        result = arm(args.output_dir, args.checkpoint, args.frames, backend,
                     args.timeout_seconds)
        report["arms"][backend] = result
        print(f"trial=arm-complete backend={backend} exit={result['exit_code']} "
              f"seconds={result['wall_seconds']}", flush=True)
        if result["exit_code"] or not result["output"]:
            report["status"] = "failed"
            break
    else:
        with np.load(report["arms"]["directml"]["output"], allow_pickle=False) as packed:
            gpu = packed["waveform"]
        with np.load(report["arms"]["cpu"]["output"], allow_pickle=False) as packed:
            cpu = packed["waveform"]
        if gpu.shape != cpu.shape or not np.isfinite(gpu).all() or not np.isfinite(cpu).all():
            report["status"] = "invalid_output"
        else:
            difference = gpu.astype(np.float64) - cpu
            report["comparison"] = {
                "shape": list(gpu.shape),
                "rmse": float(np.sqrt(np.mean(difference**2))),
                "relative_rmse": float(np.sqrt(np.mean(difference**2)) /
                                       max(np.sqrt(np.mean(cpu.astype(np.float64)**2)), 1e-12)),
                "max_abs_difference": float(np.max(np.abs(difference))),
            }
            report["status"] = "measured"
    destination = args.output_dir / "report.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["status"] == "measured" else 1


if __name__ == "__main__":
    raise SystemExit(main())
