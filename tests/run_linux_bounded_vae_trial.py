"""Isolated 1.28-second VAE decoder CPU/WSL DirectML comparison."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "effects/audio_sr/audio_sr_gpu_vae_trial.py"


def run_arm(folder: Path, checkpoint: Path, latent: Path, backend: str,
            timeout: float) -> dict:
    destination = folder / backend
    command = [
        sys.executable, str(WORKER), "--worker", "--backend", backend,
        "--latent-input", str(latent), "--checkpoint", str(checkpoint),
        "--audiosr-site-packages", sysconfig.get_paths()["purelib"],
        "--output-dir", str(destination), "--allow-short-tail",
        "--min-free-gib", "3", "--confirm-job-stopped",
    ]
    if backend == "directml":
        command.append("--confirm-gpu-risk")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join((
        str(ROOT), str(ROOT / "effects/audio_sr"),
        environment.get("PYTHONPATH", "")))
    started = time.monotonic()
    log_path = folder / f"{backend}.log"
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                env=environment, check=False, timeout=timeout)
    output = destination / f"{backend}_vae_decoded.npz"
    return {"exit_code": result.returncode,
            "wall_seconds": round(time.monotonic() - started, 3),
            "log": str(log_path), "output": str(output) if output.is_file() else None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=180)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("This trial requires Linux")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    try:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Use a fresh output directory: {args.output_dir}")
    rng = np.random.default_rng(42)
    latent = (0.15 * rng.standard_normal((1, 16, 16, 32))).astype(np.float32)
    latent_path = args.output_dir / "latent.npy"
    np.save(latent_path, latent, allow_pickle=False)
    report = {"scope": "isolated synthetic 1.28-second latent", "production_modified": False,
              "arms": {}}
    for backend in ("directml", "cpu"):
        print(f"trial=arm-start backend={backend}", flush=True)
        result = run_arm(args.output_dir, args.checkpoint, latent_path, backend,
                         args.timeout_seconds)
        report["arms"][backend] = result
        print(f"trial=arm-complete backend={backend} exit={result['exit_code']} "
              f"seconds={result['wall_seconds']}", flush=True)
        if result["exit_code"] or not result["output"]:
            report["status"] = "failed"
            break
    else:
        with np.load(report["arms"]["directml"]["output"], allow_pickle=False) as packed:
            gpu = packed["decoded"]
        with np.load(report["arms"]["cpu"]["output"], allow_pickle=False) as packed:
            cpu = packed["decoded"]
        if gpu.shape != cpu.shape or not np.isfinite(gpu).all() or not np.isfinite(cpu).all():
            report["status"] = "invalid_output"
        else:
            difference = gpu.astype(np.float64) - cpu
            rmse = float(np.sqrt(np.mean(difference**2)))
            report["comparison"] = {
                "shape": list(gpu.shape), "rmse": rmse,
                "relative_rmse": rmse / max(float(np.sqrt(np.mean(cpu.astype(np.float64)**2))), 1e-12),
                "max_abs_difference": float(np.max(np.abs(difference))),
            }
            report["status"] = "measured"
    destination = args.output_dir / "report.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["status"] == "measured" else 1


if __name__ == "__main__":
    raise SystemExit(main())
