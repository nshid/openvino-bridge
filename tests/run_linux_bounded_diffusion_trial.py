"""Isolated one-call AudioSR diffusion UNet CPU/WSL DirectML comparison.

This checks a single 1.28-second latent shape. It does not execute DDIM or
produce audio, and does not change Audacity or saved production checkpoints.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def free_gib() -> float:
    with open("/proc/meminfo", encoding="ascii") as source:
        for line in source:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024**2
    raise OSError("MemAvailable is missing from /proc/meminfo")


def worker(args) -> None:
    if free_gib() < 3:
        raise MemoryError("Less than 3 GiB RAM available before diffusion load")
    import torch
    from audiosr.utils import get_basic_config
    from audiosr.latent_diffusion.modules.diffusionmodules.openaimodel import UNetModel

    torch.set_num_threads(2)
    config = get_basic_config()["model"]["params"]["unet_config"]["params"]
    started = time.monotonic()
    model = UNetModel(**config).eval()
    print(f"stage=diffusion-created seconds={time.monotonic() - started:.2f} "
          f"free_gib={free_gib():.2f}", flush=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True,
                            weights_only=True)
    prefix = "model.diffusion_model."
    weights = {key[len(prefix):]: value for key, value in checkpoint["state_dict"].items()
               if key.startswith(prefix)}
    if not weights:
        raise ValueError("Checkpoint contains no diffusion UNet weights")
    print(f"stage=diffusion-weights tensors={len(weights)} "
          f"gib={sum(v.numel() * v.element_size() for v in weights.values()) / 1024**3:.3f}",
          flush=True)
    model.load_state_dict(weights, strict=True)
    del checkpoint, weights
    gc.collect()
    if args.backend == "directml":
        import torch_directml
        device = torch_directml.device()
    else:
        device = torch.device("cpu")
    model.to(device)
    if free_gib() < 2.5:
        raise MemoryError("Less than 2.5 GiB RAM available after diffusion load")
    print(f"stage=diffusion-ready device={device} free_gib={free_gib():.2f}", flush=True)
    with np.load(args.input, allow_pickle=False) as packed:
        x = torch.from_numpy(packed["x"].copy()).to(device)
    t = torch.tensor([500], dtype=torch.long, device=device)
    started = time.monotonic()
    with torch.no_grad():
        result = model(x, t, context_list=[], context_attn_mask_list=[]).cpu().numpy()
    print(f"stage=diffusion-inference seconds={time.monotonic() - started:.3f} "
          f"shape={result.shape} free_gib={free_gib():.2f}", flush=True)
    if result.shape != (1, 16, 16, 32) or not np.isfinite(result).all():
        raise ValueError("Diffusion UNet produced invalid output")
    np.save(args.output, result.astype(np.float32), allow_pickle=False)


def arm(args, backend: str) -> dict:
    output = args.output_dir / f"{backend}.npy"
    command = [sys.executable, str(Path(__file__).resolve()), "--worker",
               "--checkpoint", str(args.checkpoint),
               "--output-dir", str(args.output_dir),
               "--input", str(args.input), "--output", str(output),
               "--backend", backend]
    log_path = args.output_dir / f"{backend}.log"
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                if time.monotonic() - started > args.timeout_seconds or free_gib() < 2.5:
                    process.kill()
                    process.wait()
                    break
                time.sleep(1)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    return {"exit_code": process.returncode,
            "wall_seconds": round(time.monotonic() - started, 3),
            "log": str(log_path), "output": str(output) if output.is_file() else None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=180)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--backend", choices=("cpu", "directml"), default="directml")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if sys.platform != "linux" or not args.checkpoint.is_file():
        parser.error("Linux and an existing checkpoint are required")
    if args.worker:
        if not args.input or not args.output:
            parser.error("Worker requires input and output")
        worker(args)
        return 0
    try:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Use a fresh output directory: {args.output_dir}")
    rng = np.random.default_rng(42)
    args.input = args.output_dir / "input.npz"
    np.savez_compressed(args.input, x=(rng.standard_normal((1, 32, 16, 32)) * 0.1).astype(np.float32))
    report = {"scope": "one diffusion UNet call at 1.28-second latent shape",
              "production_modified": False, "arms": {}}
    for backend in ("directml", "cpu"):
        print(f"trial=arm-start backend={backend}", flush=True)
        report["arms"][backend] = arm(args, backend)
        result = report["arms"][backend]
        print(f"trial=arm-complete backend={backend} exit={result['exit_code']} "
              f"seconds={result['wall_seconds']}", flush=True)
        if result["exit_code"] or not result["output"]:
            report["status"] = "failed"
            break
    else:
        gpu = np.load(report["arms"]["directml"]["output"], allow_pickle=False)
        cpu = np.load(report["arms"]["cpu"]["output"], allow_pickle=False)
        if gpu.shape != cpu.shape or not np.isfinite(gpu).all() or not np.isfinite(cpu).all():
            report["status"] = "invalid_output"
        else:
            difference = gpu.astype(np.float64) - cpu
            rmse = float(np.sqrt(np.mean(difference**2)))
            report["comparison"] = {
                "rmse": rmse,
                "relative_rmse": rmse / max(float(np.sqrt(np.mean(cpu.astype(np.float64)**2))), 1e-12),
                "max_abs_difference": float(np.max(np.abs(difference))),
            }
            report["status"] = "measured"
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["status"] == "measured" else 1


if __name__ == "__main__":
    raise SystemExit(main())
