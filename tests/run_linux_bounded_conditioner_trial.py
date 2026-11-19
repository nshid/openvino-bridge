"""Isolated AudioSR lowpass conditioner encoder CPU/WSL DirectML comparison.

Only the trained encoder and quantization convolution are loaded; the
conditioner's decoder and vocoder are unused by this inference stage.
"""

from __future__ import annotations

import argparse
import gc
import json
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
        raise MemoryError("Less than 3 GiB RAM available before conditioner load")
    import torch
    from audiosr.utils import get_basic_config
    from audiosr.latent_diffusion.modules.diffusionmodules.model import Encoder

    torch.set_num_threads(2)
    params = get_basic_config()["model"]["params"]["cond_stage_config"]["concat_lowpass_cond"]["params"]["first_stage_config"]["params"]
    ddconfig = params["ddconfig"]
    encoder = Encoder(**ddconfig).eval()
    quant = torch.nn.Conv2d(2 * ddconfig["z_channels"], 2 * params["embed_dim"], 1).eval()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True,
                            weights_only=True)
    state = checkpoint["state_dict"]
    prefix = "cond_stage_models.0.vae."
    encoder_weights = {key[len(prefix + "encoder."):]: value for key, value in state.items()
                       if key.startswith(prefix + "encoder.")}
    quant_weights = {key[len(prefix + "quant_conv."):]: value for key, value in state.items()
                     if key.startswith(prefix + "quant_conv.")}
    if not encoder_weights or not quant_weights:
        raise ValueError("Checkpoint lacks conditioner encoder or quantization weights")
    print(f"stage=conditioner-weights encoder_gib="
          f"{sum(v.numel() * v.element_size() for v in encoder_weights.values()) / 1024**3:.3f}",
          flush=True)
    encoder.load_state_dict(encoder_weights, strict=True)
    quant.load_state_dict(quant_weights, strict=True)
    del checkpoint, state, encoder_weights, quant_weights
    gc.collect()
    if args.backend == "directml":
        import torch_directml
        device = torch_directml.device()
    else:
        device = torch.device("cpu")
    encoder.to(device)
    quant.to(device)
    if free_gib() < 2.5:
        raise MemoryError("Less than 2.5 GiB RAM available after conditioner load")
    print(f"stage=conditioner-ready device={device} free_gib={free_gib():.2f}", flush=True)
    with np.load(args.input, allow_pickle=False) as packed:
        mel = torch.from_numpy(packed["lowpass_mel"].copy()).to(device)
    started = time.monotonic()
    with torch.no_grad():
        result = quant(encoder(mel.unsqueeze(1))).cpu().numpy()
    print(f"stage=conditioner-inference seconds={time.monotonic() - started:.3f} "
          f"shape={result.shape} free_gib={free_gib():.2f}", flush=True)
    if result.shape != (1, 32, 16, 32) or not np.isfinite(result).all():
        raise ValueError("Conditioner produced invalid posterior moments")
    np.save(args.output, result.astype(np.float32), allow_pickle=False)


def arm(args, backend: str) -> dict:
    output = args.output_dir / f"{backend}.npy"
    command = [sys.executable, str(Path(__file__).resolve()), "--worker",
               "--checkpoint", str(args.checkpoint), "--output-dir", str(args.output_dir),
               "--input", str(args.input), "--output", str(output), "--backend", backend]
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
    phase = np.arange(128, dtype=np.float32)[:, None]
    bands = np.linspace(-7, -4, 256, dtype=np.float32)[None, :]
    args.input = args.output_dir / "input.npz"
    np.savez_compressed(args.input, lowpass_mel=(bands + 0.15 * np.sin(phase * 0.31))[None].astype(np.float32))
    report = {"scope": "conditioner encoder posterior moments at 1.28-second shape",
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
