"""Experimental model-free DirectML mel projection helper (file IPC)."""
from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path

import numpy as np

from audio_sr_hybrid_vocoder_probe import _free_gib


def _save(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--min-free-gib", type=float, default=4.0)
    parser.add_argument("--idle-seconds", type=float, default=10800)
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    if not args.confirm_gpu_risk or args.min_free_gib < 2 or args.idle_seconds <= 0:
        parser.error("GPU risk confirmation, RAM floor >=2 GiB, and positive idle time required")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    import torch
    import torch_directml

    device = torch_directml.device(0)
    print(f"stage=mel-helper-ready device={device} free_ram_gib={_free_gib():.2f} "
          "gpu_vram_telemetry=unavailable", flush=True)
    sequence = 0
    idle_started = time.monotonic()
    next_memory_check = idle_started
    while time.monotonic() - idle_started < args.idle_seconds:
        if time.monotonic() >= next_memory_check:
            free_ram = _free_gib()
            if free_ram < args.min_free_gib:
                print(f"stage=mel-helper-memory-stop free_ram_gib={free_ram:.2f} "
                      f"floor_gib={args.min_free_gib:.2f}", flush=True)
                return
            next_memory_check = time.monotonic() + 1
        request = args.work_dir / f"request_{sequence:06d}.npz"
        if not request.is_file():
            time.sleep(0.1)
            continue
        free_before = _free_gib()
        if free_before < args.min_free_gib:
            print(f"stage=mel-helper-memory-stop free_ram_gib={free_before:.2f} "
                  f"floor_gib={args.min_free_gib:.2f}", flush=True)
            return
        with np.load(request, allow_pickle=False) as packed:
            basis = packed["basis"].copy()
            spec = packed["spec"].copy()
        if basis.shape != (256, 1025) or spec.shape[0] != 1025 or spec.shape[1] > 1024:
            raise ValueError(f"Unexpected mel input shapes: {basis.shape}, {spec.shape}")
        started = time.monotonic()
        with torch.no_grad():
            gpu_basis = torch.from_numpy(basis).to(device)
            gpu_spec = torch.from_numpy(spec).to(device)
            gpu_mel = torch.log(torch.clamp(gpu_basis @ gpu_spec, min=1e-5))
            output = gpu_mel.transpose(0, 1).contiguous().cpu().numpy()
            del gpu_mel, gpu_spec, gpu_basis
        gc.collect()
        if not np.isfinite(output).all():
            raise ValueError("GPU mel result contains non-finite values")
        _save(args.work_dir / f"result_{sequence:06d}.npz", mel=output)
        print(f"stage=mel-helper-complete item={sequence} seconds={time.monotonic() - started:.3f} "
              f"free_ram_gib={_free_gib():.2f}", flush=True)
        sequence += 1
        idle_started = time.monotonic()
    print("stage=mel-helper-idle-stop", flush=True)


if __name__ == "__main__":
    main()
