"""Isolated four-window FP32 DDIM session-reuse worker."""

from __future__ import annotations
import experiment_paths

import argparse
import json
from pathlib import Path
import time

import numpy as np

from audio_sr_ddpm_directml_probe import ASSETS as FP16_ASSETS
from audio_sr_ddpm_directml_probe import _free_ram_gib, _verify_assets as verify_fp16
from audio_sr_fp32_ddpm_probe import FP32_GRAPH_ASSETS, verify as verify_fp32
from audio_sr_gpu_memory import query_video_memory
from audio_sr_ddim_fixed_shape_worker import _session
import audio_sr_directml_ddim_worker as original


def run(args) -> None:
    if not args.confirm_gpu_risk or _free_ram_gib() < args.min_free_gib:
        raise RuntimeError("GPU risk not confirmed or RAM below model-load floor")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    items = manifest.get("items", [])
    steps = int(manifest.get("steps", args.steps))
    if steps != args.steps or steps not in (50, 100):
        raise ValueError("Trial manifest step count is inconsistent")
    if len(items) != 4:
        raise ValueError("Expected exactly four saved equal-shape windows")
    frames = 64 if args.precision == "fp32" else 128
    for item in items:
        with np.load(item["fixture"], allow_pickle=False) as fixture:
            if (tuple(fixture["cond"].shape) != (1, 16, frames, 32)
                    or len(fixture["times"]) != steps):
                raise ValueError(f"Unexpected saved {args.precision} DDIM fixture")
    model_started = time.monotonic()
    verified = (verify_fp32(args.model_dir) if args.precision == "fp32"
                else verify_fp16(args.model_dir))
    scale = np.float32(verified["scale_factor"])
    model_sha256 = (FP32_GRAPH_ASSETS if args.precision == "fp32"
                    else FP16_ASSETS)["ddpm.onnx.data"][1]
    session = _session(args, frames)
    input_shapes = {item.name: item.shape for item in session.get_inputs()}
    if (args.mode == "fixed" and
            (input_shapes["x"] != [1, 32, frames, 32]
             or input_shapes["timesteps"] != [1])):
        raise RuntimeError("Named dimension overrides did not fix DDIM input shapes")
    model_seconds = time.monotonic() - model_started
    after_load = query_video_memory(0)
    initial_headroom = (after_load["local_budget_bytes"]
                        - after_load["local_process_usage_bytes"])
    if initial_headroom < args.gpu_reserve_mib * 1024**2:
        raise MemoryError("GPU process budget below reserve after model load")
    rows = []
    print(f"trial=model-ready mode={args.mode} seconds={model_seconds:.3f}", flush=True)
    for index, item in enumerate(items):
        if _free_ram_gib() < args.min_free_gib:
            raise MemoryError(f"RAM below floor before window {index}")
        step_dir = args.output_dir / f"window_{index:02d}" / "steps"
        worker_args = argparse.Namespace(
            fixture=Path(item["fixture"]), step_dir=step_dir,
            model_dir=args.model_dir, precision=args.precision,
            min_free_gib=args.min_free_gib, wait_for_fixture=False,
            confirm_gpu_risk=True, allow_short_tail=False,
            timing_report=None, gpu_reserve_mib=args.gpu_reserve_mib)
        print(f"trial=window-start mode={args.mode} index={index}", flush=True)
        started = time.monotonic()
        original.run(worker_args, session_bundle=(session, scale, model_sha256),
                     finish_profile=False)
        elapsed = time.monotonic() - started
        gpu = query_video_memory(0)
        headroom = gpu["local_budget_bytes"] - gpu["local_process_usage_bytes"]
        if headroom < args.gpu_reserve_mib * 1024**2:
            raise MemoryError(f"GPU process budget below reserve after window {index}")
        row = {"index": index, "ddim_seconds": round(elapsed, 3),
               "gpu_after": gpu, "free_ram_gib": round(_free_ram_gib(), 3),
               "final_latent": str(step_dir / f"step_{steps:03d}.npy")}
        rows.append(row)
        args.result.write_text(json.dumps({"mode": args.mode,
            "model_load_seconds": round(model_seconds, 3),
            "gpu_after_load": after_load, "windows": rows}, indent=2) + "\n",
            encoding="utf-8")
        print(f"trial=window-complete mode={args.mode} index={index} "
              f"seconds={elapsed:.3f} nonlocal_mib="
              f"{gpu['nonlocal_process_usage_bytes'] / 1024**2:.1f}", flush=True)
        growth = (gpu["nonlocal_process_usage_bytes"]
                  - rows[0]["gpu_after"]["nonlocal_process_usage_bytes"])
        if growth > args.max_nonlocal_growth_mib * 1024**2:
            raise MemoryError("Nonlocal GPU usage grew beyond the four-window trial limit")
    first_nonlocal = rows[0]["gpu_after"]["nonlocal_process_usage_bytes"]
    peak_nonlocal = max(row["gpu_after"]["nonlocal_process_usage_bytes"]
                        for row in rows)
    report = {"mode": args.mode, "precision": args.precision, "steps": steps,
              "model_input_shapes": input_shapes,
              "model_load_seconds": round(model_seconds, 3),
              "gpu_after_load": after_load, "windows": rows,
              "ddim_total_seconds": round(sum(row["ddim_seconds"] for row in rows), 3),
              "max_nonlocal_growth_mib": round((peak_nonlocal - first_nonlocal) / 1024**2, 3),
              "status": "passed"}
    args.result.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "fixed"), required=True)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp32")
    parser.add_argument("--steps", type=int, choices=(50, 100), default=50)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--min-free-gib", type=float, default=5.0)
    parser.add_argument("--gpu-reserve-mib", type=int, default=256)
    parser.add_argument("--max-nonlocal-growth-mib", type=int, default=256)
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    if args.min_free_gib < 4 or args.gpu_reserve_mib < 128:
        parser.error("Memory guard floors are too low")
    run(args)


if __name__ == "__main__":
    main()
