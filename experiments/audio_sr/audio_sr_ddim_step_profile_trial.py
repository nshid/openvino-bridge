"""Bounded, checkpointed DirectML DDIM step-timing trial on a saved fixture."""

from __future__ import annotations
import experiment_paths

import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from audio_sr_ddpm_directml_probe import _free_ram_gib
from audio_sr_parallel_tile_trial import _stop_tree


def run(args) -> dict:
    if not args.confirm_job_stopped or not args.confirm_gpu_risk:
        raise ValueError("Confirm the AudioSR job stopped and accept GPU risk")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a fresh DDIM profile directory: {args.output_dir}")
    for path in (args.fixture, args.reference, args.gpu_python,
                 args.model_dir / "ddpm.onnx", args.model_dir / "ddpm.onnx.data"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.timeout_seconds < 60 or args.min_free_gib < 4.0:
        raise ValueError("Profile timeout or RAM floor is too low")
    if any(args.output_dir.resolve().is_relative_to(path.resolve())
           for path in (args.fixture.parent, args.reference.parent)):
        raise ValueError("Profile output must not be inside source checkpoints")
    args.output_dir.mkdir(parents=True)
    steps_dir = args.output_dir / "steps"
    timing_path = args.output_dir / "timing.json"
    log_path = args.output_dir / "gpu.log"
    command = [str(args.gpu_python),
               str(experiment_paths.runtime_file("audio_sr_directml_ddim_worker.py")),
               "--fixture", str(args.fixture), "--step-dir", str(steps_dir),
               "--model-dir", str(args.model_dir), "--precision", "fp32",
               "--min-free-gib", str(args.min_free_gib),
               "--timing-report", str(timing_path), "--gpu-reserve-mib", "128",
               "--confirm-gpu-risk"]
    started = time.monotonic()
    report = {"status": "started", "production_modified": False,
              "source_fixture": str(args.fixture), "reference": str(args.reference),
              "log": str(log_path), "timing_report": str(timing_path)}
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                elapsed = time.monotonic() - started
                if elapsed > args.timeout_seconds:
                    raise TimeoutError(f"DDIM profile exceeded {args.timeout_seconds}s")
                if _free_ram_gib() < args.min_running_free_gib:
                    raise MemoryError("RAM fell below DDIM profile running floor")
                time.sleep(1)
            if process.returncode:
                raise RuntimeError(f"DDIM profile worker exited {process.returncode}; see {log_path}")
        finally:
            if process.poll() is None:
                _stop_tree(process)
    timing = json.loads(timing_path.read_text(encoding="utf-8"))
    reference = np.load(args.reference, allow_pickle=False)
    candidate = np.load(steps_dir / f"step_{timing['steps']:03d}.npy", allow_pickle=False)
    if reference.shape != candidate.shape or not np.isfinite(candidate).all():
        raise ValueError("DDIM profile produced an invalid final latent")
    delta = reference.astype(np.float64) - candidate.astype(np.float64)
    report.update({"wall_seconds": round(time.monotonic() - started, 3),
                   "max_abs_difference": float(np.max(np.abs(delta))),
                   "rmse": float(np.sqrt(np.mean(delta * delta))),
                   "components_seconds": timing["components_seconds"],
                   "gpu_peak_local_usage_bytes": timing["gpu_peak_local_usage_bytes"],
                   "gpu_min_local_headroom_bytes": timing["gpu_min_local_headroom_bytes"]})
    report["status"] = "passed" if report["max_abs_difference"] <= 0.005 else "failed"
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n",
                                                   encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--gpu-python", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=300)
    parser.add_argument("--min-free-gib", type=float, default=5.0)
    parser.add_argument("--min-running-free-gib", type=float, default=3.5)
    parser.add_argument("--confirm-job-stopped", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    result = run(args)
    raise SystemExit(0 if result["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
