"""Compare baseline versus fixed symbolic dimensions on one saved DDIM window."""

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


def _compare(reference: np.ndarray, candidate: np.ndarray) -> dict:
    if candidate.shape != reference.shape or candidate.dtype != reference.dtype:
        raise ValueError("DDIM output shape or dtype changed")
    if not np.isfinite(candidate).all():
        raise ValueError("DDIM output contains nonfinite values")
    delta = candidate.astype(np.float64) - reference.astype(np.float64)
    rmse = float(np.sqrt(np.mean(delta * delta)))
    denominator = float(np.sqrt(np.mean(reference.astype(np.float64) ** 2)))
    return {"exact": bool(np.array_equal(candidate, reference)),
            "rmse": rmse, "relative_rmse": rmse / max(denominator, 1e-12),
            "max_abs_difference": float(np.max(np.abs(delta)))}


def _arm(args, mode: str) -> dict:
    arm = args.output_dir / mode
    arm.mkdir()
    log_path = arm / "worker.log"
    result_path = arm / "result.json"
    command = [str(args.gpu_python),
               str(Path(__file__).with_name("audio_sr_ddim_fixed_shape_worker.py")),
               "--mode", mode, "--fixture", str(args.fixture),
               "--step-dir", str(arm / "steps"), "--result", str(result_path),
               "--model-dir", str(args.model_dir),
               "--min-free-gib", str(args.min_free_gib),
               "--confirm-gpu-risk"]
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                if time.monotonic() - started > args.timeout_seconds:
                    raise TimeoutError(f"{mode} DDIM worker exceeded timeout")
                if _free_ram_gib() < args.min_running_free_gib:
                    raise MemoryError(f"RAM fell below running floor during {mode}")
                time.sleep(1)
            if process.returncode:
                raise RuntimeError(f"{mode} worker exited {process.returncode}; see {log_path}")
        finally:
            if process.poll() is None:
                _stop_tree(process)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["wall_seconds"] = round(time.monotonic() - started, 3)
    result["log"] = str(log_path)
    return result


def run(args) -> int:
    if not args.confirm_job_stopped or not args.confirm_gpu_risk:
        raise ValueError("Close Audacity, then confirm job stopped and GPU risk")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a fresh trial output directory: {args.output_dir}")
    if args.min_free_gib < 4 or args.min_running_free_gib < 3:
        raise ValueError("Memory guard floors are too low")
    for path in (args.fixture, args.reference, args.gpu_python,
                 args.model_dir / "ddpm.onnx", args.model_dir / "ddpm.onnx.data"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.output_dir.resolve().is_relative_to(args.fixture.parent.resolve()):
        raise ValueError("Trial output must not be placed in the saved job")
    with np.load(args.fixture, allow_pickle=False) as fixture:
        if tuple(fixture["cond"].shape) != (1, 16, 64, 32) or len(fixture["times"]) != 50:
            raise ValueError("Expected the saved FP32 5.12-second, 50-step fixture")
    saved = np.load(args.reference, allow_pickle=False)
    if saved.shape != (1, 16, 64, 32) or saved.dtype != np.float32:
        raise ValueError("Saved reference latent has unexpected shape or dtype")
    args.output_dir.mkdir(parents=True)
    report = {"status": "started", "production_modified": False,
              "fixture": str(args.fixture), "reference": str(args.reference),
              "arm_order": ["fixed", "baseline"] if args.fixed_first else ["baseline", "fixed"]}
    try:
        for mode in report["arm_order"]:
            print(f"trial=arm-start mode={mode}", flush=True)
            report[mode] = _arm(args, mode)
            candidate = np.load(report[mode]["final_latent"], allow_pickle=False)
            report[mode]["vs_saved"] = _compare(saved, candidate)
            print(f"trial=arm-complete mode={mode} wall_seconds={report[mode]['wall_seconds']}",
                  flush=True)
        baseline = np.load(report["baseline"]["final_latent"], allow_pickle=False)
        fixed = np.load(report["fixed"]["final_latent"], allow_pickle=False)
        report["fixed_vs_baseline"] = _compare(baseline, fixed)
        report["speedup_inference"] = round(
            report["baseline"]["ddim_seconds"] / report["fixed"]["ddim_seconds"], 3)
        report["speedup_wall"] = round(
            report["baseline"]["wall_seconds"] / report["fixed"]["wall_seconds"], 3)
        if report["baseline"]["vs_saved"]["max_abs_difference"] != 0:
            raise ValueError("Baseline no longer matches the saved job exactly")
        if (report["fixed_vs_baseline"]["relative_rmse"] > 1e-4
                or report["fixed_vs_baseline"]["max_abs_difference"] > 0.005):
            raise ValueError("Fixed-shape session changed the latent beyond trial tolerance")
        report["status"] = "measured"
    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "speedup_inference": report.get(
        "speedup_inference"), "speedup_wall": report.get("speedup_wall"),
        "error": report.get("error"), "report": str(report_path)}, indent=2), flush=True)
    return 0 if report["status"] == "measured" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--gpu-python", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-free-gib", type=float, default=5.0)
    parser.add_argument("--min-running-free-gib", type=float, default=3.5)
    parser.add_argument("--timeout-seconds", type=float, default=360)
    parser.add_argument("--fixed-first", action="store_true")
    parser.add_argument("--confirm-job-stopped", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
