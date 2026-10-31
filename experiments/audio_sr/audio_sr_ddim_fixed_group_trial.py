"""Compare four saved FP32 DDIM windows with reused dynamic/fixed GPU sessions."""

from __future__ import annotations
import experiment_paths

import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from audio_sr_ddim_fixed_shape_trial import _compare
from audio_sr_ddpm_directml_probe import _free_ram_gib
from audio_sr_parallel_tile_trial import _stop_tree


def _sources(work_dir: Path, precision: str = "fp32", steps: int = 50) -> list[dict]:
    job = json.loads((work_dir / "run.json").read_text(encoding="utf-8"))
    backend = ("directml-fp32-experimental-v1" if precision == "fp32"
               else "directml-experimental-v1")
    if (job.get("ddpm_backend") != backend
            or job.get("steps") != steps or job.get("channels") != 2):
        raise ValueError(f"Expected a completed stereo {precision} {steps}-step source job")
    sources = []
    if precision == "fp32":
        groups = list(work_dir.glob("stage-reuse-512-*/"))
        if len(groups) != 1:
            raise ValueError("Expected one completed 5.12-second stage-reuse group")
        folders = [groups[0] / f"channel_00_chunk_{index:05d}"
                   for index in range(4)]
    else:
        folders = sorted(work_dir.glob("channel_*.after_ddim.directml/"))
        if len(folders) != 4:
            raise ValueError("Expected four completed FP16 10.24-second windows")
    frames = 64 if precision == "fp32" else 128
    for folder in folders:
        fixture = folder / ("ddim_fixture.npz" if precision == "fp32"
                            else "fixture.npz")
        reference = folder / "steps" / f"step_{steps:03d}.npy"
        if not fixture.is_file() or not reference.is_file():
            raise FileNotFoundError(f"Saved DDIM window is incomplete: {folder}")
        with np.load(fixture, allow_pickle=False) as data:
            if (tuple(data["cond"].shape) != (1, 16, frames, 32)
                    or len(data["times"]) != steps):
                raise ValueError(f"Unexpected DDIM fixture: {fixture}")
        sources.append({"fixture": str(fixture), "reference": str(reference)})
    return sources


def _generated_100_sources(work_dir: Path, output_dir: Path) -> list[dict]:
    """Build production-schedule 100-step fixtures from saved 50-step conditions."""
    from audio_sr_runner import (_directml_fixture_arrays,
                                 _sampler_generator_after_encode)

    saved = _sources(work_dir, "fp32", 50)
    job = json.loads((work_dir / "run.json").read_text(encoding="utf-8"))
    fixture_dir = output_dir / "generated_100_fixtures"
    fixture_dir.mkdir()
    sources = []
    for index, source in enumerate(saved):
        with np.load(source["fixture"], allow_pickle=False) as data:
            cond = data["cond"].copy()
        seed = int(job["seed"]) + index
        generator = _sampler_generator_after_encode(seed, tuple(cond.shape))
        arrays = _directml_fixture_arrays(cond, 100, float(job["guidance"]), generator)
        fixture = fixture_dir / f"window_{index:02d}.npz"
        np.savez_compressed(fixture, **arrays)
        sources.append({"fixture": str(fixture), "source_condition": source["fixture"]})
    return sources


def _arm(args, mode: str, manifest: Path, sources: list[dict]) -> dict:
    arm = args.output_dir / mode
    arm.mkdir()
    log_path = arm / "worker.log"
    result_path = arm / "result.json"
    command = [str(args.gpu_python),
               str(Path(__file__).with_name("audio_sr_ddim_fixed_group_worker.py")),
               "--mode", mode, "--manifest", str(manifest),
               "--precision", args.precision,
               "--steps", str(args.steps),
               "--output-dir", str(arm), "--result", str(result_path),
               "--model-dir", str(args.model_dir), "--min-free-gib",
               str(args.min_free_gib), "--confirm-gpu-risk"]
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                if time.monotonic() - started > args.timeout_seconds:
                    raise TimeoutError(f"{mode} group worker exceeded timeout")
                if _free_ram_gib() < args.min_running_free_gib:
                    raise MemoryError(f"RAM fell below running floor during {mode}")
                time.sleep(1)
            if process.returncode:
                raise RuntimeError(f"{mode} worker exited {process.returncode}; see {log_path}")
        finally:
            if process.poll() is None:
                _stop_tree(process)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("status") != "passed" or len(result["windows"]) != len(sources):
        raise ValueError(f"Incomplete {mode} group result")
    result["wall_seconds"] = round(time.monotonic() - started, 3)
    result["log"] = str(log_path)
    result["vs_saved"] = []
    for index, (source, window) in enumerate(zip(sources, result["windows"], strict=True)):
        if "reference" not in source:
            continue
        saved = np.load(source["reference"], allow_pickle=False)
        candidate = np.load(window["final_latent"], allow_pickle=False)
        row = _compare(saved, candidate)
        row["window"] = index
        result["vs_saved"].append(row)
    return result


def run(args) -> int:
    if not args.confirm_job_stopped or not args.confirm_gpu_risk:
        raise ValueError("Close Audacity, then confirm job stopped and GPU risk")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a fresh trial output directory: {args.output_dir}")
    for path in (args.gpu_python, args.model_dir / "ddpm.onnx",
                 args.model_dir / "ddpm.onnx.data"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.output_dir.resolve().is_relative_to(args.work_dir.resolve()):
        raise ValueError("Trial output must be outside the saved job")
    if args.synthetic_100_from_50 and (args.steps != 100 or args.precision != "fp32"):
        raise ValueError("Generated 100-step gate requires FP32 and --steps 100")
    sources = (_sources(args.work_dir, args.precision, args.steps)
               if not args.synthetic_100_from_50 else None)
    job = json.loads((args.work_dir / "run.json").read_text(encoding="utf-8"))
    if Path(job.get("ddpm_directml_model", "")).resolve() != args.model_dir.resolve():
        raise ValueError("Trial model directory differs from the saved job")
    args.output_dir.mkdir(parents=True)
    if args.synthetic_100_from_50:
        sources = _generated_100_sources(args.work_dir, args.output_dir)
    manifest = args.output_dir / "manifest.json"
    manifest.write_text(json.dumps({"items": sources, "steps": args.steps}, indent=2) + "\n",
                        encoding="utf-8")
    report = {"status": "started", "production_modified": False,
              "precision": args.precision,
              "steps": args.steps,
              "fixture_kind": ("generated_100_from_saved_50_condition"
                               if args.synthetic_100_from_50 else "saved_job"),
              "source_job": str(args.work_dir),
              "arm_order": ["fixed", "baseline"] if args.fixed_first else ["baseline", "fixed"]}
    try:
        for mode in report["arm_order"]:
            print(f"trial=arm-start mode={mode} windows=4", flush=True)
            report[mode] = _arm(args, mode, manifest, sources)
            print(f"trial=arm-complete mode={mode} "
                  f"wall_seconds={report[mode]['wall_seconds']}", flush=True)
        report["fixed_vs_baseline"] = []
        for index in range(4):
            baseline = np.load(report["baseline"]["windows"][index]["final_latent"],
                               allow_pickle=False)
            fixed = np.load(report["fixed"]["windows"][index]["final_latent"],
                            allow_pickle=False)
            row = _compare(baseline, fixed)
            row["window"] = index
            report["fixed_vs_baseline"].append(row)
        if args.synthetic_100_from_50:
            if not all(row["exact"] for row in report["fixed_vs_baseline"]):
                raise ValueError("Fixed-shape 100-step output differs from symbolic baseline")
        else:
            if not all(row["exact"] for row in report["baseline"]["vs_saved"]):
                raise ValueError("Baseline differs from saved job")
            if not all(row["exact"] for row in report["fixed"]["vs_saved"]):
                raise ValueError("Fixed-shape four-window output differs from saved job")
        report["speedup_inference"] = round(
            report["baseline"]["ddim_total_seconds"] /
            report["fixed"]["ddim_total_seconds"], 3)
        report["speedup_wall"] = round(
            report["baseline"]["wall_seconds"] / report["fixed"]["wall_seconds"], 3)
        report["status"] = "measured"
    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"],
                      "speedup_inference": report.get("speedup_inference"),
                      "speedup_wall": report.get("speedup_wall"),
                      "error": report.get("error"), "report": str(report_path)},
                     indent=2), flush=True)
    return 0 if report["status"] == "measured" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--gpu-python", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp32")
    parser.add_argument("--steps", type=int, choices=(50, 100), default=50)
    parser.add_argument("--min-free-gib", type=float, default=5.0)
    parser.add_argument("--min-running-free-gib", type=float, default=3.5)
    parser.add_argument("--timeout-seconds", type=float, default=1200)
    parser.add_argument("--fixed-first", action="store_true")
    parser.add_argument("--synthetic-100-from-50", action="store_true")
    parser.add_argument("--confirm-job-stopped", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    if args.min_free_gib < 4 or args.min_running_free_gib < 3:
        parser.error("RAM guard floors are too low")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
