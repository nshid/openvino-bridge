"""Opt-in 1-vs-2 DirectML worker benchmark on four saved vocoder tiles.

Never changes an Audacity job. Three phases (one, two, one workers) each render
the same full 10.24-second mono vocoder chunk into separate trial directories
and compare all eight tiles with saved CPU checkpoints.
Two workers duplicate the model; this is *not* a GPU shader-thread setting.
"""

from __future__ import annotations
import experiment_paths

import argparse
import json
import math
from pathlib import Path
import sys
import time

from audio_sr_hybrid_vocoder_probe import _free_gib
from audio_sr_parallel_tile_trial import (
    _compare, _contained, _launch, _read_waveform, _stop_tree,
)


STARTS = tuple(range(0, 1024, 128))
EXPECTED_SAMPLES = 128 * 480


def _validate(args: argparse.Namespace) -> None:
    if not args.confirm_job_stopped or not args.confirm_gpu_risk:
        raise ValueError("Stop the Audacity job, save other work, then pass both confirmation flags")
    for label, path in (("GPU Python", args.gpu_python),
                        ("checkpoint", args.checkpoint),
                        ("generator source", args.generator_source)):
        if not path.is_file():
            raise FileNotFoundError(f"{label}: {path}")
    if not args.work_dir.is_dir() or any(not (args.work_dir / name).is_file()
                                          for name in ("decoded.npz", "prepared.npz")):
        raise ValueError("Source needs decoded.npz and prepared.npz")
    for start in STARTS:
        _read_waveform(args.work_dir / f"vocoder_tile_{start // 128:03d}.npz",
                       EXPECTED_SAMPLES)
    if (_contained(args.output_dir, args.work_dir)
            or _contained(args.work_dir, args.output_dir)
            or any(".audiosr-work" in part.lower()
                   for part in args.output_dir.resolve().parts)):
        raise ValueError("Trial output must be separate from the production AudioSR work")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Choose a fresh, empty trial output directory")
    if _free_gib() < args.min_start_free_gib:
        raise RuntimeError(f"Available RAM is below {args.min_start_free_gib:.1f} GiB")


def _command(args: argparse.Namespace, starts: tuple[int, ...], output: Path) -> list[str]:
    command = [str(args.gpu_python),
            str(experiment_paths.runtime_file("audio_sr_hybrid_vocoder_probe.py")),
            "--checkpoint", str(args.checkpoint),
            "--generator-source", str(args.generator_source),
            "--work-dir", str(args.work_dir), "--backend", "directml",
            "--threads", "1", "--frames", "1024", "--tile-count", "128",
            "--tile-context", "64", "--tile-starts", *(str(s) for s in starts),
            "--tile-output-dir", str(output),
            "--timeout-seconds", str(args.timeout_seconds),
            "--min-free-gib", str(args.min_running_free_gib),
            "--min-running-free-gib", str(args.min_running_free_gib)]
    if args.adapter_index is not None:
        command += ["--directml-device-index", str(args.adapter_index)]
    return command


def _phase(args: argparse.Namespace, workers: int, label: str) -> dict:
    output = args.output_dir / label
    output.mkdir()
    assignments = [STARTS] if workers == 1 else [STARTS[::2], STARTS[1::2]]
    jobs = []
    initial_free = _free_gib()
    minimum_free = initial_free
    started = time.monotonic()
    try:
        for index, starts in enumerate(assignments):
            if _free_gib() < args.min_start_free_gib:
                raise RuntimeError("RAM fell below launch threshold before another worker")
            log = args.output_dir / f"{label}_{index}.log"
            jobs.append((_launch(_command(args, starts, output), log), log))
        pending = set(range(len(jobs)))
        exit_codes: list[int | None] = [None] * len(jobs)
        while pending:
            minimum_free = min(minimum_free, _free_gib())
            if minimum_free < args.min_running_free_gib:
                raise RuntimeError(f"RAM fell below {args.min_running_free_gib:.1f} GiB")
            if time.monotonic() - started > args.timeout_seconds + 45:
                raise TimeoutError("GPU worker phase exceeded its overall time limit")
            for index in tuple(pending):
                process = jobs[index][0][0]
                code = process.poll()
                if code is not None:
                    exit_codes[index] = code
                    pending.remove(index)
                    if code != 0:
                        raise RuntimeError(f"GPU worker {index} exited with {code}")
            if pending:
                time.sleep(0.25)
    finally:
        for (process, handle, _), _log in jobs:
            _stop_tree(process)
            handle.close()
    comparisons = []
    for start in STARTS:
        name = f"vocoder_tile_{start // 128:03d}.npz"
        candidate = _read_waveform(output / name, EXPECTED_SAMPLES)
        reference = _read_waveform(args.work_dir / name, EXPECTED_SAMPLES)
        metrics = _compare(candidate, reference)
        comparisons.append({"tile": start // 128, **metrics})
        if metrics["rmse"] > 1e-4 or metrics["correlation"] < 0.9999:
            raise RuntimeError(f"GPU output differs from CPU reference at tile {start // 128}")
    return {"workers": workers, "wall_seconds": round(time.monotonic() - started, 2),
            "initial_free_ram_gib": round(initial_free, 2),
            "minimum_free_ram_gib": round(minimum_free, 2),
            "worker_exit_codes": exit_codes,
            "tile_comparisons": comparisons,
            "logs": [str(log) for _job, log in jobs]}


def run(args: argparse.Namespace) -> int:
    _validate(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"status": "started", "production_modified": False,
              "source": str(args.work_dir.resolve()),
              "directml_adapter_index": args.adapter_index,
              "gpu_concurrency": [1, 2, 1], "tiles_per_phase": list(STARTS),
              "note": "GPU memory-budget telemetry is not available in this trial; free system RAM alone cannot prove GPU safety."}
    report_path = args.output_dir / "report.json"
    try:
        for label, workers in (("baseline_cold", 1), ("parallel", 2),
                               ("baseline_warm", 1)):
            if workers == 2:
                baseline = report["baseline_cold"]
                measured_draw = max(0.0, baseline["initial_free_ram_gib"]
                                    - baseline["minimum_free_ram_gib"])
                free_now = _free_gib()
                projected_free = free_now - 2 * measured_draw - 0.5
                report["two_worker_admission"] = {
                    "free_ram_gib": round(free_now, 2),
                    "measured_single_worker_draw_gib": round(measured_draw, 2),
                    "projected_free_ram_gib": round(projected_free, 2),
                    "minimum_running_free_ram_gib": args.min_running_free_gib,
                    "safety_margin_gib": 0.5,
                }
                if projected_free < args.min_running_free_gib:
                    report["status"] = "skipped_unsafe_two_workers"
                    report["reason"] = "Measured one-worker RAM draw predicts inadequate headroom for two copies"
                    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                    print(json.dumps(report, indent=2), flush=True)
                    return 0
            print(f"trial=phase-start phase={label} gpu_workers={workers} "
                  f"tiles={len(STARTS)}", flush=True)
            result = _phase(args, workers, label)
            report[label] = result
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"trial=phase-complete phase={label} gpu_workers={workers} "
                  f"seconds={result['wall_seconds']}", flush=True)
        one = min(report["baseline_cold"]["wall_seconds"],
                  report["baseline_warm"]["wall_seconds"])
        two = report["parallel"]["wall_seconds"]
        speedup = one / two
        report["speedup_2_vs_1"] = round(speedup, 3)
        report["meaningful_vocoder_speedup"] = speedup >= 1.15
        report["speedup_caveat"] = (
            "A passing vocoder-only benchmark does not prove shorter total AudioSR time "
            "or establish GPU-memory safety; the CPU diffusion/decode stages dominate."
        )
        report["status"] = "passed"
    except (OSError, ValueError, RuntimeError, TimeoutError, KeyError) as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["status"] == "passed" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-python", type=Path, required=True)
    parser.add_argument("--adapter-index", type=int,
                        help="Use a specific DirectML adapter for both phases")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--generator-source", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=240)
    parser.add_argument("--min-start-free-gib", type=float, default=7)
    parser.add_argument("--min-running-free-gib", type=float, default=3.5)
    parser.add_argument("--confirm-job-stopped", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    if (any(not math.isfinite(value) or value <= 0
            for value in (args.timeout_seconds, args.min_start_free_gib,
                          args.min_running_free_gib))
            or args.min_start_free_gib <= args.min_running_free_gib):
        parser.error("Timeout and RAM guards must be positive; start guard must exceed running guard")
    if args.adapter_index is not None and args.adapter_index < 0:
        parser.error("--adapter-index must be nonnegative")
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"trial=error type={type(error).__name__} detail={error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
