"""Opt-in, isolated DirectML vocoder test: one loaded model, one vs two host threads.

Each phase renders the same saved 128-frame tiles into a new trial directory.
No Audacity job or production checkpoint is modified. Concurrent calls to one
PyTorch-DirectML model are experimental and can still cause a driver hang.
"""

from __future__ import annotations
import experiment_paths

import argparse
import json
import math
from pathlib import Path
import sys
import time

from audio_sr_gpu_worker_benchmark import _command, _validate, EXPECTED_SAMPLES
from audio_sr_hybrid_vocoder_probe import _free_gib
from audio_sr_parallel_tile_trial import _compare, _launch, _read_waveform, _stop_tree


STARTS = tuple(range(0, 1024, 128))


def _phase(args: argparse.Namespace, label: str, threads: int) -> dict:
    output = args.output_dir / label
    output.mkdir()
    starts = STARTS[:args.benchmark_tiles]
    command = _command(args, starts, output)
    if threads == 2:
        command.extend(("--shared-model-threads", "2", "--confirm-shared-model-risk"))
    log = args.output_dir / f"{label}.log"
    initial_free = _free_gib()
    minimum_free = initial_free
    process, handle, started = _launch(command, log)
    try:
        while process.poll() is None:
            minimum_free = min(minimum_free, _free_gib())
            if minimum_free < args.min_running_free_gib:
                raise RuntimeError(f"RAM fell below {args.min_running_free_gib:.1f} GiB")
            if time.monotonic() - started > args.timeout_seconds + 30:
                raise TimeoutError("Shared-model phase exceeded overall time limit")
            time.sleep(0.25)
        if process.returncode != 0:
            raise RuntimeError(f"Vocoder worker exited with {process.returncode}; see {log}")
    finally:
        _stop_tree(process)
        handle.close()
    comparisons = []
    for start in starts:
        name = f"vocoder_tile_{start // 128:03d}.npz"
        candidate = _read_waveform(output / name, EXPECTED_SAMPLES)
        reference = _read_waveform(args.work_dir / name, EXPECTED_SAMPLES)
        metrics = _compare(candidate, reference)
        comparisons.append({"tile": start // 128, **metrics})
        if metrics["rmse"] > 1e-4 or metrics["correlation"] < 0.9999:
            raise RuntimeError(f"DirectML output differs from CPU tile {start // 128}")
    return {"shared_model_threads": threads,
            "wall_seconds": round(time.monotonic() - started, 2),
            "initial_free_ram_gib": round(initial_free, 2),
            "minimum_free_ram_gib": round(minimum_free, 2),
            "tile_comparisons": comparisons, "log": str(log)}


def run(args: argparse.Namespace) -> int:
    _validate(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "report.json"
    report = {"status": "started", "production_modified": False,
              "directml_adapter_index": args.adapter_index,
              "shared_model_threads": [1, 2, 1],
              "tiles": [start // 128 for start in STARTS[:args.benchmark_tiles]],
              "note": "One process and one model copy in every phase; GPU memory-budget telemetry is not available."}
    try:
        for label, threads in (("baseline_cold", 1), ("shared_parallel", 2),
                               ("baseline_warm", 1)):
            if _free_gib() < args.min_start_free_gib:
                raise RuntimeError(f"RAM below {args.min_start_free_gib:.1f} GiB before {label}")
            print(f"trial=phase-start phase={label} model_copies=1 "
                  f"shared_model_threads={threads}", flush=True)
            result = _phase(args, label, threads)
            report[label] = result
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"trial=phase-complete phase={label} seconds={result['wall_seconds']}", flush=True)
        baseline = min(report["baseline_cold"]["wall_seconds"],
                       report["baseline_warm"]["wall_seconds"])
        report["speedup_2_vs_1"] = round(baseline / report["shared_parallel"]["wall_seconds"], 3)
        report["meaningful_vocoder_speedup"] = report["speedup_2_vs_1"] >= 1.15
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
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--generator-source", type=Path, required=True)
    parser.add_argument("--adapter-index", type=int, default=0)
    parser.add_argument("--benchmark-tiles", type=int, choices=(2, 4, 8), default=4,
                        help="Start with four tiles; use eight only after a successful small trial")
    parser.add_argument("--timeout-seconds", type=float, default=240)
    parser.add_argument("--min-start-free-gib", type=float, default=7)
    parser.add_argument("--min-running-free-gib", type=float, default=3.5)
    parser.add_argument("--confirm-job-stopped", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    if (any(not math.isfinite(value) or value <= 0
            for value in (args.timeout_seconds, args.min_start_free_gib,
                          args.min_running_free_gib))
            or args.min_start_free_gib <= args.min_running_free_gib
            or args.adapter_index != 0):
        parser.error("Invalid timeout, memory guard, or DirectML adapter index")
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"trial=error type={type(error).__name__} detail={error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
