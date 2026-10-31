"""One isolated four-window vocoder run with during-forward DXGI memory samples."""

from __future__ import annotations
import experiment_paths

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from audio_sr_gpu_vae_trial import memory_snapshot
from audio_sr_parallel_tile_trial import _compare, _read_waveform, _stop_tree


def run(args) -> int:
    if not args.confirm_job_stopped or not args.confirm_gpu_risk:
        raise ValueError("Confirm Audacity is closed and accept GPU risk")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a fresh diagnostic directory: {args.output_dir}")
    if not 3.0 <= args.min_running_free_gib < args.min_start_free_gib:
        raise ValueError("Invalid RAM floors")
    if memory_snapshot()["available_physical_gib"] < args.min_start_free_gib:
        raise MemoryError("System RAM below diagnostic start floor")
    for path in (args.gpu_python, args.checkpoint, args.generator_source):
        if not path.is_file():
            raise FileNotFoundError(path)
    sources = [args.handoff_root / f"handoff_{index:02d}" for index in range(4)]
    for source, reference in zip(sources, args.reference_work_dirs):
        if not (source / "decoded.npz").is_file() or not (source / "prepared.npz").is_file():
            raise FileNotFoundError(f"Saved VAE handoff is incomplete: {source}")
        if not reference.is_dir() or any(
                not (reference / f"vocoder_tile_{tile:03d}.npz").is_file()
                for tile in range(4)):
            raise FileNotFoundError(f"Saved vocoder reference is incomplete: {reference}")
        if args.output_dir.resolve().is_relative_to(source.resolve()) or args.output_dir.resolve().is_relative_to(reference.resolve()):
            raise ValueError("Diagnostic output cannot be inside a saved source")
    args.output_dir.mkdir(parents=True)
    worker_dir = args.output_dir / "worker"
    worker_dir.mkdir()
    log_path = args.output_dir / "worker.log"
    command = [str(args.gpu_python), str(experiment_paths.runtime_file("audio_sr_vocoder_window_reuse_trial.py")),
               "--worker", "--work-dirs", *(str(path) for path in sources),
               "--output-dir", str(worker_dir), "--gpu-python", str(args.gpu_python),
               "--checkpoint", str(args.checkpoint), "--generator-source", str(args.generator_source),
               "--gpu-memory-diagnostics", "--gpu-sample-ms", str(args.gpu_sample_ms),
               "--min-start-free-gib", str(args.min_start_free_gib),
               "--min-running-free-gib", str(args.min_running_free_gib),
               "--gpu-reserve-mib", "128", "--confirm-job-stopped", "--confirm-gpu-risk"]
    report = {"status": "started", "production_modified": False,
              "handoffs": [str(path) for path in sources], "log": str(log_path),
              "gpu_trace": str(worker_dir / "gpu_allocation_trace.jsonl")}
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   cwd=Path(__file__).parent)
        try:
            while process.poll() is None:
                if time.monotonic() - started > args.timeout_seconds:
                    report["error"] = "Worker exceeded diagnostic timeout"
                    break
                if memory_snapshot()["available_physical_gib"] < args.min_running_free_gib:
                    report["error"] = "System RAM fell below diagnostic running floor"
                    break
                time.sleep(0.5)
        finally:
            if process.poll() is None:
                _stop_tree(process)
    report["wall_seconds"] = round(time.monotonic() - started, 3)
    report["worker_exit_code"] = process.poll()
    trace_path = worker_dir / "gpu_allocation_trace.jsonl"
    trace = ([json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
             if trace_path.is_file() else [])
    report["trace_summary"] = [{key: row.get(key) for key in
                                ("window", "tile", "context_frames", "status", "error",
                                 "peak_local_usage_bytes", "minimum_local_headroom_bytes",
                                 "telemetry_error")}
                               for row in trace]
    report["comparisons"] = []
    for window, reference in enumerate(args.reference_work_dirs):
        for tile in range(4):
            candidate = worker_dir / f"window_{window:02d}" / f"vocoder_tile_{tile:03d}.npz"
            if not candidate.is_file():
                continue
            actual = _read_waveform(candidate, 128 * 480)
            expected = _read_waveform(reference / candidate.name, 128 * 480)
            report["comparisons"].append({"window": window, "tile": tile,
                                          **_compare(actual, expected)})
    report["status"] = "passed" if (process.returncode == 0 and
                                  len(report["comparisons"]) == 16 and
                                  all(row["max_abs_difference"] <= 0.005
                                      for row in report["comparisons"])) else "failed"
    if report["status"] == "failed" and "error" not in report:
        report["error"] = f"Worker exited {process.returncode}; inspect worker.log and GPU trace"
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "wall_seconds": report["wall_seconds"],
                      "completed_tiles": len(report["comparisons"]),
                      "trace_summary": report["trace_summary"],
                      "report": str(report_path)}, indent=2), flush=True)
    return 0 if report["status"] == "passed" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff-root", type=Path, required=True)
    parser.add_argument("--reference-work-dirs", nargs=4, type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-python", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--generator-source", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=480)
    parser.add_argument("--min-start-free-gib", type=float, default=5.0)
    parser.add_argument("--min-running-free-gib", type=float, default=3.5)
    parser.add_argument("--gpu-sample-ms", type=int, default=100)
    parser.add_argument("--confirm-job-stopped", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    if not 50 <= args.gpu_sample_ms <= 1000 or args.timeout_seconds < 60:
        parser.error("GPU sample interval or timeout is out of bounds")
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, MemoryError) as exc:
        print(f"trial=error type={type(exc).__name__} detail={exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
