"""Isolated DirectML vocoder residency and output test for 1–16 windows.

Four saved, distinct windows are cycled to stress prolonged model reuse. This
tests residency and throughput, not quality on 16 distinct musical windows.
No Audacity installation or production checkpoint is changed.
"""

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


def _stitched_waveform(folder: Path, frames: int, tile_frames: int):
    import numpy as np

    tiles = []
    for start in range(0, frames, tile_frames):
        path = folder / f"vocoder_tile_{start // tile_frames:03d}.npz"
        tiles.append(_read_waveform(path, min(tile_frames, frames - start) * 480))
    return np.concatenate(tiles, axis=2)


def run(args) -> int:
    if not args.confirm_job_stopped or not args.confirm_gpu_risk:
        raise ValueError("Confirm the job stopped and accept the GPU risk")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a fresh trial directory: {args.output_dir}")
    if not 3 <= args.min_running_free_gib < args.min_start_free_gib:
        raise ValueError("Invalid system RAM floors")
    if not 64 <= args.gpu_reserve_mib <= 512:
        raise ValueError("Invalid GPU reserve")
    if not args.sizes or any(size not in (1, 4, 8, 12, 16) for size in args.sizes):
        raise ValueError("Choose trial sizes from 1, 4, 8, 12, 16")
    for path in (args.gpu_python, args.checkpoint, args.generator_source):
        if not path.is_file():
            raise FileNotFoundError(path)
    sources = [args.handoff_root / f"handoff_{index:02d}" for index in range(4)]
    for source, reference in zip(sources, args.reference_work_dirs):
        if not (source / "decoded.npz").is_file() or not (source / "prepared.npz").is_file():
            raise FileNotFoundError(source)
        if any(not (reference / f"vocoder_tile_{tile:03d}.npz").is_file()
               for tile in range(4)):
            raise FileNotFoundError(reference)
        if args.output_dir.resolve().is_relative_to(source.resolve()):
            raise ValueError("Output must not be inside a handoff")
    if memory_snapshot()["available_physical_gib"] < args.min_start_free_gib:
        raise MemoryError("System RAM below start floor")
    args.output_dir.mkdir(parents=True)
    report_path = args.output_dir / "report.json"
    report = {"status": "started", "production_modified": False,
              "group_sizes": args.sizes, "tile_frames": args.tile_frames,
              "phases": [],
              "fixture_note": "Four saved windows repeat; not 16 distinct windows.",
              "memory_note": "Forward passes are sampled every 250 ms; short peaks may be missed. "
                             "Diagnostic sampling is enabled in every group for comparable timings."}

    def save():
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    save()
    for phase_index, size in enumerate(args.sizes):
        phase_label = f"phase_{phase_index:02d}_windows_{size:02d}"
        phase_dir = args.output_dir / phase_label
        phase_dir.mkdir()
        log_path = args.output_dir / f"{phase_label}.log"
        work_dirs = [sources[index % 4] for index in range(size)]
        command = [str(args.gpu_python),
                   str(experiment_paths.runtime_file("audio_sr_vocoder_window_reuse_trial.py")),
                   "--worker", "--work-dirs", *(str(source) for source in work_dirs),
                   "--output-dir", str(phase_dir),
                   "--gpu-python", str(args.gpu_python),
                   "--checkpoint", str(args.checkpoint),
                   "--generator-source", str(args.generator_source),
                   "--min-start-free-gib", str(args.min_start_free_gib),
                   "--min-running-free-gib", str(args.min_running_free_gib),
                   "--gpu-reserve-mib", str(args.gpu_reserve_mib),
                   "--tile-frames", str(args.tile_frames),
                   "--gpu-memory-diagnostics", "--gpu-sample-ms", "250",
                   "--confirm-job-stopped", "--confirm-gpu-risk"]
        began = time.monotonic()
        minimum_free = memory_snapshot()["available_physical_gib"]
        abort = None
        print(f"trial=group-start windows={size} log={log_path}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       cwd=Path(__file__).parent)
            try:
                next_heartbeat = 15
                while process.poll() is None:
                    elapsed = time.monotonic() - began
                    minimum_free = min(minimum_free, memory_snapshot()["available_physical_gib"])
                    if elapsed >= next_heartbeat:
                        print(f"trial=heartbeat windows={size} elapsed_seconds={int(elapsed)} "
                              f"free_ram_gib={minimum_free:.2f}", flush=True)
                        next_heartbeat += 15
                    if minimum_free < args.min_running_free_gib:
                        abort = "system RAM below running floor"
                        break
                    if elapsed > 60 + 90 * size:
                        abort = "worker timeout"
                        break
                    time.sleep(0.5)
            finally:
                if process.poll() is None:
                    _stop_tree(process)
        phase = {"windows": size, "tile_frames": args.tile_frames,
                 "wall_seconds": round(time.monotonic() - began, 3),
                 "minimum_free_ram_gib": round(minimum_free, 3),
                 "exit_code": process.poll(), "abort_reason": abort,
                 "log": str(log_path), "comparisons": 0,
                 "per_window_comparisons": [],
                 "peak_local_usage_bytes": None, "minimum_local_headroom_bytes": None,
                 "sampled_peak_local_usage_bytes": None,
                 "sampled_minimum_local_headroom_bytes": None,
                 "failed_forward": None}
        worker_path = phase_dir / "worker.json"
        if abort is None and process.returncode == 0 and worker_path.is_file():
            try:
                worker = json.loads(worker_path.read_text(encoding="utf-8"))
                for index in range(size):
                    gpu = worker["windows"][index]["gpu_after"]
                    usage = gpu["local_usage_bytes"]
                    headroom = gpu["local_budget_bytes"] - usage
                    phase["peak_local_usage_bytes"] = max(usage,
                        phase["peak_local_usage_bytes"] or 0)
                    phase["minimum_local_headroom_bytes"] = min(headroom,
                        phase["minimum_local_headroom_bytes"]
                        if phase["minimum_local_headroom_bytes"] is not None else headroom)
                    frames = worker["windows"][index]["frames"]
                    candidate = _stitched_waveform(
                        phase_dir / f"window_{index:02d}", frames, args.tile_frames)
                    reference = _stitched_waveform(
                        args.reference_work_dirs[index % 4], frames, 128)
                    metrics = _compare(candidate, reference)
                    phase["per_window_comparisons"].append({"window": index, **metrics})
                    if (metrics["rmse"] > 0.0001 or
                            metrics["max_abs_difference"] > 0.005 or
                            metrics["correlation"] < 0.9999):
                        abort = f"output mismatch: window {index}"
                        break
                    phase["comparisons"] += 1
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                abort = f"validation failed: {type(exc).__name__}: {exc}"
        trace_path = phase_dir / "gpu_allocation_trace.jsonl"
        if trace_path.is_file():
            try:
                with trace_path.open(encoding="utf-8") as stream:
                    for line in stream:
                        row = json.loads(line)
                        if row.get("status") == "forward_failed":
                            phase["failed_forward"] = {
                                "window": row.get("window"),
                                "tile": row.get("tile"),
                                "context_frames": row.get("context_frames"),
                                "last_conv_module": row.get("last_conv_module"),
                                "error": row.get("error"),
                            }
                        peak = row.get("peak_local_usage_bytes")
                        headroom = row.get("minimum_local_headroom_bytes")
                        if peak is not None:
                            phase["sampled_peak_local_usage_bytes"] = max(
                                peak, phase["sampled_peak_local_usage_bytes"] or 0)
                        if headroom is not None:
                            current = phase["sampled_minimum_local_headroom_bytes"]
                            phase["sampled_minimum_local_headroom_bytes"] = min(
                                headroom, current if current is not None else headroom)
            except (OSError, ValueError, TypeError) as exc:
                abort = f"GPU trace invalid: {type(exc).__name__}: {exc}"
        phase["abort_reason"] = abort
        if process.returncode != 0 and abort is None:
            phase["abort_reason"] = "worker exited with nonzero status"
        phase["passed"] = (process.returncode == 0 and abort is None
                           and phase["comparisons"] == size)
        if phase["passed"]:
            phase["seconds_per_window"] = round(phase["wall_seconds"] / size, 3)
        report["phases"].append(phase)
        save()
        print(f"trial=group-complete windows={size} passed={phase['passed']} "
              f"seconds={phase['wall_seconds']}", flush=True)
        if not phase["passed"]:
            report["status"] = "failed"
            break
    else:
        report["status"] = "passed"
    baseline = next((row["wall_seconds"] for row in report["phases"]
                     if row["windows"] == 4 and row["passed"]), None)
    if baseline is not None:
        for phase in report["phases"]:
            if phase["passed"]:
                phase["speedup_vs_four_window_baseline"] = round(
                    baseline * phase["windows"] / 4 / phase["wall_seconds"], 3)
    save()
    print(json.dumps({"status": report["status"], "phases": report["phases"],
                      "report": str(report_path)}, indent=2), flush=True)
    return 0 if report["status"] == "passed" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff-root", type=Path, required=True)
    parser.add_argument("--reference-work-dirs", type=Path, nargs=4, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-python", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--generator-source", type=Path, required=True)
    parser.add_argument("--min-start-free-gib", type=float, default=5.0)
    parser.add_argument("--min-running-free-gib", type=float, default=3.5)
    parser.add_argument("--gpu-reserve-mib", type=int, default=128)
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 8, 12, 16])
    parser.add_argument("--tile-frames", type=int, choices=(64, 96, 128), default=128)
    parser.add_argument("--confirm-job-stopped", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    try:
        return run(parser.parse_args())
    except (OSError, ValueError, RuntimeError, MemoryError) as exc:
        print(f"trial=error type={type(exc).__name__} detail={exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
