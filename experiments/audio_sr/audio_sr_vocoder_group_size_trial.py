"""Isolated same-session four-window versus two-pair DirectML vocoder trial.

Uses saved VAE handoffs. Every worker gets one model and processes its assigned
windows sequentially. A recognized DirectML allocation error permits one fresh
process retry; other failures stop the trial without touching production.
"""

from __future__ import annotations
import experiment_paths

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from audio_sr_gpu_memory import query_video_memory
from audio_sr_gpu_vae_trial import memory_snapshot
from audio_sr_parallel_tile_trial import _compare, _read_waveform, _stop_tree


TILE_SAMPLES = 128 * 480
OOM_PHRASES = ("could not allocate tensor with", "not enough gpu video memory")


def _save_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _attempt(args, label: str, indexes: list[int], attempt: int) -> dict:
    name = f"{label}_attempt_{attempt}"
    output = args.output_dir / name
    output.mkdir()
    log_path = args.output_dir / f"{name}.log"
    sources = [args.handoff_root / f"handoff_{index:02d}" for index in indexes]
    command = [str(args.gpu_python),
               str(experiment_paths.runtime_file("audio_sr_vocoder_window_reuse_trial.py")),
               "--worker", "--work-dirs", *(str(path) for path in sources),
               "--output-dir", str(output), "--gpu-python", str(args.gpu_python),
               "--checkpoint", str(args.checkpoint),
               "--generator-source", str(args.generator_source),
               "--min-start-free-gib", str(args.min_start_free_gib),
               "--min-running-free-gib", str(args.min_running_free_gib),
               "--gpu-reserve-mib", str(args.gpu_reserve_mib),
               "--confirm-job-stopped", "--confirm-gpu-risk"]
    started = time.monotonic()
    next_heartbeat = 15.0
    minimum_free = memory_snapshot()["available_physical_gib"]
    print(f"trial=worker-start name={name} windows={indexes}", flush=True)
    abort_reason = None
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   cwd=Path(__file__).parent)
        try:
            while process.poll() is None:
                elapsed = time.monotonic() - started
                minimum_free = min(minimum_free,
                                   memory_snapshot()["available_physical_gib"])
                if elapsed >= next_heartbeat:
                    print(f"trial=heartbeat name={name} elapsed_seconds={int(elapsed)} "
                          f"minimum_free_ram_gib={minimum_free:.2f} log={log_path}",
                          flush=True)
                    next_heartbeat += 15.0
                if minimum_free < args.min_running_free_gib:
                    abort_reason = "system RAM below running floor"
                    break
                if elapsed > args.timeout_seconds:
                    abort_reason = "worker timeout"
                    break
                time.sleep(0.5)
        finally:
            if process.poll() is None:
                _stop_tree(process)
    elapsed = round(time.monotonic() - started, 3)
    log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
    result = {"label": name, "indexes": indexes, "wall_seconds": elapsed,
              "minimum_free_ram_gib": round(minimum_free, 3),
              "exit_code": process.poll(), "abort_reason": abort_reason,
              "log": str(log_path), "worker_dir": str(output),
              "gpu_allocation_error": (all(phrase in log_tail.lower()
                                           for phrase in OOM_PHRASES)
                                       and abort_reason is None),
              "comparisons": []}
    for local, index in enumerate(indexes):
        for tile in range(4):
            name = f"vocoder_tile_{tile:03d}.npz"
            candidate = output / f"window_{local:02d}" / name
            if not candidate.is_file():
                continue
            reference = args.reference_work_dirs[index] / name
            metrics = _compare(_read_waveform(candidate, TILE_SAMPLES),
                               _read_waveform(reference, TILE_SAMPLES))
            result["comparisons"].append({"window": index, "tile": tile, **metrics})
    result["passed"] = (result["exit_code"] == 0 and abort_reason is None
                        and len(result["comparisons"]) == 4 * len(indexes)
                        and all(row["max_abs_difference"] <= 0.005
                                and row["rmse"] <= 0.0001
                                and row["correlation"] >= 0.9999
                                for row in result["comparisons"]))
    if result["exit_code"] == 0 and not result["passed"]:
        result["abort_reason"] = "missing or mismatched output tiles"
    print(f"trial=worker-complete name={result['label']} "
          f"seconds={elapsed} passed={result['passed']} "
          f"tiles={len(result['comparisons'])}", flush=True)
    return result


def _phase(args, report: dict, report_path: Path, label: str,
           indexes: list[int]) -> dict:
    phase = {"label": label, "indexes": indexes, "attempts": []}
    report["phases"].append(phase)
    for attempt in (1, 2):
        result = _attempt(args, label, indexes, attempt)
        phase["attempts"].append(result)
        _save_report(report_path, report)
        if result["passed"]:
            phase["passed"] = True
            phase["successful_worker_seconds"] = result["wall_seconds"]
            phase["effective_seconds"] = round(
                sum(row["wall_seconds"] for row in phase["attempts"])
                + (args.retry_cooldown_seconds if attempt == 2 else 0), 3)
            _save_report(report_path, report)
            return phase
        if attempt == 2 or not result["gpu_allocation_error"]:
            break
        if memory_snapshot()["available_physical_gib"] < args.min_start_free_gib:
            break
        adapter = query_video_memory(0)
        if adapter["local_budget_bytes"] < 2 * 1024**3:
            break
        print(f"trial=retry-cooldown name={label} seconds={args.retry_cooldown_seconds}",
              flush=True)
        time.sleep(args.retry_cooldown_seconds)
    phase["passed"] = False
    _save_report(report_path, report)
    raise RuntimeError(f"{label} failed; inspect {phase['attempts'][-1]['log']}")


def run(args) -> int:
    if not args.confirm_job_stopped or not args.confirm_gpu_risk:
        raise ValueError("Confirm the AudioSR job stopped and accept GPU risk")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a fresh trial directory: {args.output_dir}")
    if (not 3.0 <= args.min_running_free_gib < args.min_start_free_gib
            or not 64 <= args.gpu_reserve_mib <= 512
            or not 5 <= args.retry_cooldown_seconds <= 30
            or not 60 <= args.timeout_seconds <= 900
            or any(not math.isfinite(value) for value in
                   (args.min_start_free_gib, args.min_running_free_gib,
                    args.timeout_seconds, args.retry_cooldown_seconds))):
        raise ValueError("Invalid trial memory floor, reserve, timeout, or cooldown")
    for path in (args.gpu_python, args.checkpoint, args.generator_source):
        if not path.is_file():
            raise FileNotFoundError(path)
    for index, reference in enumerate(args.reference_work_dirs):
        source = args.handoff_root / f"handoff_{index:02d}"
        if not (source / "decoded.npz").is_file() or not (source / "prepared.npz").is_file():
            raise FileNotFoundError(f"Incomplete saved handoff: {source}")
        if not reference.is_dir() or any(
                not (reference / f"vocoder_tile_{tile:03d}.npz").is_file()
                for tile in range(4)):
            raise FileNotFoundError(f"Incomplete reference tiles: {reference}")
        if (args.output_dir.resolve().is_relative_to(source.resolve())
                or args.output_dir.resolve().is_relative_to(reference.resolve())):
            raise ValueError("Trial output must not be inside saved inputs")
    if memory_snapshot()["available_physical_gib"] < args.min_start_free_gib:
        raise MemoryError("System RAM below trial start floor")
    args.output_dir.mkdir(parents=True)
    report_path = args.output_dir / "report.json"
    report = {"status": "started", "production_modified": False,
              "order": ["group_a", "pair_0_1", "pair_2_3", "group_b"],
              "note": "One GPU model per worker, no concurrent GPU calls; "
                      "a recognized allocation failure permits one fresh-worker retry.",
              "phases": []}
    _save_report(report_path, report)
    try:
        group_a = _phase(args, report, report_path, "group_a", [0, 1, 2, 3])
        pair_a = _phase(args, report, report_path, "pair_0_1", [0, 1])
        pair_b = _phase(args, report, report_path, "pair_2_3", [2, 3])
        group_b = _phase(args, report, report_path, "group_b", [0, 1, 2, 3])
        paired = pair_a["successful_worker_seconds"] + pair_b["successful_worker_seconds"]
        paired_effective = pair_a["effective_seconds"] + pair_b["effective_seconds"]
        groups = [group_a["successful_worker_seconds"],
                  group_b["successful_worker_seconds"]]
        effective = [group_a["effective_seconds"], group_b["effective_seconds"]]
        report["timing"] = {
            "paired_worker_seconds": round(paired, 3),
            "paired_effective_seconds": round(paired_effective, 3),
            "grouped_worker_seconds": groups,
            "grouped_mean_worker_seconds": round(sum(groups) / 2, 3),
            "grouped_mean_effective_seconds": round(sum(effective) / 2, 3),
            "speedup_vs_paired_worker": round(paired / (sum(groups) / 2), 3),
            "effective_speedup_including_retries": round(
                paired_effective / (sum(effective) / 2), 3),
            "gpu_oom_retries": sum(len(phase["attempts"]) - 1
                                   for phase in report["phases"]),
        }
        report["status"] = "passed"
    except (OSError, ValueError, RuntimeError, MemoryError) as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
    _save_report(report_path, report)
    print(json.dumps({"status": report["status"],
                      "timing": report.get("timing"),
                      "error": report.get("error"),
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
    parser.add_argument("--gpu-reserve-mib", type=int, default=128)
    parser.add_argument("--retry-cooldown-seconds", type=float, default=10)
    parser.add_argument("--confirm-job-stopped", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, MemoryError) as exc:
        print(f"trial=error type={type(exc).__name__} detail={exc}",
              file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
