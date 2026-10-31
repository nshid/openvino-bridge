"""Opt-in, isolated CPU + DirectML vocoder tile experiment (never used by Audacity).

The source work directory is read-only. A failed GPU preflight prevents the
parallel trial; no result is promoted into a production AudioSR checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def _contained(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _validate_paths(source: Path, output: Path) -> None:
    if not source.is_dir() or not all((source / name).is_file()
                                      for name in ("decoded.npz", "prepared.npz")):
        raise ValueError("Source work directory needs decoded.npz and prepared.npz")
    if _contained(output, source) or _contained(source, output):
        raise ValueError("Trial output directory must be separate from the source work directory")
    if any(".audiosr-work" in part.lower() for part in output.resolve().parts):
        raise ValueError("Trial output must not be inside a production .audiosr-work directory")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Trial output directory must be empty; use a fresh directory")


def _stop_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=15, check=False)
    else:
        process.kill()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def _command(args: argparse.Namespace, backend: str, start: int, count: int,
             context: int, destination: Path, timeout: float) -> list[str]:
    python = args.gpu_python if backend == "directml" else args.cpu_python
    command = [str(python), str(Path(__file__).with_name("audio_sr_hybrid_vocoder_probe.py")),
               "--checkpoint", str(args.checkpoint), "--work-dir", str(args.work_dir),
               "--backend", backend, "--output-npz", str(destination),
               "--tile-start", str(start), "--tile-count", str(count),
               "--tile-context", str(context), "--threads", str(args.threads),
               "--timeout-seconds", str(timeout), "--min-free-gib", str(args.min_free_gib),
               "--min-running-free-gib", str(args.min_running_free_gib)]
    if backend == "directml":
        command += ["--generator-source", str(args.generator_source)]
    return command


def _launch(command: list[str], log: Path) -> tuple[subprocess.Popen, object, float]:
    handle = log.open("w", encoding="utf-8")
    try:
        process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT,
                                   cwd=Path(__file__).parent)
    except BaseException:
        handle.close()
        raise
    return process, handle, time.monotonic()


def _wait(process: subprocess.Popen, handle: object, started: float,
          limit: float) -> tuple[int, float]:
    try:
        try:
            code = process.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            _stop_tree(process)
            code = 124
        return code, round(time.monotonic() - started, 2)
    finally:
        handle.close()


def _wait_parallel(cpu: tuple, gpu: tuple, limit: float) -> dict[str, tuple[int, float]]:
    jobs = {"cpu": cpu, "gpu": gpu}
    results: dict[str, tuple[int, float]] = {}
    try:
        while len(results) < len(jobs):
            for name, (process, handle, started) in jobs.items():
                if name in results:
                    continue
                code = process.poll()
                if code is None and time.monotonic() - started >= limit:
                    _stop_tree(process)
                    code = 124
                if code is not None:
                    results[name] = (code, round(time.monotonic() - started, 2))
                    handle.close()
            if len(results) < len(jobs):
                time.sleep(0.25)
        return results
    finally:
        for process, handle, _ in jobs.values():
            _stop_tree(process)
            if not handle.closed:
                handle.close()


def _read_waveform(path: Path, expected_samples: int):
    import numpy as np

    with np.load(path, allow_pickle=False) as saved:
        waveform = saved["waveform"].copy()
    if waveform.shape != (1, 1, expected_samples) or waveform.dtype != np.float32:
        raise ValueError(f"Invalid waveform shape/dtype in {path}: {waveform.shape}/{waveform.dtype}")
    if not np.isfinite(waveform).all():
        raise ValueError(f"Nonfinite waveform in {path}")
    return waveform


def _compare(candidate, reference) -> dict[str, float]:
    import numpy as np

    a = candidate.astype(np.float64).ravel()
    b = reference.astype(np.float64).ravel()
    difference = a - b
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return {"rmse": float(np.sqrt(np.mean(difference * difference))),
            "max_abs_difference": float(np.max(np.abs(difference))),
            "correlation": float(np.dot(a, b) / denominator) if denominator else 0.0}


def _write_report(output_dir: Path, report: dict) -> Path:
    path = output_dir / "report.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"trial=report path={path}", flush=True)
    return path


def run(args: argparse.Namespace) -> int:
    _validate_paths(args.work_dir, args.output_dir)
    if not args.confirm_job_stopped:
        raise ValueError("Pass --confirm-job-stopped only after stopping the Audacity AudioSR job")
    for label, path in (("CPU Python", args.cpu_python), ("GPU Python", args.gpu_python),
                        ("checkpoint", args.checkpoint), ("generator source", args.generator_source)):
        if not path.is_file():
            raise FileNotFoundError(f"{label}: {path}")
    if args.cpu_python.resolve() == args.gpu_python.resolve():
        raise ValueError("DirectML must use a separate Python environment")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("trial=preflight backend=directml frames=16", flush=True)
    preflight = args.output_dir / "gpu_preflight_16.npz"
    process, handle, started = _launch(
        _command(args, "directml", 0, 16, 0, preflight, args.preflight_timeout_seconds),
        args.output_dir / "gpu_preflight.log")
    preflight_code, preflight_seconds = _wait(process, handle, started,
                                              args.preflight_timeout_seconds + 45)
    report = {"preflight_exit_code": preflight_code,
              "preflight_seconds": preflight_seconds,
              "preflight_log": str(args.output_dir / "gpu_preflight.log"),
              "parallel": False, "production_modified": False}
    if preflight_code != 0:
        report["status"] = "gpu_preflight_failed"
        _write_report(args.output_dir, report)
        print(f"trial=gpu-incompatible exit_code={preflight_code} log={args.output_dir / 'gpu_preflight.log'}",
              flush=True)
        return 1
    try:
        _read_waveform(preflight, 16 * 480)
    except (OSError, ValueError, KeyError) as error:
        report["status"] = "gpu_preflight_invalid_output"
        report["validation_error"] = str(error)
        _write_report(args.output_dir, report)
        return 1
    print(f"trial=preflight-complete seconds={preflight_seconds}", flush=True)
    if not args.run_parallel:
        report["status"] = "gpu_preflight_passed_parallel_not_started"
        report["preflight_output"] = str(preflight)
        _write_report(args.output_dir, report)
        return 0

    # Only one DirectML worker. The adjacent CPU and GPU tiles do not share
    # process state or checkpoints; their outputs are measured independently.
    cpu_path = args.output_dir / "cpu_tile_000.npz"
    gpu_path = args.output_dir / "gpu_tile_001.npz"
    cpu = _launch(_command(args, "cpu", 0, 128, 64, cpu_path, args.tile_timeout_seconds),
                  args.output_dir / "cpu_tile.log")
    try:
        gpu = _launch(_command(args, "directml", 128, 128, 64, gpu_path,
                               args.tile_timeout_seconds), args.output_dir / "gpu_tile.log")
    except BaseException:
        _stop_tree(cpu[0])
        cpu[1].close()
        raise
    print("trial=parallel-start cpu_frames=0:128 gpu_frames=128:256", flush=True)
    # Both processes start before either wait. Each probe enforces its own
    # timeout; the outer bound covers supervisor failure as well.
    results = _wait_parallel(cpu, gpu, args.tile_timeout_seconds + 45)
    cpu_code, cpu_seconds = results["cpu"]
    gpu_code, gpu_seconds = results["gpu"]
    report.update({"cpu_exit_code": cpu_code, "gpu_exit_code": gpu_code,
                   "cpu_wall_seconds": cpu_seconds, "gpu_wall_seconds": gpu_seconds,
                   "parallel_wall_seconds": max(cpu_seconds, gpu_seconds),
                   "parallel": True,
                   "status": "parallel_passed" if cpu_code == 0 and gpu_code == 0
                             else "parallel_failed"})
    if cpu_code == 0 and gpu_code == 0:
        report["rough_cpu_only_two_tile_projection_seconds"] = round(2 * cpu_seconds, 2)
        report["rough_speedup_excluding_preflight"] = round(
            2 * cpu_seconds / max(cpu_seconds, gpu_seconds), 3)
        report["speedup_caveat"] = (
            "CPU tile was measured under GPU contention; repeat CPU-only and account "
            "for GPU model startup before claiming a production speedup")
    if cpu_code == 0:
        _read_waveform(cpu_path, 128 * 480)
    if gpu_code == 0:
        candidate = _read_waveform(gpu_path, 128 * 480)
        reference_path = args.reference_npz or args.work_dir / "vocoder_tile_001.npz"
        if reference_path.is_file():
            reference = _read_waveform(reference_path, 128 * 480)
            report["gpu_vs_cpu_reference"] = _compare(candidate, reference)
            report["reference_path"] = str(reference_path)
        else:
            report["comparison"] = "No CPU reference for frames 128:256; quality not established"
    _write_report(args.output_dir, report)
    return 0 if cpu_code == 0 and gpu_code == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True,
                        help="Read-only existing chunk.hybrid-vocoder directory")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Fresh, separate directory for trial logs and outputs")
    parser.add_argument("--cpu-python", type=Path, required=True)
    parser.add_argument("--gpu-python", type=Path, required=True,
                        help="Isolated venv with torch-directml and numpy")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--generator-source", type=Path, required=True)
    parser.add_argument("--reference-npz", type=Path,
                        help="Optional CPU checkpoint for frames 128:256")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--preflight-timeout-seconds", type=float, default=180)
    parser.add_argument("--tile-timeout-seconds", type=float, default=600)
    parser.add_argument("--min-free-gib", type=float, default=4)
    parser.add_argument("--min-running-free-gib", type=float, default=1.5)
    parser.add_argument("--run-parallel", action="store_true",
                        help="After a successful preflight, run concurrent 128-frame CPU/GPU tiles")
    parser.add_argument("--confirm-job-stopped", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or min(args.preflight_timeout_seconds,
                                args.tile_timeout_seconds) <= 0:
        parser.error("threads and timeouts must be positive")
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"trial=error type={type(error).__name__} detail={error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
