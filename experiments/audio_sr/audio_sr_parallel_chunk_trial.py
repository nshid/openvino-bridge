"""Opt-in full 10.24-second mono vocoder trial: one CPU tile, seven GPU tiles.

The input tensors and CPU reference checkpoints are read-only. Trial checkpoints
are written to a separate directory and can be resumed after a failed worker.
This script does not enable GPU processing in Audacity.
"""

from __future__ import annotations
import experiment_paths

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

from audio_sr_parallel_tile_trial import (
    _compare, _contained, _launch, _read_waveform, _wait_parallel,
)


TILE_FRAMES = 128
TILE_SAMPLES = TILE_FRAMES * 480
TILE_STARTS = tuple(range(0, 1024, TILE_FRAMES))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(args: argparse.Namespace) -> dict:
    checkpoint = args.checkpoint.stat()
    generator = args.generator_source.stat()
    return {
        "source": str(args.work_dir.resolve()),
        "decoded_sha256": _sha256(args.work_dir / "decoded.npz"),
        "prepared_sha256": _sha256(args.work_dir / "prepared.npz"),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_size": checkpoint.st_size,
        "checkpoint_mtime_ns": checkpoint.st_mtime_ns,
        "generator_source": str(args.generator_source.resolve()),
        "generator_size": generator.st_size,
        "generator_mtime_ns": generator.st_mtime_ns,
        "cpu_python": str(args.cpu_python.resolve()),
        "gpu_python": str(args.gpu_python.resolve()),
        "cpu_tile_starts": [0],
        "gpu_tile_starts": list(TILE_STARTS[1:]),
        "threads": args.threads,
    }


def _prepare(args: argparse.Namespace) -> None:
    if not args.confirm_job_stopped:
        raise ValueError("Stop the Audacity AudioSR job before passing --confirm-job-stopped")
    for name in ("decoded.npz", "prepared.npz"):
        if not (args.work_dir / name).is_file():
            raise FileNotFoundError(args.work_dir / name)
    for label, path in (("CPU Python", args.cpu_python), ("GPU Python", args.gpu_python),
                        ("checkpoint", args.checkpoint), ("generator source", args.generator_source)):
        if not path.is_file():
            raise FileNotFoundError(f"{label}: {path}")
    if args.cpu_python.resolve() == args.gpu_python.resolve():
        raise ValueError("CPU and GPU Python environments must differ")
    if (args.output_dir / "vocoder_full_mono.npz").exists():
        raise ValueError("This full-chunk trial is already complete; choose a new output directory")
    if (_contained(args.output_dir, args.work_dir)
            or _contained(args.work_dir, args.output_dir)
            or any(".audiosr-work" in part.lower() for part in args.output_dir.resolve().parts)):
        raise ValueError("Trial output must be separate from production AudioSR work")
    for index in range(8):
        _read_waveform(args.work_dir / f"vocoder_tile_{index:03d}.npz", TILE_SAMPLES)
    identity = _identity(args)
    manifest = args.output_dir / "trial_manifest.json"
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        if not args.resume or not manifest.is_file():
            raise ValueError("Use a fresh empty output directory, or --resume for this trial")
        if json.loads(manifest.read_text(encoding="utf-8")) != identity:
            raise ValueError("Trial identity changed; refusing to reuse tile checkpoints")
        print(f"trial=resume validated_manifest={manifest}", flush=True)
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")


def _command(args: argparse.Namespace, backend: str) -> list[str]:
    python = args.cpu_python if backend == "cpu" else args.gpu_python
    starts = [0] if backend == "cpu" else list(TILE_STARTS[1:])
    command = [str(python), str(experiment_paths.runtime_file("audio_sr_hybrid_vocoder_probe.py")),
               "--checkpoint", str(args.checkpoint), "--work-dir", str(args.work_dir),
               "--backend", backend, "--threads", str(args.threads),
               "--tile-count", str(TILE_FRAMES), "--tile-context", "64",
               "--tile-starts", *(str(start) for start in starts),
               "--tile-output-dir", str(args.output_dir / "tiles"),
               "--timeout-seconds", str(args.timeout_seconds),
               "--min-free-gib", str(args.min_free_gib),
               "--min-running-free-gib", str(args.min_running_free_gib)]
    if backend == "directml":
        command.extend(("--generator-source", str(args.generator_source)))
    return command


def _write_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def run(args: argparse.Namespace) -> int:
    _prepare(args)
    attempt = 1
    while (args.output_dir / f"report_attempt_{attempt:02d}.json").exists() \
            or (args.output_dir / f"cpu_attempt_{attempt:02d}.log").exists() \
            or (args.output_dir / f"gpu_attempt_{attempt:02d}.log").exists():
        attempt += 1
    report_path = args.output_dir / f"report_attempt_{attempt:02d}.json"
    cpu_log = args.output_dir / f"cpu_attempt_{attempt:02d}.log"
    gpu_log = args.output_dir / f"gpu_attempt_{attempt:02d}.log"
    trial_started = time.monotonic()
    cpu = _launch(_command(args, "cpu"), cpu_log)
    try:
        gpu = _launch(_command(args, "directml"), gpu_log)
    except BaseException:
        from audio_sr_parallel_tile_trial import _stop_tree
        _stop_tree(cpu[0])
        cpu[1].close()
        raise
    print(f"trial=parallel-chunk-start attempt={attempt} cpu_tiles=0 gpu_tiles=1..7 model_loads=one_per_worker",
          flush=True)
    results = _wait_parallel(cpu, gpu, args.timeout_seconds + 45)
    cpu_code, cpu_seconds = results["cpu"]
    gpu_code, gpu_seconds = results["gpu"]
    report = {"status": "workers_failed", "attempt": attempt,
              "cpu_exit_code": cpu_code,
              "gpu_exit_code": gpu_code, "cpu_wall_seconds": cpu_seconds,
              "gpu_wall_seconds": gpu_seconds,
              "parallel_wall_seconds": round(time.monotonic() - trial_started, 2),
              "tile_count": 8, "production_modified": False,
              "cpu_log": str(cpu_log), "gpu_log": str(gpu_log)}
    if cpu_code != 0 or gpu_code != 0:
        report["completed_tiles"] = [index for index in range(8) if
                                     (args.output_dir / "tiles" / f"vocoder_tile_{index:03d}.npz").is_file()]
        report["resume"] = "Run again with --resume after checking the worker logs"
        _write_report(report_path, report)
        return 1

    import numpy as np

    try:
        output_tiles = []
        reference_tiles = []
        comparisons = []
        for index in range(8):
            tile = _read_waveform(args.output_dir / "tiles" / f"vocoder_tile_{index:03d}.npz",
                                  TILE_SAMPLES)
            reference = _read_waveform(args.work_dir / f"vocoder_tile_{index:03d}.npz",
                                       TILE_SAMPLES)
            output_tiles.append(tile)
            reference_tiles.append(reference)
            comparisons.append({"tile": index, **_compare(tile, reference)})
        waveform = np.concatenate(output_tiles, axis=-1)
        cpu_reference = np.concatenate(reference_tiles, axis=-1)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        report.update({"status": "checkpoint_validation_failed", "error": str(error)})
        _write_report(report_path, report)
        return 1
    output = args.output_dir / "vocoder_full_mono.npz"
    pending = output.with_name(output.name + ".pending")
    try:
        with pending.open("wb") as stream:
            np.savez_compressed(stream, waveform=waveform)
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    report.update({"status": "passed", "output": str(output),
                   "full_waveform_shape": list(waveform.shape),
                   "vs_cpu_full_reference": _compare(waveform, cpu_reference),
                   "per_tile_comparisons": comparisons})
    _write_report(report_path, report)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cpu-python", type=Path, required=True)
    parser.add_argument("--gpu-python", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--generator-source", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=float, default=600)
    parser.add_argument("--min-free-gib", type=float, default=4)
    parser.add_argument("--min-running-free-gib", type=float, default=1.5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--confirm-job-stopped", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or any(not math.isfinite(value) or value <= 0 for value in
                               (args.timeout_seconds, args.min_free_gib,
                                args.min_running_free_gib)):
        parser.error("threads, timeout, and memory limits must be positive and finite")
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"trial=error type={type(error).__name__} detail={error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
