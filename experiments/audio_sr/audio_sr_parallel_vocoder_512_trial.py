"""Opt-in CPU+DirectML vocoder trial on a completed 512-frame DDIM comparison.

One CPU worker handles tile 0; one DirectML worker handles tiles 1..3. The
source tensors and CPU-only reference tiles are read-only. This trial never
modifies an Audacity effect or its production checkpoint directory.
"""

from __future__ import annotations
import experiment_paths

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

from audio_sr_ddpm_directml_probe import _free_ram_gib
from audio_sr_parallel_tile_trial import _compare, _contained, _launch, _read_waveform, _stop_tree


TILE_STARTS = (0, 128, 256, 384)
TILE_SAMPLES = 128 * 480


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, data: dict) -> None:
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(pending, path)


def _identity(args: argparse.Namespace) -> dict:
    root = args.trajectory_dir
    source = root / "gpu" / "vocoder_input"
    reference = root / "gpu" / "tiles"
    checkpoint_stat = args.checkpoint.stat()
    return {
        "trajectory_dir": str(root.resolve()),
        "decoded_sha256": _sha256(source / "decoded.npz"),
        "prepared_sha256": _sha256(source / "prepared.npz"),
        "fixture_sha256": _sha256(root / "fixture.npz"),
        "reference_sha256": [_sha256(reference / f"vocoder_tile_{i:03d}.npz") for i in range(4)],
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_size": checkpoint_stat.st_size,
        "checkpoint_mtime_ns": checkpoint_stat.st_mtime_ns,
        "generator_source": str(args.generator_source.resolve()),
        "generator_source_sha256": _sha256(args.generator_source),
        "cpu_python": str(args.cpu_python.resolve()),
        "gpu_python": str(args.gpu_python.resolve()),
        "assignments": {"cpu": [0], "gpu": [128, 256, 384]},
        "min_free_gib": args.min_free_gib,
    }


def _prepare(args: argparse.Namespace) -> dict:
    if not args.confirm_job_stopped or not args.confirm_gpu_risk:
        raise ValueError("Stop Audacity jobs and explicitly confirm GPU risk")
    root = args.trajectory_dir
    source = root / "gpu" / "vocoder_input"
    reference = root / "gpu" / "tiles"
    for path in (source / "decoded.npz", source / "prepared.npz",
                 root / "fixture.npz", root / "gpu_50step_5p12s.wav",
                 args.checkpoint, args.generator_source, args.cpu_python, args.gpu_python):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.cpu_python.resolve() == args.gpu_python.resolve():
        raise ValueError("CPU and DirectML workers require different Python environments")
    if _contained(args.output_dir, root) or _contained(root, args.output_dir):
        raise ValueError("Trial output must be separate from the reference directory")
    if any(".audiosr-work" in part.lower() for part in args.output_dir.resolve().parts):
        raise ValueError("Trial output cannot be in a production AudioSR work directory")
    for index in range(4):
        _read_waveform(reference / f"vocoder_tile_{index:03d}.npz", TILE_SAMPLES)
    with np.load(root / "fixture.npz", allow_pickle=False) as fixture:
        lowpass_wave = fixture["lowpass_wave"]
    if lowpass_wave.shape != (512 * 480,) or lowpass_wave.dtype != np.float32 \
            or not np.isfinite(lowpass_wave).all():
        raise ValueError("Invalid low-band waveform fixture")
    if args.min_free_gib < 3.5 or args.min_running_free_gib < 1.5:
        raise ValueError("RAM safety floor is too low for this trial")
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds < 60:
        raise ValueError("Timeout must be at least 60 seconds")
    identity = _identity(args)
    manifest = args.output_dir / "manifest.json"
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        if not args.resume or not manifest.is_file():
            raise ValueError("Use a fresh output directory, or pass --resume")
        if json.loads(manifest.read_text(encoding="utf-8")) != identity:
            raise ValueError("Trial inputs changed; refusing to reuse checkpoints")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _atomic_json(manifest, identity)
    return identity


def _command(args: argparse.Namespace, backend: str) -> list[str]:
    starts = [0] if backend == "cpu" else [128, 256, 384]
    python = args.cpu_python if backend == "cpu" else args.gpu_python
    command = [str(python), str(experiment_paths.runtime_file("audio_sr_hybrid_vocoder_probe.py")),
               "--checkpoint", str(args.checkpoint),
               "--work-dir", str(args.trajectory_dir / "gpu" / "vocoder_input"),
               "--backend", backend, "--threads", "1", "--frames", "512",
               "--tile-count", "128", "--tile-context", "64",
               "--tile-starts", *(str(start) for start in starts),
               "--tile-output-dir", str(args.output_dir / "tiles"),
               "--timeout-seconds", str(args.timeout_seconds),
               "--min-free-gib", str(args.min_free_gib),
               "--min-running-free-gib", str(args.min_running_free_gib)]
    if backend == "directml":
        command.extend(("--generator-source", str(args.generator_source)))
    return command


def _wait_guarded(cpu: tuple, gpu: tuple, args: argparse.Namespace) -> dict:
    jobs = {"cpu": cpu, "gpu": gpu}
    results = {}
    minimum_free = float("inf")
    started = time.monotonic()
    next_heartbeat = started + 15
    abort_reason = None
    try:
        while len(results) < 2:
            free = _free_ram_gib()
            minimum_free = min(minimum_free, free)
            if free < args.min_free_gib:
                abort_reason = f"RAM below {args.min_free_gib:.1f} GiB"
                break
            for name, (process, handle, launched) in jobs.items():
                if name in results:
                    continue
                code = process.poll()
                if code is None and time.monotonic() - launched > args.timeout_seconds + 45:
                    abort_reason = f"{name} exceeded timeout"
                    break
                if code is not None:
                    results[name] = {"exit_code": code,
                                     "wall_seconds": round(time.monotonic() - launched, 2)}
                    handle.close()
                    if code != 0:
                        abort_reason = f"{name} worker exited {code}"
                        break
            if abort_reason:
                break
            if time.monotonic() >= next_heartbeat:
                print(f"trial=heartbeat elapsed_seconds={time.monotonic() - started:.0f} "
                      f"free_ram_gib={free:.2f}", flush=True)
                next_heartbeat = time.monotonic() + 15
            time.sleep(0.5)
    finally:
        for process, handle, _ in jobs.values():
            _stop_tree(process)
            if not handle.closed:
                handle.close()
    for name, (process, _handle, launched) in jobs.items():
        results.setdefault(name, {"exit_code": process.returncode,
                                  "wall_seconds": round(time.monotonic() - launched, 2)})
    return {"workers": results, "minimum_free_ram_gib": round(minimum_free, 2),
            "abort_reason": abort_reason,
            "parallel_wall_seconds": round(time.monotonic() - started, 2)}


def _baseline_estimate(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    inference = [float(value) for value in
                 re.findall(r"stage=inference-complete elapsed_seconds=([0-9.]+)", text)]
    loaded = re.search(r"stage=model-ready elapsed_seconds=([0-9.]+)", text)
    if len(inference) != 4 or loaded is None:
        return {"available": False, "reason": "No complete CPU-only vocoder log"}
    return {"available": True, "model_load_plus_tile_compute_seconds": round(
        float(loaded.group(1)) + sum(inference), 2),
        "note": "Computed from prior log, not a same-session wall-time baseline."}


def _finalize(args: argparse.Namespace, report: dict) -> None:
    import torch
    from audio_sr_runner import _postprocess_vocoder, _write_pcm24, read_pcm_wav

    reference_dir = args.trajectory_dir / "gpu" / "tiles"
    output_dir = args.output_dir / "tiles"
    candidate_tiles, reference_tiles, comparisons = [], [], []
    for index in range(4):
        filename = f"vocoder_tile_{index:03d}.npz"
        candidate = _read_waveform(output_dir / filename, TILE_SAMPLES)
        reference = _read_waveform(reference_dir / filename, TILE_SAMPLES)
        candidate_tiles.append(candidate)
        reference_tiles.append(reference)
        comparisons.append({"tile": index, "backend": "cpu" if index == 0 else "directml",
                            **_compare(candidate, reference)})
    waveform = np.concatenate(candidate_tiles, axis=-1)
    reference = np.concatenate(reference_tiles, axis=-1)
    with np.load(args.trajectory_dir / "fixture.npz", allow_pickle=False) as fixture:
        lowpass = torch.from_numpy(fixture["lowpass_wave"].copy())
    processed = _postprocess_vocoder(torch.from_numpy(waveform.reshape(-1)), lowpass)
    output = args.output_dir / "parallel_cpu_gpu_50step_5p12s.wav"
    _write_pcm24(output, processed)
    comparison, rate = read_pcm_wav(args.trajectory_dir / "gpu_50step_5p12s.wav")
    if rate != 48000 or comparison.shape != processed.shape:
        raise ValueError("CPU-only reference WAV has wrong rate or shape")
    report.update({"status": "passed", "per_tile_comparisons": comparisons,
                   "raw_waveform_vs_cpu_reference": _compare(waveform, reference),
                   "final_wav_vs_cpu_reference": _compare(processed.numpy(), comparison.numpy()),
                   "output_wav": str(output),
                   "reference_wav": str(args.trajectory_dir / "gpu_50step_5p12s.wav")})
    # Generous guardrails, not a perceptual quality metric. The user still
    # needs to listen before this path is considered for production.
    limits = {"minimum_correlation": 0.999,
              "maximum_tile_absolute_difference": 0.005,
              "maximum_wav_absolute_difference": 0.005}
    report["comparison_limits"] = limits
    if any(row["correlation"] < limits["minimum_correlation"] or
           row["max_abs_difference"] > limits["maximum_tile_absolute_difference"]
           for row in comparisons) or (
            report["final_wav_vs_cpu_reference"]["correlation"] < limits["minimum_correlation"]
            or report["final_wav_vs_cpu_reference"]["max_abs_difference"] >
            limits["maximum_wav_absolute_difference"]):
        report["status"] = "quality_mismatch"


def run(args: argparse.Namespace) -> int:
    identity = _prepare(args)
    attempt = 1
    while any((args.output_dir / f"{name}_attempt_{attempt:02d}.log").exists()
              for name in ("cpu", "gpu")):
        attempt += 1
    cpu_log = args.output_dir / f"cpu_attempt_{attempt:02d}.log"
    gpu_log = args.output_dir / f"gpu_attempt_{attempt:02d}.log"
    report_path = args.output_dir / f"report_attempt_{attempt:02d}.json"
    report = {"status": "running", "attempt": attempt, "identity": identity,
              "cpu_log": str(cpu_log), "gpu_log": str(gpu_log),
              "cpu_only_baseline": _baseline_estimate(args.trajectory_dir / "gpu_vocoder.log"),
              "production_modified": False,
              "note": "One GPU model/session, one CPU model, independent tiles. GPU VRAM telemetry unavailable."}
    cpu = _launch(_command(args, "cpu"), cpu_log)
    try:
        gpu = _launch(_command(args, "directml"), gpu_log)
    except BaseException:
        _stop_tree(cpu[0])
        cpu[1].close()
        raise
    print("trial=parallel-start cpu_tile=0 gpu_tiles=1..3", flush=True)
    report.update(_wait_guarded(cpu, gpu, args))
    if report["abort_reason"] is None and all(
            value["exit_code"] == 0 for value in report["workers"].values()):
        try:
            _finalize(args, report)
        except Exception as error:
            report.update({"status": "validation_failed", "error": str(error)})
    else:
        report["status"] = "workers_failed"
        report["resume"] = "Inspect worker logs, then rerun with --resume and the same trial directory"
    baseline = report["cpu_only_baseline"]
    if baseline.get("available") and report["parallel_wall_seconds"] > 0:
        report["rough_speedup_vs_prior_cpu_compute"] = round(
            baseline["model_load_plus_tile_compute_seconds"] /
            report["parallel_wall_seconds"], 3)
        report["speedup_caveat"] = (
            "Prior CPU-only compute was from a different run; compare repeated "
            "same-session wall times before claiming production speedup.")
    _atomic_json(report_path, report)
    print(json.dumps({key: value for key, value in report.items() if key != "identity"},
                     indent=2), flush=True)
    print(f"trial=report path={report_path}", flush=True)
    return 0 if report["status"] == "passed" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cpu-python", type=Path, required=True)
    parser.add_argument("--gpu-python", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--generator-source", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=900)
    parser.add_argument("--min-free-gib", type=float, default=3.5)
    parser.add_argument("--min-running-free-gib", type=float, default=1.5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--confirm-job-stopped", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"trial=error type={type(error).__name__} detail={error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
