"""Isolated CPU-producer/GPU-consumer AudioSR conditioner scheduling trial.

Baseline prepares four windows before opening one GPU conditioner session.
Scanner opens that same single-model worker early and feeds it ready windows.
This tests one dependency edge, not the full DDIM/VAE/vocoder pipeline.
"""

from __future__ import annotations
import experiment_paths

import argparse
import json
from pathlib import Path
import subprocess
import struct
import sys
import time
from types import SimpleNamespace

import numpy as np

from audio_sr_parallel_tile_trial import _stop_tree


def _fixture_equal(left: Path, right: Path) -> bool:
    with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
        return set(a.files) == set(b.files) and all(
            np.array_equal(a[key], b[key]) for key in a.files)


def _load_trial_float_wav(path: Path, expected_samples: int):
    """Read Audacity's saved IEEE-float handoff without TorchCodec/FFmpeg.

    This is deliberately limited to the validated 48 kHz stereo float32
    fixture. Exact fixture comparison below guards against input drift.
    """
    import torch
    fmt = None
    payload = None
    with path.open("rb") as stream:
        header = stream.read(12)
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
            raise ValueError(f"Not a RIFF/WAVE handoff: {path}")
        while True:
            chunk = stream.read(8)
            if not chunk:
                break
            if len(chunk) != 8:
                raise ValueError(f"Truncated WAV chunk header: {path}")
            name, size = struct.unpack("<4sI", chunk)
            if size > path.stat().st_size:
                raise ValueError(f"Invalid WAV chunk length: {path}")
            if name == b"fmt ":
                raw = stream.read(size)
                if len(raw) < 16:
                    raise ValueError(f"Truncated WAV format: {path}")
                fmt = struct.unpack("<HHIIHH", raw[:16])
            elif name == b"data":
                if size != expected_samples * 2 * 4:
                    raise ValueError(f"Unexpected WAV sample count: {path}")
                payload = stream.read(size)
                if len(payload) != size:
                    raise ValueError(f"Truncated WAV data: {path}")
            else:
                stream.seek(size, 1)
            if size & 1:
                stream.seek(1, 1)
    if fmt != (3, 2, 48000, 48000 * 8, 8, 32) or payload is None:
        raise ValueError(f"Unexpected saved float WAV format: {path}")
    samples = np.frombuffer(payload, dtype="<f4").reshape(expected_samples, 2)
    if not np.isfinite(samples).all():
        raise ValueError(f"Nonfinite saved float WAV: {path}")
    return torch.from_numpy(np.ascontiguousarray(samples.T))


def _reference_fixtures(work_dir: Path, count: int) -> list[Path]:
    roots = list(work_dir.glob("stage-reuse-512-*/"))
    if len(roots) != 1:
        raise ValueError("Expected one saved 5.12-second stage-reuse group")
    paths = [roots[0] / f"channel_00_chunk_{index:05d}" for index in range(count)]
    for path in paths:
        if not (path / "conditioner_fixture.npz").is_file() or not (path / "condition.npy").is_file():
            raise FileNotFoundError(f"Incomplete conditioner reference: {path}")
    return paths


def _start_worker(args, arm: Path, sources: list[Path]):
    manifest = arm / "manifest.json"
    manifest.write_text(json.dumps({"items": [
        {"fixture": str(arm / f"window_{index:02d}" / "conditioner_fixture.npz"),
         "output": str(arm / f"window_{index:02d}" / "condition.npy")}
        for index in range(len(sources))]}, indent=2) + "\n", encoding="utf-8")
    command = [str(args.gpu_python), str(Path(__file__).with_name(
        "audio_sr_scanner_conditioner_worker.py")),
        "--manifest", str(manifest), "--model", str(args.model),
        "--confirm-gpu-risk"]
    log_path = arm / "gpu_worker.log"
    log = log_path.open("w", encoding="utf-8")
    try:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   cwd=Path(__file__).parent)
    except BaseException:
        log.close()
        raise
    return process, log, log_path


def _prepare_one(args, runner, wav, mel_basis, manifest: dict, arm: Path,
                 index: int, reference: Path) -> float:
    chunk_samples = manifest["chunk_samples"]
    start = index * (chunk_samples - manifest["overlap_samples"])
    segment = wav[0, start:min(start + chunk_samples, wav.shape[-1])]
    destination = arm / f"window_{index:02d}"
    started = time.perf_counter()
    item = runner._prepare_stage_reuse_item(
        segment, mel_basis, chunk_samples, manifest["seed"] + index, destination)
    elapsed = time.perf_counter() - started
    if not _fixture_equal(item["fixture"], reference / "conditioner_fixture.npz"):
        raise ValueError(f"Prepared fixture differs from saved job window {index}")
    print(f"trial=prepared arm={arm.name} window={index} seconds={elapsed:.3f}",
          flush=True)
    return elapsed


def _arm(args, runner, wav, mel_basis, manifest: dict, references: list[Path],
         name: str, scanner: bool) -> dict:
    arm = args.output_dir / name
    arm.mkdir()
    started = time.perf_counter()
    preparation = []
    handle = None
    try:
        if scanner:
            handle = _start_worker(args, arm, references)
        for index, reference in enumerate(references):
            preparation.append(_prepare_one(args, runner, wav, mel_basis, manifest,
                                            arm, index, reference))
        if not scanner:
            handle = _start_worker(args, arm, references)
        process, log, log_path = handle
        try:
            code = process.wait(timeout=300)
        finally:
            _stop_tree(process)
            log.close()
        if code:
            raise RuntimeError(f"GPU conditioner failed; see {log_path}")
    finally:
        if handle is not None:
            process, log, _ = handle
            _stop_tree(process)
            if not log.closed:
                log.close()
    wall_seconds = round(time.perf_counter() - started, 3)
    comparisons = []
    for index, reference in enumerate(references):
        candidate = np.load(arm / f"window_{index:02d}" / "condition.npy",
                            allow_pickle=False)
        saved = np.load(reference / "condition.npy", allow_pickle=False)
        if candidate.shape != saved.shape or not np.isfinite(candidate).all():
            raise ValueError("Invalid conditioner output")
        diff = candidate.astype(np.float64) - saved.astype(np.float64)
        comparisons.append({"window": index,
                            "exact": bool(np.array_equal(candidate, saved)),
                            "rmse": float(np.sqrt(np.mean(diff * diff))),
                            "max_abs_difference": float(np.max(np.abs(diff)))})
    return {"wall_seconds": wall_seconds,
            "preparation_seconds": [round(value, 3) for value in preparation],
            "comparisons_vs_saved_job": comparisons,
            "gpu_log": str(arm / "gpu_worker.log")}


def run(args: argparse.Namespace) -> int:
    if not args.confirm_job_stopped or not args.confirm_gpu_risk:
        raise ValueError("Close Audacity and confirm the isolated GPU trial")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a fresh output directory: {args.output_dir}")
    manifest = json.loads((args.work_dir / "run.json").read_text(encoding="utf-8"))
    if (manifest.get("sample_rate") != 48000 or manifest.get("channels") != 2
            or manifest.get("chunk_samples") != 245760
            or manifest.get("overlap_samples") != 4800
            or manifest.get("samples", 0) < 4 * 245760 - 3 * 4800):
        raise ValueError("Expected a completed, multi-window stereo 5.12 s job")
    input_path = Path(manifest["input"])
    if (not input_path.is_file()
            or input_path.stat().st_size != manifest.get("input_size")
            or input_path.stat().st_mtime_ns != manifest.get("input_mtime_ns")):
        raise ValueError("Saved job input identity changed")
    for path in (args.gpu_python, args.model):
        if not path.is_file():
            raise FileNotFoundError(path)
    references = _reference_fixtures(args.work_dir, 4)
    # Import the original front-end mapping only in the production Python env.
    import torch
    import audio_sr_runner as runner

    torch.set_num_threads(1)
    wav = _load_trial_float_wav(input_path, manifest["samples"])
    mel_basis = runner.load_mel_basis(Path(manifest["models"]))
    args.output_dir.mkdir(parents=True)
    report = {"status": "started", "production_modified": False,
              "scope": "four real CPU-prepared windows and one persistent GPU conditioner model",
              "source_job": str(args.work_dir)}
    try:
        arms = (("scanner", True), ("barrier", False)) if args.scanner_first else (
            ("barrier", False), ("scanner", True))
        for name, scanner in arms:
            print(f"trial=arm-start name={name}", flush=True)
            report[name] = _arm(args, runner, wav, mel_basis, manifest,
                                references, name, scanner)
            print(f"trial=arm-complete name={name} "
                  f"seconds={report[name]['wall_seconds']:.3f}", flush=True)
        between_arms = []
        for index in range(len(references)):
            barrier = np.load(args.output_dir / "barrier" / f"window_{index:02d}"
                              / "condition.npy", allow_pickle=False)
            scanned = np.load(args.output_dir / "scanner" / f"window_{index:02d}"
                              / "condition.npy", allow_pickle=False)
            difference = barrier.astype(np.float64) - scanned.astype(np.float64)
            row = {"window": index,
                   "exact": bool(np.array_equal(barrier, scanned)),
                   "rmse": float(np.sqrt(np.mean(difference * difference))),
                   "max_abs_difference": float(np.max(np.abs(difference)))}
            between_arms.append(row)
            if row["rmse"] > 1e-4 or row["max_abs_difference"] > 0.005:
                raise ValueError(f"Scanner changed conditioner output on window {index}")
        report["scanner_vs_barrier"] = between_arms
        report["speedup"] = round(
            report["barrier"]["wall_seconds"] / report["scanner"]["wall_seconds"], 3)
        report["status"] = "measured"
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["status"] == "measured" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-python", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--confirm-job-stopped", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    parser.add_argument("--scanner-first", action="store_true",
                        help="Reverse the two arms to expose warm-cache/order effects")
    args = parser.parse_args()
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"trial=error type={type(exc).__name__} detail={exc}",
              file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
