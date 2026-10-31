"""Isolated DirectML vocoder context-size A/B on one saved 5.12 s window.

Never changes Audacity, source checkpoints, or the installed model. A smaller
context is useful only if it is both faster and acceptably close at tile edges.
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
from types import SimpleNamespace
import wave

import numpy as np

from audio_sr_parallel_tile_trial import _compare, _read_waveform, _stop_tree, _validate_paths
from audio_sr_vocoder_window_reuse_trial import (
    SAMPLES_PER_FRAME, TILE_FRAMES, _gpu_guard, _load_model, _mel_for_window,
)
from audio_sr_hybrid_vocoder_probe import _free_gib


def tile_bounds(frames: int, tile_start: int, context: int) -> tuple[int, int, int, int]:
    if frames != 512 or tile_start not in range(0, frames, TILE_FRAMES):
        raise ValueError("Expected a 5.12-second window and a valid tile start")
    if not 0 <= context <= 64:
        raise ValueError("Context must be between 0 and 64 frames")
    begin = max(0, tile_start - context)
    end = min(frames, tile_start + TILE_FRAMES + context)
    left = (tile_start - begin) * SAMPLES_PER_FRAME
    return begin, end, left, TILE_FRAMES * SAMPLES_PER_FRAME


def _worker(args: argparse.Namespace) -> None:
    import torch

    if _free_gib() < args.min_start_free_gib:
        raise MemoryError("System RAM below start floor")
    loader = SimpleNamespace(checkpoint=args.checkpoint,
                             generator_source=args.generator_source,
                             adapter_index=args.adapter_index)
    torch, model, device = _load_model(loader)
    mel = _mel_for_window(torch, args.work_dir)
    if tuple(mel.shape) != (1, 512, 256):
        raise ValueError(f"Expected one 5.12-second mel window, got {tuple(mel.shape)}")
    report = {"production_modified": False, "contexts": {},
              "source": str(args.work_dir), "reference_context_frames": 64}
    for context in args.contexts:
        timings = []
        comparisons = []
        audio_tiles = []
        for tile_start in range(0, 512, TILE_FRAMES):
            if _free_gib() < args.min_running_free_gib:
                raise MemoryError("System RAM below running floor")
            before = _gpu_guard(args.adapter_index, args.gpu_reserve_mib)
            begin, end, left, count = tile_bounds(512, tile_start, context)
            value = mel[:, begin:end, :].permute(0, 2, 1).contiguous()
            started = time.monotonic()
            with torch.no_grad():
                generated = model(value.to(device)).cpu()
            elapsed = time.monotonic() - started
            if generated.ndim != 3 or tuple(generated.shape[:2]) != (1, 1):
                raise ValueError("Invalid vocoder output dimensions")
            if generated.shape[-1] < left + count or not torch.isfinite(generated).all():
                raise ValueError("Invalid vocoder output length or nonfinite values")
            kept = generated[:, :, left:left + count].contiguous().numpy()
            reference = _read_waveform(
                args.work_dir / f"vocoder_tile_{tile_start // TILE_FRAMES:03d}.npz", count)
            metric = _compare(kept, reference)
            audio_tiles.append(kept.copy())
            after = _gpu_guard(args.adapter_index, args.gpu_reserve_mib)
            comparisons.append({"tile": tile_start // TILE_FRAMES,
                                "input_frames": end - begin, **metric})
            timings.append(round(elapsed, 3))
            print(f"trial=context={context} tile={tile_start // TILE_FRAMES} "
                  f"seconds={elapsed:.2f} rmse={metric['rmse']:.8g} "
                  f"max_abs={metric['max_abs_difference']:.8g} "
                  f"local_usage_bytes={after['local_usage_bytes']} "
                  f"local_budget_bytes={after['local_budget_bytes']}", flush=True)
            del value, generated, kept
        audio = np.concatenate(audio_tiles, axis=-1).reshape(-1)
        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
        audio_path = args.output_dir / f"context_{context:02d}.wav"
        with wave.open(str(audio_path), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(48000)
            stream.writeframes(pcm.tobytes())
        report["contexts"][str(context)] = {
            "tile_seconds": timings, "inference_seconds": round(sum(timings), 3),
            "comparisons": comparisons, "gpu_before": before, "gpu_after": after,
            "audio": str(audio_path),
            "clipped_samples": int(np.count_nonzero(np.abs(audio) > 1.0)),
        }
    baseline = report["contexts"]["64"]
    if any(row["rmse"] > 1e-4 or row["max_abs_difference"] > 0.005
           for row in baseline["comparisons"]):
        raise ValueError("64-frame control does not reproduce saved vocoder tiles")
    for context in args.contexts:
        row = report["contexts"][str(context)]
        row["speedup_vs_64"] = round(
            baseline["inference_seconds"] / row["inference_seconds"], 3)
    report["status"] = "measured"
    (args.output_dir / "worker.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def run(args: argparse.Namespace) -> int:
    if not args.confirm_job_stopped or not args.confirm_gpu_risk:
        raise ValueError("Close Audacity and confirm the isolated GPU trial")
    if (args.adapter_index != 0 or 64 not in args.contexts
            or len(set(args.contexts)) != len(args.contexts)
            or any(context not in (64, 48, 32) for context in args.contexts)
            or not 0 < args.min_running_free_gib < args.min_start_free_gib
            or not 64 <= args.gpu_reserve_mib <= 512
            or not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0):
        raise ValueError("Invalid context, memory, adapter, or timeout settings")
    _validate_paths(args.work_dir, args.output_dir)
    for tile in range(4):
        if not (args.work_dir / f"vocoder_tile_{tile:03d}.npz").is_file():
            raise FileNotFoundError(f"Missing saved reference tile {tile}")
    for path in (args.gpu_python, args.checkpoint, args.generator_source):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True)
    log_path = args.output_dir / "worker.log"
    command = [str(args.gpu_python), str(Path(__file__).resolve()), "--worker",
               "--work-dir", str(args.work_dir), "--output-dir", str(args.output_dir),
               "--checkpoint", str(args.checkpoint),
               "--generator-source", str(args.generator_source),
               "--gpu-python", str(args.gpu_python),
               "--contexts", *(str(value) for value in args.contexts),
               "--adapter-index", str(args.adapter_index),
               "--min-start-free-gib", str(args.min_start_free_gib),
               "--min-running-free-gib", str(args.min_running_free_gib),
               "--gpu-reserve-mib", str(args.gpu_reserve_mib),
               "--confirm-job-stopped", "--confirm-gpu-risk"]
    start = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   cwd=Path(__file__).parent)
        try:
            while process.poll() is None:
                if _free_gib() < args.min_running_free_gib:
                    raise MemoryError("System RAM below running floor")
                if time.monotonic() - start > args.timeout_seconds:
                    raise TimeoutError("Vocoder context trial timed out")
                time.sleep(0.5)
        finally:
            _stop_tree(process)
    if process.returncode:
        raise RuntimeError(f"GPU worker exited {process.returncode}; see {log_path}")
    report = json.loads((args.output_dir / "worker.json").read_text(encoding="utf-8"))
    report["wall_seconds"] = round(time.monotonic() - start, 3)
    report["log"] = str(log_path)
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-python", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--generator-source", type=Path, required=True)
    parser.add_argument("--contexts", nargs="+", type=int, default=[64, 48, 32])
    parser.add_argument("--adapter-index", type=int, default=0)
    parser.add_argument("--min-start-free-gib", type=float, default=5.0)
    parser.add_argument("--min-running-free-gib", type=float, default=3.5)
    parser.add_argument("--gpu-reserve-mib", type=int, default=128)
    parser.add_argument("--timeout-seconds", type=float, default=360)
    parser.add_argument("--confirm-job-stopped", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.worker:
            _worker(args)
            return 0
        return run(args)
    except (OSError, ValueError, RuntimeError, TimeoutError, MemoryError) as exc:
        print(f"trial=error type={type(exc).__name__} detail={exc}",
              file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
