"""Experimental Linux GPU AudioSR worker using the upstream PyTorch model."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch

from audio_sr_float_wav import write_float32
from audio_sr_gpu_device import gpu_device


RATE = 48_000
WINDOW = 491_520  # 10.24 seconds, matching the OpenVINO bridge window
OVERLAP = 4_800
SEED_SCHEDULE = "same_seed_each_window_v1"
RMS_POLICY = "intel-per-channel-window-pre-crossfade-v1"


def _load_model(model_name: str, checkpoint: Path | None, device: torch.device):
    from audiosr import pipeline

    original_load = pipeline.torch.load
    downloader = pipeline.download_checkpoint

    def load_checkpoint(*args, **kwargs):
        # Deserializing directly to a GPU duplicates the complete model there.
        # AudioSR 0.0.7 also passes a DirectML device that torch.load rejects.
        # Keep checkpoint tensors file-backed on CPU while load_state_dict
        # copies them into the model. Legacy non-ZIP checkpoints cannot use mmap.
        if kwargs.get("map_location") == device:
            kwargs["map_location"] = "cpu"
            if args and zipfile.is_zipfile(args[0]):
                kwargs["mmap"] = True
            print(f"stage=upstream-checkpoint-load-start mmap={int(bool(kwargs.get('mmap')))}",
                  flush=True)
        started = time.perf_counter()
        result = original_load(*args, **kwargs)
        print(f"stage=upstream-checkpoint-load-complete seconds={time.perf_counter() - started:.2f}",
              flush=True)
        return result

    if checkpoint is not None:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        # Current upstream build_model accepts ckpt_path but overwrites it with
        # download_checkpoint(model_name). Redirect only this one model load to
        # the explicitly supplied local checkpoint; restore the function after.
        pipeline.download_checkpoint = lambda _name: str(checkpoint)
    pipeline.torch.load = load_checkpoint
    try:
        if checkpoint is not None:
            model = pipeline.build_model(ckpt_path=str(checkpoint),
                                         device=device,
                                         model_name=model_name)
        else:
            print("stage=upstream-checkpoint source=upstream-cache-or-download", flush=True)
            model = pipeline.build_model(device=device,
                                         model_name=model_name)
    finally:
        pipeline.download_checkpoint = downloader
        pipeline.torch.load = original_load
    return model, pipeline.super_resolution


def _output_array(output, required: int) -> np.ndarray:
    if isinstance(output, torch.Tensor):
        output = output.detach().cpu().numpy()
    values = np.asarray(output, dtype=np.float32).reshape(-1)
    if len(values) < required or not np.isfinite(values).all():
        raise RuntimeError("Upstream AudioSR produced a short or non-finite waveform")
    return values[:required]


def _rms_match(source: np.ndarray, result: np.ndarray) -> np.ndarray:
    source_rms = float(np.sqrt(np.mean(source.astype(np.float64) ** 2)))
    result_rms = float(np.sqrt(np.mean(result.astype(np.float64) ** 2)))
    if source_rms <= 1e-12:
        return np.zeros_like(result)
    if result_rms <= 1e-12:
        return result
    return result * (source_rms / result_rms)


def _starts(length: int) -> list[int]:
    starts = [0]
    while starts[-1] + WINDOW < length:
        starts.append(starts[-1] + WINDOW - OVERLAP)
    return starts


def _window_seed(seed: int, index: int) -> int:
    """Use the Windows bridge seed contract for every window."""
    del index
    return int(seed)


def _fade(start: int, length: int, total: int) -> np.ndarray:
    fade = np.ones(length, dtype=np.float64)
    width = min(OVERLAP, length)
    if start:
        fade[:width] *= np.linspace(0, 1, width, endpoint=False)
    if start + length < total:
        fade[-width:] *= np.linspace(1, 0, width, endpoint=False)
    return fade


def run(args) -> None:
    device, name = gpu_device(args.device)
    print(f"stage=upstream-gpu-ready provider={args.device} name={name}", flush=True)
    if args.window_seconds not in ("auto", "10.24"):
        raise ValueError("Upstream PyTorch GPU currently supports 10.24-second windows")
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    audio, rate = sf.read(args.input, dtype="float32", always_2d=True)
    if audio.shape[1] not in (1, 2) or not len(audio):
        raise ValueError("AudioSR expects nonempty mono or stereo input")
    if not np.isfinite(audio).all():
        raise ValueError("Input audio contains non-finite samples")
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        audio = resample_poly(audio, RATE // divisor, rate // divisor, axis=0).astype(np.float32)
    channels = np.ascontiguousarray(audio.T)
    print("stage=upstream-model-load-start bridge_progress=0.08", flush=True)
    model, infer = _load_model(args.model_variant, args.checkpoint, device)
    print("stage=upstream-model-load-complete bridge_progress=0.10", flush=True)
    starts = _starts(channels.shape[1])
    total = len(starts) * len(channels)
    accum = np.zeros(channels.shape, dtype=np.float64)
    weights = np.zeros(channels.shape[1], dtype=np.float64)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "checkpoint_schema": 3,
        "backend": "upstream-pytorch",
        "model_variant": args.model_variant,
        "input": str(args.input.resolve()),
        "output": str(args.output.resolve()),
        "samples": int(channels.shape[1]),
        "channels": int(channels.shape[0]),
        "sample_rate": RATE,
        "device": args.device,
        "steps": args.steps,
        "guidance": args.guidance,
        "seed": args.seed,
        "seed_schedule": SEED_SCHEDULE,
        "output_rms": args.output_rms,
        "rms_policy": RMS_POLICY if args.output_rms == "intel-per-channel" else "off",
        "window_seconds": WINDOW / RATE,
        "chunk_samples": WINDOW,
        "overlap_samples": OVERLAP,
        "window_count": len(starts),
        "precision": "upstream-pytorch-default",
        "status": "running",
    }
    (args.output.parent / "run.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="upstream-audiosr-", dir=args.output.parent) as folder:
        folder = Path(folder)
        completed = 0
        for index, start in enumerate(starts):
            valid = min(WINDOW, channels.shape[1] - start)
            fade = _fade(start, valid, channels.shape[1])
            weights[start:start + valid] += fade
            for channel in range(len(channels)):
                completed += 1
                print(f"channel={channel + 1}/{len(channels)} chunk={index + 1}/{len(starts)} "
                      f"status=starting stage=upstream-window-start bridge_progress={0.10 + 0.80 * (completed - 1) / total:.5f}",
                      flush=True)
                source = channels[channel, start:start + valid]
                input_wav = folder / f"channel_{channel}_window_{index}.wav"
                sf.write(input_wav, source, RATE, subtype="FLOAT")
                began = time.perf_counter()
                raw = infer(model, str(input_wav), seed=_window_seed(args.seed, index),
                            ddim_steps=args.steps, guidance_scale=args.guidance)
                result = _output_array(raw, valid)
                if args.output_rms == "intel-per-channel":
                    result = _rms_match(source, result)
                accum[channel, start:start + valid] += result * fade
                print(f"channel={channel + 1}/{len(channels)} chunk={index + 1}/{len(starts)} "
                      f"status=completed seconds={time.perf_counter() - began:.2f} "
                      f"completed={completed}/{total} provider={args.device} "
                      f"bridge_progress={0.10 + 0.80 * completed / total:.5f}", flush=True)
        if np.any(weights <= 0):
            raise RuntimeError("AudioSR window assembly left uncovered samples")
        result = (accum / weights).astype(np.float32)
        if not np.isfinite(result).all():
            raise RuntimeError("AudioSR output contains non-finite samples")
        temporary = folder / "output.wav"
        write_float32(temporary, result, RATE)
        os.replace(temporary, args.output)
    manifest["status"] = "complete"
    manifest["output_size"] = args.output.stat().st_size
    (args.output.parent / "run.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"stage=output-complete path={args.output} provider={args.device} "
          f"channels={len(channels)} samples={result.shape[1]}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", type=Path)  # Common bridge command contract.
    parser.add_argument("--model-variant", choices=("basic", "speech"), default="basic")
    parser.add_argument("--device", choices=("CUDA", "ROCM", "DML"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=3.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-rms", choices=("off", "intel-per-channel"), default="intel-per-channel")
    parser.add_argument("--window-seconds", choices=("auto", "10.24"), default="auto")
    parser.add_argument("--vocoder-backend")
    parser.add_argument("--low-memory", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume:
        parser.error("Upstream PyTorch GPU jobs do not yet support checkpoint resume")
    if args.threads < 1 or not 1 <= args.steps <= 100 or not 1 <= args.guidance <= 10:
        parser.error("threads, steps, or guidance are out of range")
    torch.set_num_threads(args.threads)
    run(args)


if __name__ == "__main__":
    main()
