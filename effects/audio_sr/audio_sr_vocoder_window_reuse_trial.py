"""Isolated two-window DirectML vocoder model-reuse benchmark.

Reads completed AudioSR checkpoints and writes only to a fresh trial directory.
One worker/model processes windows sequentially; there are no concurrent GPU
calls. The cold comparison uses the same worker with one window per process.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

from audio_sr_hybrid_vocoder_probe import _free_gib
from audio_sr_parallel_tile_trial import _compare, _read_waveform, _stop_tree, _validate_paths


TILE_FRAMES = 128
CONTEXT_FRAMES = 64
SAMPLES_PER_FRAME = 480


def _load_model(args):
    import torch
    import torch_directml

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = torch_directml.device(args.adapter_index)
    start = time.monotonic()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True,
                            weights_only=True)
    state = checkpoint["state_dict"]
    prefix = "first_stage_model.vocoder."
    weights = {key[len(prefix):]: value for key, value in state.items()
               if key.startswith(prefix)}
    if not weights:
        raise ValueError("Checkpoint lacks vocoder weights")
    spec = importlib.util.spec_from_file_location("audiosr_hifigan_generator",
                                                  args.generator_source)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load AudioSR generator definition")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = SimpleNamespace(
        num_mels=256, upsample_rates=[6, 5, 4, 2, 2],
        upsample_kernel_sizes=[12, 10, 8, 4, 4],
        upsample_initial_channel=1536,
        resblock_kernel_sizes=[3, 7, 11, 15],
        resblock_dilation_sizes=[[1, 3, 5]] * 4,
    )
    model = module.Generator(config).eval()
    model.remove_weight_norm()
    expected = model.state_dict()
    if set(expected) != set(weights) or any(
            expected[key].shape != weights[key].shape for key in expected):
        raise ValueError("Vocoder model and checkpoint differ")
    model.load_state_dict(weights, strict=True)
    model = model.eval().to(device)
    del checkpoint, state, weights, expected
    import gc
    gc.collect()
    print(f"trial=model-ready seconds={time.monotonic() - start:.2f} "
          f"free_ram_gib={_free_gib():.2f}", flush=True)
    return torch, model, device


def _mel_for_window(torch, source: Path, allow_short_tail: bool = False):
    import numpy as np

    with np.load(source / "decoded.npz", allow_pickle=False) as data:
        decoded = data["decoded"].copy()
    with np.load(source / "prepared.npz", allow_pickle=False) as data:
        lowpass_mel = data["lowpass_mel"].copy()
    if (decoded.dtype != np.float32 or decoded.ndim != 3
            or decoded.shape[0] != 1 or decoded.shape[2] != 256
            or decoded.shape[1] not in ((128, 256, 512) if allow_short_tail else (256, 512))
            or lowpass_mel.shape != decoded.shape[1:]
            or not np.isfinite(decoded).all() or not np.isfinite(lowpass_mel).all()):
        raise ValueError(f"Invalid saved mel tensors in {source}")
    mel = torch.from_numpy(decoded).float()
    lowpass = torch.from_numpy(lowpass_mel).float()
    energy = torch.exp(lowpass).sum(dim=0).cumsum(dim=0)
    total = float(energy[-1])
    cutoff = 256
    if np.isfinite(total) and total > 1e-12:
        threshold = total * 0.985
        for index in range(1, energy.numel() + 1):
            if float(energy[-index]) < threshold:
                cutoff = max(0, energy.numel() - index)
                break
    mel[:, :, :cutoff] = lowpass[None, :, :cutoff]
    return mel


def _gpu_guard(index: int, reserve_mib: int) -> dict:
    from audio_sr_gpu_memory import query_video_memory

    sample = query_video_memory(index)
    budget = sample["local_budget_bytes"]
    usage = sample["local_process_usage_bytes"]
    if budget <= 0 or usage + reserve_mib * 1024**2 >= budget:
        raise MemoryError(f"GPU local budget guard: usage={usage} budget={budget}")
    return {"local_usage_bytes": usage, "local_budget_bytes": budget}


class _GpuForwardSampler:
    """Opt-in DXGI samples from the same process during one vocoder forward pass."""

    def __init__(self, adapter_index: int, interval_ms: int):
        self.adapter_index = adapter_index
        self.interval_seconds = interval_ms / 1000
        self.stop_event = threading.Event()
        self.samples = []
        self.error = None
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.started = time.monotonic()

    def _poll(self):
        from audio_sr_gpu_memory import query_video_memory

        while not self.stop_event.is_set():
            try:
                sample = query_video_memory(self.adapter_index)
                self.samples.append({
                    "elapsed_seconds": round(time.monotonic() - self.started, 4),
                    "local_usage_bytes": sample["local_process_usage_bytes"],
                    "local_budget_bytes": sample["local_budget_bytes"],
                    "nonlocal_usage_bytes": sample["nonlocal_process_usage_bytes"],
                })
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                break
            self.stop_event.wait(self.interval_seconds)

    def start(self):
        self.thread.start()

    def finish(self) -> dict:
        self.stop_event.set()
        self.thread.join(timeout=3)
        return {
            "samples": self.samples,
            "telemetry_error": self.error,
            "peak_local_usage_bytes": max(
                (row["local_usage_bytes"] for row in self.samples), default=None),
            "minimum_local_headroom_bytes": min(
                (row["local_budget_bytes"] - row["local_usage_bytes"]
                 for row in self.samples), default=None),
        }


def _record_allocation(args, row: dict) -> None:
    with (args.output_dir / "gpu_allocation_trace.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def _render_window(args, torch, model, device, source: Path, destination: Path):
    import numpy as np

    mel = _mel_for_window(torch, source, getattr(args, "allow_short_tail", False))
    frames = mel.shape[1]
    tile_frames = args.tile_frames
    destination.mkdir(parents=True)
    timings = []
    for start in range(0, frames, tile_frames):
        if _free_gib() < args.min_running_free_gib:
            raise MemoryError("System RAM below running floor")
        before = _gpu_guard(args.adapter_index, args.gpu_reserve_mib)
        begin = max(0, start - CONTEXT_FRAMES)
        end = min(frames, start + tile_frames + CONTEXT_FRAMES)
        value = mel[:, begin:end, :].permute(0, 2, 1).contiguous()
        began = time.monotonic()
        sampler = (_GpuForwardSampler(args.adapter_index, args.gpu_sample_ms)
                   if args.gpu_memory_diagnostics else None)
        if sampler:
            args._last_conv_module["name"] = None
            sampler.start()
        try:
            with torch.no_grad():
                waveform = model(value.to(device)).cpu()
        except Exception as exc:
            if sampler:
                _record_allocation(args, {
                    "window": source.name, "tile": start // tile_frames,
                    "context_frames": end - begin, "before": before,
                    "status": "forward_failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "last_conv_module": args._last_conv_module["name"],
                    **sampler.finish(),
                })
            raise
        allocation = sampler.finish() if sampler else None
        elapsed = time.monotonic() - began
        nominal = (end - begin) * SAMPLES_PER_FRAME
        if (waveform.ndim != 3 or tuple(waveform.shape[:2]) != (1, 1)
                or not nominal <= waveform.shape[-1] <= nominal + 32
                or not torch.isfinite(waveform).all()):
            raise ValueError(f"Invalid vocoder output for {source} tile {start}")
        left = (start - begin) * SAMPLES_PER_FRAME
        kept_frames = min(tile_frames, frames - start)
        waveform = waveform[:, :, left:left + kept_frames * SAMPLES_PER_FRAME].contiguous()
        if waveform.shape != (1, 1, kept_frames * SAMPLES_PER_FRAME):
            raise ValueError("Invalid trimmed tile shape")
        output = destination / f"vocoder_tile_{start // tile_frames:03d}.npz"
        with output.open("wb") as stream:
            np.savez_compressed(stream, waveform=waveform.numpy())
        after = _gpu_guard(args.adapter_index, args.gpu_reserve_mib)
        if allocation is not None:
            _record_allocation(args, {
                "window": source.name, "tile": start // tile_frames,
                "context_frames": end - begin, "before": before,
                "after": after, "status": "completed",
                "last_conv_module": args._last_conv_module["name"], **allocation,
            })
        timings.append(round(elapsed, 3))
        print(f"trial=tile-complete window={source.name} tile={start // tile_frames} "
              f"seconds={elapsed:.2f} local_usage_bytes={after['local_usage_bytes']} "
              f"local_budget_bytes={after['local_budget_bytes']}", flush=True)
        del value, waveform
    return {"window": source.name, "frames": frames, "tile_frames": tile_frames,
            "tile_seconds": timings,
            "gpu_before": before, "gpu_after": after}


def _worker(args):
    started = time.monotonic()
    if _free_gib() < args.min_start_free_gib:
        raise MemoryError("System RAM below start floor")
    torch, model, device = _load_model(args)
    hooks = []
    if args.gpu_memory_diagnostics:
        args._last_conv_module = {"name": None}
        for name, module in model.named_modules():
            if isinstance(module, (torch.nn.Conv1d, torch.nn.ConvTranspose1d)):
                hooks.append(module.register_forward_pre_hook(
                    lambda _module, _inputs, name=name: args._last_conv_module.update(name=name)))
    windows = []
    try:
        for index, source in enumerate(args.work_dirs):
            windows.append(_render_window(args, torch, model, device, source,
                                          args.output_dir / f"window_{index:02d}"))
    finally:
        for hook in hooks:
            hook.remove()
    (args.output_dir / "worker.json").write_text(
        json.dumps({"wall_seconds": round(time.monotonic() - started, 3),
                    "windows": windows}, indent=2) + "\n", encoding="utf-8")


def _phase(args, label: str, sources: list[Path]):
    output = args.output_dir / label
    output.mkdir()
    log_path = args.output_dir / f"{label}.log"
    command = [str(args.gpu_python), str(Path(__file__).resolve()), "--worker",
               "--work-dirs", *(str(source) for source in sources),
               "--output-dir", str(output), "--checkpoint", str(args.checkpoint),
               "--generator-source", str(args.generator_source),
               "--gpu-python", str(args.gpu_python),
               "--adapter-index", str(args.adapter_index),
               "--min-start-free-gib", str(args.min_start_free_gib),
               "--min-running-free-gib", str(args.min_running_free_gib),
               "--gpu-reserve-mib", str(args.gpu_reserve_mib),
               "--confirm-job-stopped", "--confirm-gpu-risk"]
    started = time.monotonic()
    minimum_free = _free_gib()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   cwd=Path(__file__).parent)
        try:
            while process.poll() is None:
                minimum_free = min(minimum_free, _free_gib())
                if minimum_free < args.min_running_free_gib:
                    raise MemoryError("System RAM below running floor")
                if time.monotonic() - started > args.timeout_seconds:
                    raise TimeoutError(f"{label} timed out")
                time.sleep(0.5)
            if process.returncode:
                raise RuntimeError(f"{label} exited {process.returncode}; see {log_path}")
        finally:
            _stop_tree(process)
    worker = json.loads((output / "worker.json").read_text(encoding="utf-8"))
    comparisons = []
    for index, source in enumerate(sources):
        for tile in range(worker["windows"][index]["frames"] // TILE_FRAMES):
            name = f"vocoder_tile_{tile:03d}.npz"
            candidate = _read_waveform(output / f"window_{index:02d}" / name,
                                       TILE_FRAMES * SAMPLES_PER_FRAME)
            reference = _read_waveform(source / name, TILE_FRAMES * SAMPLES_PER_FRAME)
            metric = _compare(candidate, reference)
            comparisons.append({"window": source.name, "tile": tile, **metric})
            if (metric["rmse"] > 1e-4 or metric["max_abs_difference"] > 0.005
                    or metric["correlation"] < 0.9999):
                raise ValueError(f"Output mismatch for {source.name} tile {tile}")
    return {"wall_seconds": round(time.monotonic() - started, 3),
            "minimum_free_ram_gib": round(minimum_free, 3),
            "worker": worker, "comparisons": comparisons, "log": str(log_path)}


def run(args):
    if not args.confirm_job_stopped or not args.confirm_gpu_risk:
        raise ValueError("Confirm the Audacity job is stopped and accept GPU risk")
    if len(args.work_dirs) != 2 or args.work_dirs[0].resolve() == args.work_dirs[1].resolve():
        raise ValueError("Choose two different saved 5.12-second window directories")
    if (args.adapter_index != 0 or args.timeout_seconds <= 0
            or not 0 < args.min_running_free_gib < args.min_start_free_gib
            or not 64 <= args.gpu_reserve_mib <= 512
            or any(not math.isfinite(value) for value in
                   (args.timeout_seconds, args.min_running_free_gib,
                    args.min_start_free_gib))):
        raise ValueError("Invalid timeout, memory floors, GPU reserve, or adapter")
    for source in args.work_dirs:
        _validate_paths(source, args.output_dir)
        for tile in range(4):
            if not (source / f"vocoder_tile_{tile:03d}.npz").is_file():
                raise FileNotFoundError(f"Missing reference tile {tile} in {source}")
    for path in (args.gpu_python, args.checkpoint, args.generator_source):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True)
    report = {"status": "started", "production_modified": False,
              "model_copies": {"fresh": 2, "reused": 1},
              "windows": [str(path) for path in args.work_dirs],
              "note": "Sequential reuse only; no concurrent GPU inference."}
    try:
        for label, sources in (("fresh_0", args.work_dirs[:1]),
                               ("fresh_1", args.work_dirs[1:]),
                               ("reused", args.work_dirs)):
            print(f"trial=phase-start name={label} windows={len(sources)}", flush=True)
            report[label] = _phase(args, label, sources)
            print(f"trial=phase-complete name={label} "
                  f"seconds={report[label]['wall_seconds']:.2f}", flush=True)
        fresh = report["fresh_0"]["wall_seconds"] + report["fresh_1"]["wall_seconds"]
        reused = report["reused"]["wall_seconds"]
        report["fresh_total_seconds"] = round(fresh, 3)
        report["reused_seconds"] = round(reused, 3)
        report["speedup"] = round(fresh / reused, 3)
        report["seconds_saved"] = round(fresh - reused, 3)
        report["status"] = "passed"
    except (OSError, ValueError, RuntimeError, TimeoutError, MemoryError) as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n",
                                                  encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["status"] == "passed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # The supervisor requires two windows, but each cold child receives only one.
    parser.add_argument("--work-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-python", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--generator-source", type=Path, required=True)
    parser.add_argument("--adapter-index", type=int, default=0)
    parser.add_argument("--timeout-seconds", type=float, default=240)
    parser.add_argument("--min-start-free-gib", type=float, default=5.0)
    parser.add_argument("--min-running-free-gib", type=float, default=3.5)
    parser.add_argument("--gpu-reserve-mib", type=int, default=128)
    parser.add_argument("--tile-frames", type=int, choices=(64, 96, 128), default=128,
                        help="Isolated memory-shape test; production remains at 128")
    parser.add_argument("--allow-short-tail", action="store_true",
                        help="Isolated 1.28-second vocoder reuse gate")
    parser.add_argument("--gpu-memory-diagnostics", action="store_true",
                        help="Isolated worker: sample GPU usage during each forward pass")
    parser.add_argument("--gpu-sample-ms", type=int, default=100)
    parser.add_argument("--confirm-job-stopped", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.gpu_memory_diagnostics and not 50 <= args.gpu_sample_ms <= 1000:
        parser.error("GPU diagnostic sample interval must be 50..1000 ms")
    try:
        if args.worker:
            _worker(args)
            return 0
        return run(args)
    except (OSError, ValueError, RuntimeError, TimeoutError, MemoryError) as exc:
        print(f"trial=error type={type(exc).__name__} detail={exc}", file=sys.stderr,
              flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
