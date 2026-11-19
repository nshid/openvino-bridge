"""Bounded test of AudioSR's original HiFi-GAN vocoder.

Run with the Python environment that has ``audiosr`` installed.  The checkpoint
is read with memory mapping so diffusion weights need not be copied into RAM.
The production bridge uses the CPU default. Audacity can opt into the
experimental DirectML backend for independent vocoder tiles.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import sysconfig
import threading
import time
import traceback

from awake_clock import seconds as awake_seconds


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_ulong),
        ("memory_load", ctypes.c_ulong),
        ("total_physical", ctypes.c_ulonglong),
        ("available_physical", ctypes.c_ulonglong),
        ("total_page", ctypes.c_ulonglong),
        ("available_page", ctypes.c_ulonglong),
        ("total_virtual", ctypes.c_ulonglong),
        ("available_virtual", ctypes.c_ulonglong),
        ("available_extended_virtual", ctypes.c_ulonglong),
    ]


def _free_gib() -> float:
    if os.name != "nt":
        with open("/proc/meminfo", encoding="ascii") as source:
            for line in source:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024**2)
        raise OSError("MemAvailable is missing from /proc/meminfo")
    status = _MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return status.available_physical / (1024**3)


def _emit(message: str) -> None:
    print(message, flush=True)


def _inference_context(torch, backend: str):
    # DirectML's tensor subclass may set a version counter during a view or
    # convolution. Inference-mode tensors have no version counter; no_grad
    # still avoids autograd while retaining ordinary tensors.
    return torch.no_grad() if backend == "directml" else torch.inference_mode()


def _worker(args: argparse.Namespace) -> int:
    import numpy as np
    import torch

    initial_free_gib = _free_gib()
    minimum_free_gib = initial_free_gib
    peak_gpu_usage_bytes = 0
    model_ready_gpu_usage_bytes = 0
    gpu_adapter_name = None
    gpu_local_budget_bytes = 0

    def record_gpu_profile(after_tile: bool = False) -> None:
        nonlocal minimum_free_gib, peak_gpu_usage_bytes, model_ready_gpu_usage_bytes
        nonlocal gpu_adapter_name, gpu_local_budget_bytes
        if args.backend != "directml" or not args.profile_output:
            return
        minimum_free_gib = min(minimum_free_gib, _free_gib())
        try:
            from audio_sr_gpu_memory import query_video_memory

            index = args.directml_device_index if args.directml_device_index is not None else 0
            sample = query_video_memory(index)
            gpu_adapter_name = sample["adapter_name"]
            gpu_local_budget_bytes = sample["local_budget_bytes"]
            peak_gpu_usage_bytes = max(peak_gpu_usage_bytes,
                                       sample["local_process_usage_bytes"])
            if not after_tile and not model_ready_gpu_usage_bytes:
                model_ready_gpu_usage_bytes = sample["local_process_usage_bytes"]
        except (OSError, RuntimeError, ValueError) as exc:
            _emit(f"stage=gpu-vocoder-memory-unavailable reason={exc}")
            return
        profile = {
            "schema": 1,
            "adapter_name": gpu_adapter_name,
            "local_budget_bytes": gpu_local_budget_bytes,
            "local_process_max_sampled_bytes": peak_gpu_usage_bytes,
            "local_model_ready_bytes": model_ready_gpu_usage_bytes,
            "host_ram_draw_gib": max(0.0, initial_free_gib - minimum_free_gib),
            "checkpoint_size": args.checkpoint.stat().st_size,
            "after_tile": after_tile,
        }
        try:
            args.profile_output.parent.mkdir(parents=True, exist_ok=True)
            pending = args.profile_output.with_suffix(".json.pending")
            pending.write_text(json.dumps(profile), encoding="utf-8")
            os.replace(pending, args.profile_output)
            _emit(f"stage=gpu-vocoder-memory-profile after_tile={int(after_tile)} "
                  f"local_peak_bytes={peak_gpu_usage_bytes} "
                  f"ram_draw_gib={profile['host_ram_draw_gib']:.2f}")
        except OSError as exc:
            _emit(f"stage=gpu-vocoder-memory-profile-unavailable reason={exc}")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.backend == "directml":
        import torch_directml
        device = (torch_directml.device() if args.directml_device_index is None
                  else torch_directml.device(args.directml_device_index))
        try:
            adapter_index = (torch_directml.default_device()
                             if args.directml_device_index is None
                             else args.directml_device_index)
            raw_name = torch_directml.device_name(adapter_index)
            adapter_name = (raw_name.decode() if isinstance(raw_name, bytes)
                            else str(raw_name)).rstrip("\x00")
        except Exception:  # Optional adapter metadata must not abort inference.
            adapter_index = "unknown"
            adapter_name = "unknown"
        _emit(f"stage=directml-device-ready device={device} "
              f"adapter_index={adapter_index} adapter_name={adapter_name!r}")
    else:
        device = torch.device("cpu")
    _emit(f"stage=checkpoint-open free_gib={_free_gib():.2f}")
    started = time.monotonic()
    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", mmap=True, weights_only=True
    )
    state = checkpoint["state_dict"]
    prefix = "first_stage_model.vocoder."
    weights = {key[len(prefix):]: value for key, value in state.items()
               if key.startswith(prefix)}
    if not weights:
        raise RuntimeError("Checkpoint contains no first_stage_model.vocoder weights")
    weight_gib = sum(value.numel() * value.element_size()
                     for value in weights.values()) / (1024**3)
    _emit(
        f"stage=checkpoint-ready elapsed_seconds={time.monotonic() - started:.2f} "
        f"vocoder_tensors={len(weights)} vocoder_weight_gib={weight_gib:.2f} "
        f"free_gib={_free_gib():.2f}"
    )
    if args.inspect_only:
        return 0
    if _free_gib() < args.min_free_gib:
        raise RuntimeError(
            f"Available RAM is below {args.min_free_gib:.1f} GiB; vocoder test skipped"
        )

    started = time.monotonic()
    _emit("stage=generator-module-load-start")
    import importlib.util
    from types import SimpleNamespace

    # Import only the original generator.  audiosr/__init__.py eagerly imports
    # the entire diffusion pipeline, which can stall before inference begins.
    generator_source = args.generator_source or (
        Path(sysconfig.get_paths()["purelib"]) / "audiosr/hifigan/models.py"
    )
    if not generator_source.is_file():
        raise FileNotFoundError(generator_source)
    spec = importlib.util.spec_from_file_location("audiosr_hifigan_generator", generator_source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {generator_source}")
    generator_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator_module)
    config = SimpleNamespace(
        num_mels=256,
        upsample_rates=[6, 5, 4, 2, 2],
        upsample_kernel_sizes=[12, 10, 8, 4, 4],
        upsample_initial_channel=1536,
        resblock_kernel_sizes=[3, 7, 11, 15],
        resblock_dilation_sizes=[[1, 3, 5]] * 4,
    )
    _emit(f"stage=generator-module-ready elapsed_seconds={time.monotonic() - started:.2f}")

    started = time.monotonic()
    _emit("stage=model-create-start")
    model = generator_module.Generator(config)
    model.eval()
    model.remove_weight_norm()
    _emit(f"stage=model-created elapsed_seconds={time.monotonic() - started:.2f} free_gib={_free_gib():.2f}")
    expected = model.state_dict()
    missing = set(expected) - set(weights)
    unexpected = set(weights) - set(expected)
    wrong_shapes = [key for key in expected.keys() & weights.keys()
                    if tuple(expected[key].shape) != tuple(weights[key].shape)]
    if missing or unexpected or wrong_shapes:
        raise RuntimeError(
            f"Vocoder checkpoint mismatch: missing={len(missing)} "
            f"unexpected={len(unexpected)} wrong_shapes={wrong_shapes[:5]}"
        )
    model.load_state_dict(weights, strict=True)
    model.eval()
    if args.backend == "directml":
        _emit("stage=directml-model-transfer-start")
        model = model.to(device)
        _emit("stage=directml-model-transfer-complete")
    # Keep the loaded model resident across tiles, but release the CPU
    # checkpoint/state_dict references after its weights have been copied.
    # In particular, `expected` can retain pre-transfer CPU parameters.
    del expected, weights, state, checkpoint
    import gc
    gc.collect()
    _emit(
        f"stage=model-ready elapsed_seconds={time.monotonic() - started:.2f} "
        f"free_gib={_free_gib():.2f}"
    )
    record_gpu_profile()

    if args.wait_for_input:
        deadline = time.monotonic() + args.input_wait_seconds
        _emit(f"stage=waiting-for-input work_dir={args.work_dir}")
        while not all((args.work_dir / name).is_file()
                      for name in ("decoded.npz", "prepared.npz")):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Vocoder inputs not created in {args.work_dir}")
            if _free_gib() < args.min_running_free_gib:
                raise MemoryError("RAM fell below the running floor while waiting for vocoder input")
            time.sleep(0.25)

    with np.load(args.work_dir / "decoded.npz", allow_pickle=False) as packed:
        decoded = packed["decoded"]
    with np.load(args.work_dir / "prepared.npz", allow_pickle=False) as packed:
        lowpass_mel = packed["lowpass_mel"]
    if decoded.shape != (1, args.frames, 256) or lowpass_mel.shape != (args.frames, 256):
        raise ValueError(
            f"Unexpected mel shapes: decoded={decoded.shape} lowpass={lowpass_mel.shape}"
        )
    if not np.isfinite(decoded).all() or not np.isfinite(lowpass_mel).all():
        raise ValueError("Mel input contains NaN or infinity")

    # Match the low-band replacement in audio_sr_stage_probe.py exactly.
    if args.tile_count:
        # Use the same global low-band threshold for every tile.
        mel = torch.from_numpy(decoded.copy()).float()
        lowpass = torch.from_numpy(lowpass_mel.copy()).float()
    else:
        mel = torch.from_numpy(decoded[:, :args.frames, :].copy()).float()
        lowpass = torch.from_numpy(lowpass_mel[:args.frames].copy()).float()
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
    starts = args.tile_starts if args.tile_starts else [args.tile_start]

    def process_tile(tile_start: int) -> None:
        nonlocal minimum_free_gib, peak_gpu_usage_bytes
        if args.tile_count:
            begin = max(0, tile_start - args.tile_context)
            end = min(args.frames, tile_start + args.tile_count + args.tile_context)
        else:
            begin, end = 0, args.frames
        output_npz = (args.tile_output_dir / f"vocoder_tile_{tile_start // args.tile_count:03d}.npz"
                      if args.tile_starts else args.output_npz)
        if args.tile_starts and output_npz.is_file():
            with np.load(output_npz, allow_pickle=False) as saved:
                prior = saved["waveform"]
                if prior.shape != (1, 1, args.tile_count * 480) or prior.dtype != np.float32 \
                        or not np.isfinite(prior).all():
                    raise RuntimeError(f"Invalid existing tile checkpoint: {output_npz}")
            _emit(f"stage=tile-resume start={tile_start} checkpoint={output_npz}")
            return
        if _free_gib() < args.min_running_free_gib:
            _emit(f"stage=memory-stop before_tile={tile_start} free_gib={_free_gib():.2f}")
            raise MemoryError(f"Available RAM fell below {args.min_running_free_gib:.1f} GiB")
        vocoder_input = mel[:, begin:end, :].permute(0, 2, 1).contiguous()
        _emit(
            f"stage=inference-start shape={tuple(vocoder_input.shape)} "
            f"tile_start={tile_start} lowband_cutoff_mel={cutoff} "
            f"backend={args.backend} free_gib={_free_gib():.2f}"
        )
        _emit(f"stage=inference-context mode={'no_grad' if args.backend == 'directml' else 'inference_mode'}")
        started = time.monotonic()
        sample_stop = threading.Event()
        sampler = None
        if args.backend == "directml" and args.profile_output:
            def sample_while_inferencing() -> None:
                nonlocal minimum_free_gib, peak_gpu_usage_bytes
                from audio_sr_gpu_memory import query_video_memory

                while not sample_stop.wait(0.5):
                    try:
                        index = (args.directml_device_index
                                 if args.directml_device_index is not None else 0)
                        sample = query_video_memory(index)
                        peak_gpu_usage_bytes = max(peak_gpu_usage_bytes,
                                                   sample["local_process_usage_bytes"])
                        minimum_free_gib = min(minimum_free_gib, _free_gib())
                    except (OSError, RuntimeError, ValueError):
                        return
            sampler = threading.Thread(target=sample_while_inferencing, daemon=True)
            sampler.start()
        try:
            with _inference_context(torch, args.backend):
                waveform = model(vocoder_input.to(device))
                if args.backend == "directml":
                    # Readback synchronizes GPU work before recording elapsed time.
                    waveform = waveform.cpu()
        finally:
            sample_stop.set()
            if sampler is not None:
                sampler.join(timeout=2)
        elapsed = time.monotonic() - started
        expected_length = (end - begin) * 480
        if waveform.ndim != 3 or tuple(waveform.shape[:2]) != (1, 1):
            raise RuntimeError(f"Unexpected waveform shape: {tuple(waveform.shape)}")
        raw_length = waveform.shape[-1]
        if raw_length < expected_length or raw_length > expected_length + 32:
            raise RuntimeError(
                f"Unexpected vocoder length: actual={raw_length} nominal={expected_length}"
            )
        if not torch.isfinite(waveform).all():
            raise RuntimeError("Vocoder waveform contains NaN or infinity")
        if args.tile_count:
            left = (tile_start - begin) * 480
            right = left + args.tile_count * 480
            waveform = waveform[:, :, left:right].contiguous()
            if waveform.shape != (1, 1, args.tile_count * 480):
                raise RuntimeError(f"Invalid vocoder tile output: {tuple(waveform.shape)}")
            _emit(f"stage=tile-trim start={tile_start} count={args.tile_count} "
                  f"context={args.tile_context} samples={waveform.shape[-1]}")
        peak = float(waveform.abs().max())
        rms = float(waveform.square().mean().sqrt())
        _emit(
            f"stage=inference-complete elapsed_seconds={elapsed:.2f} "
            f"tile_start={tile_start} samples={raw_length} nominal_samples={expected_length} "
            f"extra_samples={raw_length - expected_length} peak={peak:.6f} rms={rms:.6f} "
            f"free_gib={_free_gib():.2f}"
        )
        if args.output:
            import soundfile as sf

            args.output.parent.mkdir(parents=True, exist_ok=True)
            sf.write(args.output, waveform[0, 0].numpy(), 48000, subtype="FLOAT")
            _emit(f"stage=write-complete path={args.output}")
        if output_npz:
            output_npz.parent.mkdir(parents=True, exist_ok=True)
            pending = output_npz.with_name(output_npz.name + ".pending")
            try:
                with pending.open("wb") as destination:
                    np.savez_compressed(destination, waveform=waveform.numpy())
                pending.replace(output_npz)
            finally:
                pending.unlink(missing_ok=True)
            _emit(f"stage=checkpoint-write-complete path={output_npz}")
        record_gpu_profile(after_tile=True)
    if args.shared_model_threads == 1:
        for tile_start in starts:
            try:
                process_tile(tile_start)
            except MemoryError:
                return 125
    else:
        _emit(f"stage=shared-model-trial threads={args.shared_model_threads} tiles={len(starts)}")
        with ThreadPoolExecutor(max_workers=args.shared_model_threads) as pool:
            futures = [pool.submit(process_tile, tile_start) for tile_start in starts]
            for future in as_completed(futures):
                try:
                    future.result()
                except MemoryError:
                    return 125
    return 0


def _supervise(args: argparse.Namespace) -> int:
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not args.inspect_only and not args.wait_for_input:
        for name in ("decoded.npz", "prepared.npz"):
            if not (args.work_dir / name).is_file():
                raise FileNotFoundError(args.work_dir / name)
    available = _free_gib()
    _emit(f"stage=preflight free_gib={available:.2f} threads={args.threads}")
    if available < args.min_free_gib:
        _emit(f"stage=memory-stop free_gib={available:.2f} "
              f"required_gib={args.min_free_gib:.2f} action=wait-before-retry")
        return 125

    command = [sys.executable, str(Path(__file__).resolve()), "--worker",
               "--checkpoint", str(args.checkpoint), "--work-dir", str(args.work_dir),
               "--frames", str(args.frames), "--threads", str(args.threads),
               "--min-free-gib", str(args.min_free_gib),
               "--backend", args.backend]
    if args.generator_source:
        command.extend(("--generator-source", str(args.generator_source)))
    if args.profile_output:
        command.extend(("--profile-output", str(args.profile_output)))
    if args.directml_device_index is not None:
        command.extend(("--directml-device-index", str(args.directml_device_index)))
    if args.inspect_only:
        command.append("--inspect-only")
    if args.wait_for_input:
        command.extend(("--wait-for-input", "--input-wait-seconds",
                        str(args.input_wait_seconds)))
    if args.output:
        command.extend(("--output", str(args.output)))
    if args.output_npz:
        command.extend(("--output-npz", str(args.output_npz)))
    if args.tile_starts:
        command.extend(("--tile-starts", *(str(start) for start in args.tile_starts),
                        "--tile-output-dir", str(args.tile_output_dir)))
    if args.production_tile_output:
        command.append("--production-tile-output")
    if args.shared_model_threads != 1:
        command.extend(("--shared-model-threads", str(args.shared_model_threads),
                        "--confirm-shared-model-risk"))
    if args.tile_count:
        command.extend(("--tile-start", str(args.tile_start),
                        "--tile-count", str(args.tile_count),
                        "--tile-context", str(args.tile_context)))
    environment = os.environ.copy()
    environment.update({"OMP_NUM_THREADS": str(args.threads),
                        "MKL_NUM_THREADS": str(args.threads),
                        "OPENBLAS_NUM_THREADS": str(args.threads)})
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env=environment,
    )
    lines: queue.Queue[str] = queue.Queue()

    def read_output() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            lines.put(line.rstrip("\r\n"))

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    started = awake_seconds()
    next_heartbeat = started + args.heartbeat_seconds
    while True:
        now = awake_seconds()
        if now - started >= args.timeout_seconds:
            _emit(f"stage=timeout elapsed_seconds={now - started:.1f} action=kill-worker")
            process.kill()
            process.wait(timeout=5)
            return 124
        available = _free_gib()
        if available < args.min_running_free_gib:
            _emit(f"stage=memory-stop free_gib={available:.2f} action=kill-worker")
            process.kill()
            process.wait(timeout=5)
            return 125
        try:
            line = lines.get(timeout=min(1.0, max(0.1, next_heartbeat - now)))
            _emit(line)
        except queue.Empty:
            pass
        if awake_seconds() >= next_heartbeat:
            _emit(
                f"heartbeat elapsed_seconds={awake_seconds() - started:.1f} "
                f"free_gib={_free_gib():.2f}"
            )
            next_heartbeat = awake_seconds() + args.heartbeat_seconds
        if process.poll() is not None:
            reader.join(timeout=2)
            while not lines.empty():
                _emit(lines.get_nowait())
            _emit(f"stage=worker-exit code={process.returncode}")
            return process.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "directml"), default="cpu",
                        help="Experimental DirectML probe; production uses CPU")
    parser.add_argument("--directml-device-index", type=int,
                        help="Explicit DirectML adapter index; default uses the DirectML-selected adapter")
    parser.add_argument("--generator-source", type=Path,
                        help="Path to audiosr/hifigan/models.py for an isolated DirectML venv")
    parser.add_argument("--profile-output", type=Path,
                        help="Optional measured GPU/host memory profile for a future preload decision")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--output-npz", type=Path,
                        help="Write stage-compatible waveform checkpoint for postprocess")
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--tile-start", type=int, default=0)
    parser.add_argument("--tile-starts", type=int, nargs="+",
                        help="Experimental persistent worker: ordered tile starts")
    parser.add_argument("--tile-output-dir", type=Path,
                        help="Experimental per-tile checkpoint directory")
    parser.add_argument("--production-tile-output", action="store_true",
                        help="Allow the bridge runner to checkpoint tiles in its own work directory")
    parser.add_argument("--wait-for-input", action="store_true",
                        help="Preload the model before decoded/prepared inputs are ready")
    parser.add_argument("--input-wait-seconds", type=float, default=10800)
    parser.add_argument("--shared-model-threads", type=int, default=1,
                        help="Experimental: submit separate tiles concurrently through one DirectML model")
    parser.add_argument("--confirm-shared-model-risk", action="store_true",
                        help="Acknowledge that concurrent DirectML model calls may hang the GPU driver")
    parser.add_argument("--tile-count", type=int, default=0)
    parser.add_argument("--tile-context", type=int, default=64)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--timeout-seconds", type=float, default=120)
    parser.add_argument("--heartbeat-seconds", type=float, default=10)
    parser.add_argument("--min-free-gib", type=float, default=4)
    parser.add_argument("--min-running-free-gib", type=float, default=1.5)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.frames < 1 or args.frames > 1024 or args.threads < 1:
        parser.error("frames must be 1..1024 and threads must be positive")
    if args.tile_count and (args.tile_start < 0 or args.tile_count < 1
                            or args.tile_start + args.tile_count > args.frames
                            or args.tile_context < 0 or args.tile_context > 256):
        parser.error("invalid vocoder tile range/context")
    if args.tile_starts and (args.tile_count != 128 or not args.tile_output_dir
                            or args.output or args.output_npz
                            or len(set(args.tile_starts)) != len(args.tile_starts)
                            or any(start < 0 or start >= args.frames or start % 128
                                   for start in args.tile_starts)):
        parser.error("tile-starts require distinct 128-frame starts, --tile-output-dir, and no other output")
    if args.tile_starts and args.production_tile_output and (
            args.tile_output_dir.resolve() != args.work_dir.resolve()):
        parser.error("production tile output must equal the input work directory")
    if args.tile_starts and not args.production_tile_output and (
            args.tile_output_dir.resolve() == args.work_dir.resolve()
            or args.work_dir.resolve() in args.tile_output_dir.resolve().parents
            or any(".audiosr-work" in part.lower()
                   for part in args.tile_output_dir.resolve().parts)):
        parser.error("persistent tile checkpoints must be outside production AudioSR work")
    if args.shared_model_threads not in (1, 2):
        parser.error("shared-model-threads must be 1 or 2")
    if args.shared_model_threads > 1 and (
            args.backend != "directml" or not args.tile_starts
            or len(args.tile_starts) < 2 or args.production_tile_output
            or not args.confirm_shared_model_risk):
        parser.error("shared-model trial requires DirectML, at least two trial tiles, "
                     "a separate output directory, and --confirm-shared-model-risk")
    if args.timeout_seconds <= 0 or args.heartbeat_seconds <= 0 or args.input_wait_seconds <= 0:
        parser.error("timeout and heartbeat must be positive")
    if args.directml_device_index is not None and (
            args.backend != "directml" or args.directml_device_index < 0):
        parser.error("--directml-device-index requires DirectML and a nonnegative index")
    return _worker(args) if args.worker else _supervise(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        _emit(f"stage=error type={type(exc).__name__} detail={exc}")
        traceback.print_exc(file=sys.stdout)
        raise SystemExit(1)
