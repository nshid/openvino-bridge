"""Run Intel's OpenVINO AudioSR models outside Audacity.

The feature front-end and inference stages mirror Intel's Audacity port:
low-pass conditioning, guided DDIM latent sampling, then VAE decode, vocoder,
and low-frequency reconstruction. The unused VAE encode is skipped while its
random-number draw is preserved. Models are expected in
the Audacity ``openvino-models/audiosr`` layout.
"""
from __future__ import annotations

import argparse
import atexit
import ctypes
from dataclasses import dataclass, replace
import gc
import hashlib
import queue
import json
import math
import os
import subprocess
import sys
import threading
import tempfile
import time
import wave
from pathlib import Path

# Development sources keep the shared awake clock at the repository root;
# installed extension files place it beside this runner.
_source_root = Path(__file__).resolve().parents[2]
if (_source_root / "awake_clock.py").is_file():
    sys.path.insert(0, str(_source_root))

import numpy as np
import openvino as ov
import torch
import torchaudio
from awake_clock import seconds as awake_seconds
from patch_audiosr_groupnorm import replace_groupnorm
from openvino_device import (compile_with_cpu_fallback, device_available,
                             validate_device)
from audio_sr_gpu_vae import GPUVaeSettings, try_decode as try_gpu_vae_decode
from audio_sr_gpu_preload_queue import GPUPreloadQueue
from audio_sr_ddpm_directml_probe import short_window_validated as short_gpu_window_validated
from audio_sr_silence_policy import POLICY_NAME, classify_windows
from audio_sr_window_level import source_rms_gain
from audio_sr_condition_resample import exact_round_trip
from audio_sr_float_wav import write_float32


SAMPLE_RATE = 48_000
N_FFT = 2_048
HOP = 480
N_MELS = 256
CHUNK_SAMPLES = 491_520  # 10.24 seconds, the available IR's fixed shape
SHORT_CHUNK_SAMPLES = 245_760  # 5.12 seconds; Intel's OpenVINO port supports this reshape
MEL_FILE = "mel_24000_cpu.raw"  # librosa mel matrix: [256, 1025]
LATENT_SCALE = 0.3342401385307312  # AudioSR latent-diffusion checkpoint scale
BUTTERWORTH_QS = (0.5097956, 0.6013449, 0.8999762, 2.5629154)


def read_pcm_wav(path: Path, preserve_channels: bool = False):
    """Read integer PCM WAV without invoking FFmpeg/TorchCodec."""
    with wave.open(str(path), "rb") as reader:
        channels = reader.getnchannels()
        rate = reader.getframerate()
        width = reader.getsampwidth()
        frames = reader.readframes(reader.getnframes())

    if width == 2:
        data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        vals = raw[:, 0].astype(np.int32) | (raw[:, 1].astype(np.int32) << 8) | (raw[:, 2].astype(np.int32) << 16)
        vals = (vals ^ 0x800000) - 0x800000
        data = vals.astype(np.float32) / 8388608.0
    elif width == 4:
        data = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported PCM sample width {width * 8}-bit in {path}")

    if preserve_channels:
        data = data.reshape(-1, channels).T.copy()
    elif channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return torch.from_numpy(data.copy()), rate


def load_audio(path: Path, preserve_channels: bool = False) -> torch.Tensor:
    if path.suffix.lower() == ".wav":
        try:
            wav, rate = read_pcm_wav(path, preserve_channels=preserve_channels)
        except wave.Error:
            # Python's wave reader rejects IEEE-float WAV. TorchCodec/FFmpeg
            # handles float WAV while the fast path above avoids that dependency
            # for ordinary integer PCM files.
            wav, rate = torchaudio.load(str(path))
            if not preserve_channels:
                wav = wav.mean(dim=0)
    else:
        wav, rate = torchaudio.load(str(path))
        if not preserve_channels:
            wav = wav.mean(dim=0)
    if rate != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, rate, SAMPLE_RATE)
    wav = wav.float().contiguous()
    if wav.numel() == 0:
        raise ValueError(f"Input contains no audio samples: {path}")
    return wav


def _magnitude_stft(wav: torch.Tensor) -> torch.Tensor:
    """Return AudioSR magnitude STFT [frames, 1025]."""
    # AudioSR uses reflect padding of (n_fft - hop) / 2 and center=False.
    pad = (N_FFT - HOP) // 2
    padded = torch.nn.functional.pad(wav[None, None], (pad, pad), mode="reflect")[0, 0]
    window = torch.hann_window(N_FFT, dtype=torch.float32)
    spec = torch.stft(
        padded, N_FFT, HOP, N_FFT, window,
        center=False, normalized=False, onesided=True, return_complex=True,
    ).abs()
    return spec.transpose(0, 1).contiguous()


def _features(wav: torch.Tensor, mel_basis: torch.Tensor, gpu_mel_helper=None):
    """Return AudioSR log-mel [frames, 256] and magnitude STFT [frames, 1025]."""
    stft = _magnitude_stft(wav)
    spec = stft.transpose(0, 1)
    log_mel = gpu_mel_helper.project(mel_basis, spec) if gpu_mel_helper else None
    if log_mel is None:
        mel = mel_basis @ spec
        log_mel = torch.log(torch.clamp(mel, min=1e-5)).transpose(0, 1).contiguous()
    return log_mel, stft


def load_mel_basis(model_root: Path) -> torch.Tensor:
    path = model_root / MEL_FILE
    if not path.is_file():
        raise FileNotFoundError(f"AudioSR's trained mel-filterbank is missing: {path}")
    raw = np.fromfile(path, dtype="<f4")
    expected = N_MELS * (N_FFT // 2 + 1)
    if raw.size != expected:
        raise ValueError(f"{path} contains {raw.size} floats; expected {expected} for [256, 1025]")
    basis = torch.from_numpy(raw.copy()).reshape(N_MELS, N_FFT // 2 + 1)
    if not torch.isfinite(basis).all() or torch.count_nonzero(basis).item() == 0:
        raise ValueError(f"AudioSR mel-filterbank is invalid: {path}")
    return basis


def _spectral_cutoff(stft: torch.Tensor, percentile: float = 0.985) -> int:
    """Estimate the highest significant frequency bin (Intel port convention)."""
    energy = stft.abs().sum(dim=1).cumsum(dim=0)
    total = float(energy[-1])
    if not math.isfinite(total) or total <= 1e-12:
        return 1024
    threshold = total * percentile
    for i in range(1, energy.numel() + 1):
        if float(energy[-i]) < threshold:
            return max(0, energy.numel() - i)
    return 0


def _butterworth_lowpass(wav: torch.Tensor, cutoff_hz: float) -> torch.Tensor:
    """Zero-phase 8th-order Butterworth, matching the Audacity port closely."""
    cutoff_hz = min(max(cutoff_hz, 20.0), SAMPLE_RATE / 2 - 100.0)
    out = wav
    for q in BUTTERWORTH_QS:
        out = torchaudio.functional.lowpass_biquad(out, SAMPLE_RATE, cutoff_hz, Q=q)
    out = out.flip(0)
    for q in BUTTERWORTH_QS:
        out = torchaudio.functional.lowpass_biquad(out, SAMPLE_RATE, cutoff_hz, Q=q)
    return out.flip(0)


def _conditioning_resample_rate(cutoff_hz: float) -> int:
    """Use Intel's integer rate inferred from twice the spectral cutoff."""
    return max(2_000, min(SAMPLE_RATE, int(2.0 * cutoff_hz)))


def _lowpass_for_condition(wav: torch.Tensor, cutoff_hz: float) -> torch.Tensor:
    # The plugin filters, resamples down to the inferred bandwidth and back,
    # then filters again.  This reproduces that preparation without Audacity.
    target_rate = _conditioning_resample_rate(cutoff_hz)
    print(f"condition-resample requested_hz={int(cutoff_hz * 2)} applied_hz={target_rate}",
          flush=True)
    started = time.perf_counter()
    filtered = _butterworth_lowpass(wav, cutoff_hz)
    print(f"condition-filter-first seconds={time.perf_counter() - started:.2f}", flush=True)
    started = time.perf_counter()
    if target_rate == SAMPLE_RATE:
        up = filtered
    else:
        up = torch.from_numpy(exact_round_trip(
            filtered.contiguous().numpy().astype(np.float32, copy=False), target_rate))
    print(f"condition-resample-complete seconds={time.perf_counter() - started:.2f}", flush=True)
    started = time.perf_counter()
    out = _butterworth_lowpass(up, cutoff_hz)
    print(f"condition-filter-second seconds={time.perf_counter() - started:.2f}", flush=True)
    # Resampling down and back can round the output length by a few samples.
    # Keep the conditioning waveform aligned with the fixed-size model chunk.
    if out.numel() > wav.numel():
        out = out[:wav.numel()]
    elif out.numel() < wav.numel():
        out = torch.nn.functional.pad(out, (0, wav.numel() - out.numel()))
    return out.contiguous()


def _compile(core: ov.Core, path: Path, device: str, threads: int,
             lower_groupnorm: bool = False, frames: int = 1024, name: str = "",
             cache_dir: Path | None = None):
    model = core.read_model(path)
    if frames == 512:
        short_shapes = {
            "conditioner": [1, 512, 256],
            "ddpm": {"x_noisy": [1, 16, 64, 32], "t": [1],
                     "cond": [1, 16, 64, 32]},
            "post_quant_conv": [1, 16, 64, 32],
            "decoder": [1, 16, 64, 32],
            "vocoder": [1, 256, 512],
        }
        if name not in short_shapes:
            raise ValueError(f"No validated 5.12-second shape for {name}")
        model.reshape(short_shapes[name])
    elif frames != 1024:
        raise ValueError(f"Unsupported model window: {frames} frames")
    if lower_groupnorm:
        replaced = replace_groupnorm(model)
        print(f"lowered GroupNormalization nodes: {len(replaced)}", flush=True)
        if not replaced:
            raise RuntimeError(
                f"Expected GroupNormalization nodes in {path}, but none were found; "
                "refusing to silently compile an unpatched diffusion graph."
            )
        # Ensure all rewritten primitive nodes have valid inferred shapes and
        # types before handing the graph to the CPU plugin.
        model.validate_nodes_and_infer_types()
    config = {}
    # Some Intel GPU plugins reject NUM_STREAMS=1. Let the GPU choose its
    # default, while keeping the validated single-stream CPU setting.
    if device.upper().startswith("CPU"):
        config[ov.properties.num_streams()] = 1
        config[ov.properties.inference_num_threads()] = threads
    if name == "conditioner" and cache_dir is not None and device == "CPU":
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cached_config = {**config, "CACHE_DIR": str(cache_dir)}
            compiled = core.compile_model(model, device, cached_config)
            try:
                cache_hit = compiled.get_property("LOADED_FROM_CACHE")
            except (AttributeError, RuntimeError, TypeError):
                cache_hit = "unknown"
            print(f"stage=conditioner-cache-status loaded_from_cache={cache_hit}", flush=True)
            return compiled
        except (OSError, RuntimeError) as exc:
            print(f"stage=conditioner-cache-unavailable reason={type(exc).__name__}: {exc} "
                  "fallback=uncached-compile", flush=True)
    return core.compile_model(model, device, config)


def _model_paths(model_root: Path, variant: str = "basic"):
    if variant not in ("basic", "speech"):
        raise ValueError("AudioSR model variant must be basic or speech")
    return {
        "encoder": model_root / "audiosr_encoder.xml",
        "quant_conv": model_root / "quant_conv.xml",
        "post_quant_conv": model_root / "post_quant_conv.xml",
        "decoder": model_root / "audiosr_decoder.xml",
        "conditioner": model_root / "vae_feature_extract.xml",
        "ddpm": model_root / variant / "ddpm.xml",
        "vocoder": model_root / "vocoder.xml",
    }


def _short_window_model_identity(model_root: Path) -> dict:
    """Invalidate a short-window validation when any required model changes."""
    paths = _model_paths(model_root)
    identity = {}
    for name in ("conditioner", "ddpm", "post_quant_conv", "decoder"):
        xml = paths[name]
        for path in (xml, xml.with_suffix(".bin")):
            stat = path.stat()
            identity[str(path.resolve())] = [stat.st_size, stat.st_mtime_ns]
    return identity


def _short_window_validated(model_root: Path, report: Path) -> bool:
    try:
        saved = json.loads(report.read_text(encoding="utf-8"))
        return (saved.get("status") == "passed" and saved.get("frames") == 512
                and saved.get("device") == "CPU"
                and saved.get("openvino_version") == ov.get_version()
                and saved.get("model_identity") == _short_window_model_identity(model_root))
    except (OSError, ValueError, TypeError, KeyError):
        return False


def _fp32_short_window_validated(model_dir: Path, report_path: Path) -> tuple[bool, str]:
    """Bind short-window approval to the exact measured FP32 graph/checkpoints."""
    try:
        from audio_sr_fp32_ddpm_probe import verify as verify_fp32
        manifest = verify_fp32(model_dir)
        if manifest.get("window_seconds") != 5.12:
            return False, "fp32-model-window-mismatch"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        trajectory = json.loads((report_path.parent / "gpu_trajectory.json").read_text(encoding="utf-8"))
        final_path = report_path.parent / "gpu" / "step_050.npy"
        digest = hashlib.sha256(final_path.read_bytes()).hexdigest()
        last = trajectory["steps"][-1]
        if (report.get("status") != "passed" or trajectory.get("status") != "complete"
                or trajectory.get("precision") != "fp32"
                or Path(trajectory.get("model_dir", "")).resolve() != model_dir.resolve()
                or report.get("fixture_sha256") != trajectory.get("fixture_sha256")
                or trajectory.get("final_sha256") != digest
                or len(trajectory.get("steps", [])) != 50 or last.get("step") != 50
                or not math.isfinite(float(last["relative_rmse"]))
                or float(last["relative_rmse"]) >= 0.02
                or trajectory.get("node_provider_counts", {}).get("DmlExecutionProvider", 0) <= 0):
            return False, "fp32-trial-report-mismatch"
        return True, "validated-fp32-5.12-trajectory"
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError) as exc:
        return False, f"fp32-validation-unavailable:{type(exc).__name__}"


def _choose_chunk_samples(length: int, mode: str, gpu_ddpm: bool,
                          short_validated: bool,
                          short_gpu_validated: bool = False) -> int:
    if mode not in ("auto", "5.12", "10.24"):
        raise ValueError(f"Invalid window mode: {mode}")
    if mode == "5.12" and gpu_ddpm and not short_gpu_validated:
        raise ValueError("5.12-second DirectML DDPM needs a validated short ONNX model")
    if mode == "5.12" and not short_validated:
        raise ValueError("5.12-second models have not passed the short-window validation")
    if mode == "5.12" or (mode == "auto" and short_validated
                           and (not gpu_ddpm or short_gpu_validated)
                           and length <= SHORT_CHUNK_SAMPLES):
        return SHORT_CHUNK_SAMPLES
    return CHUNK_SAMPLES


TAIL_CHUNK_SAMPLES = 256 * HOP
TAIL128_CHUNK_SAMPLES = 128 * HOP


class ShortTailFallback(RuntimeError):
    """Retry this final chunk using the validated normal model window."""


def _short_tail_window(base_samples: int, start: int, total: int,
                       enabled: bool, preferred_frames: int = 256) -> int:
    """Use the smallest enabled final FP32 GPU shape, else the normal window."""
    remaining = total - start
    if not enabled or start == 0 or base_samples != SHORT_CHUNK_SAMPLES:
        return base_samples
    if preferred_frames == 128 and 0 < remaining <= TAIL128_CHUNK_SAMPLES:
        return TAIL128_CHUNK_SAMPLES
    if 0 < remaining <= TAIL_CHUNK_SAMPLES:
        return TAIL_CHUNK_SAMPLES
    return base_samples


def _needs_short_gpu_validation(mode: str, precision: str, length: int) -> bool:
    # FP32 auto mode always uses validated 5.12-second windows, even when the
    # selection spans several windows. FP16 auto mode only uses one for short input.
    return mode == "5.12" or (mode == "auto" and
                               (precision == "fp32" or length <= SHORT_CHUNK_SAMPLES))


class LazyModelSet:
    """Compile one graph on demand and release it after its last use."""

    def __init__(self, model_root: Path, device: str, threads: int,
                 frames: int = 1024, cache_dir: Path | None = None,
                 variant: str = "basic", require_gpu: bool = False):
        self.core = ov.Core()
        self.paths = _model_paths(model_root, variant)
        self.device = device
        self.threads = threads
        self.frames = frames
        self.cache_dir = cache_dir
        self.require_gpu = require_gpu
        self.loaded = {}

    def get(self, name: str):
        if name not in self.loaded:
            path = self.paths[name]
            if not path.is_file():
                raise FileNotFoundError(f"Required AudioSR model is missing: {path}")
            streams = "1" if self.device.upper().startswith("CPU") else "device-default"
            print(f"compiling {name} on demand (threads={self.threads}, streams={streams})...", flush=True)
            compile_started = time.perf_counter()
            compiled = compile_with_cpu_fallback(
                lambda target: _compile(
                    self.core, path, target, self.threads,
                    lower_groupnorm=(name == "ddpm"), frames=self.frames, name=name,
                    cache_dir=self.cache_dir),
                self.device, name, self.require_gpu)
            if name == "conditioner":
                print(f"stage=conditioner-compile-complete "
                      f"seconds={time.perf_counter() - compile_started:.2f} "
                      f"cache_requested={self.cache_dir is not None}", flush=True)
            self.loaded[name] = compiled
            print(
                f"compiled {name}: inputs={len(compiled.inputs)} outputs={len(compiled.outputs)}",
                flush=True,
            )
            _memory_note(f"compiled-{name}")
        return self.loaded[name]

    def release(self, name: str):
        if name in self.loaded:
            del self.loaded[name]
            gc.collect()
            print(f"released model={name}", flush=True)
            _memory_note(f"released-{name}")


def _memory_note(stage: str):
    """Log this process's working set and private commit on Windows, if readable."""
    if os.name != "nt":
        return

    class MemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(MemoryCounters), ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        counters = MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        ok = psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        if ok:
            gib = 1024 ** 3
            print(
                f"memory stage={stage} working_set_gib={counters.WorkingSetSize / gib:.2f} "
                f"private_commit_gib={counters.PrivateUsage / gib:.2f} "
                f"peak_working_set_gib={counters.PeakWorkingSetSize / gib:.2f}",
                flush=True,
            )
    except Exception as exc:
        print(f"memory stage={stage} unavailable={type(exc).__name__}: {exc}", flush=True)


def _release_model(models, name: str):
    if isinstance(models, LazyModelSet):
        models.release(name)


def _get_model(models, name: str):
    return models.get(name) if isinstance(models, LazyModelSet) else models[name]


def _sampler_generator_after_encode(seed: int, latent_shape: tuple[int, ...]) -> torch.Generator:
    """Preserve the original posterior draw before DDIM without VAE inference."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    torch.randn(latent_shape, generator=generator, dtype=torch.float32)
    return generator


def compile_models(model_root: Path, device: str, threads: int, low_memory: bool = False,
                   skip_vocoder: bool = False, frames: int = 1024,
                   cache_dir: Path | None = None, variant: str = "basic",
                   require_gpu: bool = False):
    if low_memory:
        print("low-memory mode: models compile on demand and release after last use", flush=True)
        return LazyModelSet(model_root, device, threads, frames, cache_dir, variant,
                            require_gpu)

    core = ov.Core()
    paths = _model_paths(model_root, variant)
    compiled = {}
    for name, path in paths.items():
        # AudioSR's sampler uses the encoded latent only for its known shape.
        # Preserve its RNG draw in enhance_chunk without compiling these graphs.
        if name in ("encoder", "quant_conv"):
            continue
        if name == "vocoder" and skip_vocoder:
            continue
        if not path.is_file():
            raise FileNotFoundError(f"Required AudioSR model is missing: {path}")
        streams = "1" if device.upper().startswith("CPU") else "device-default"
        print(f"compiling {name} (CPU threads/model={threads}, streams={streams})...", flush=True)
        compiled[name] = compile_with_cpu_fallback(
            lambda target: _compile(
                core, path, target, threads, lower_groupnorm=(name == "ddpm"),
                frames=frames, name=name, cache_dir=cache_dir),
            device, name, require_gpu)
        print(
            f"compiled {name}: inputs={len(compiled[name].inputs)} "
            f"outputs={len(compiled[name].outputs)}",
            flush=True,
        )
        _memory_note(f"compiled-{name}")
    return compiled


def _infer_one(model, value: np.ndarray) -> np.ndarray:
    result = model([np.ascontiguousarray(value, dtype=np.float32)])
    return np.asarray(result[model.output(0)])


def _infer_ddpm(model, x: torch.Tensor, t: int, cond: torch.Tensor) -> torch.Tensor:
    feed = {
        "x_noisy": np.ascontiguousarray(x.detach().cpu().numpy(), dtype=np.float32),
        "t": np.asarray([t], dtype=np.int64),
        "cond": np.ascontiguousarray(cond.detach().cpu().numpy(), dtype=np.float32),
    }
    result = model(feed)
    return torch.from_numpy(np.asarray(result[model.output(0)]).copy())


def _ddim_schedule(steps: int):
    """AudioSR's 1,000-step cosine v-prediction DDIM schedule (eta=1)."""
    if not 1 <= steps <= 100:
        raise ValueError("DDIM steps must be between 1 and 100")
    n = 1000
    t = (torch.arange(n + 1, dtype=torch.float64) / n) + 0.008
    alphas = torch.cos((t / (1 + 0.008)) * math.pi / 2).square()
    alphas = alphas / alphas[0]
    betas = 1 - alphas[1:] / alphas[:-1]
    alpha_bar = torch.cumprod(1 - betas, dim=0).float()
    stride = n // steps
    times = torch.arange(0, n, stride, dtype=torch.int64) + 1
    times = times.clamp(max=n - 1)
    selected = alpha_bar[times]
    previous = torch.cat((alpha_bar[:1], alpha_bar[times[:-1]]))
    sigma = torch.sqrt(torch.clamp((1 - previous) / (1 - selected) * (1 - selected / previous), min=0))
    return times, selected, previous, sigma


def _run_ddim(ddpm, cond: torch.Tensor, steps: int, guidance: float,
              generator: torch.Generator,
              progress_checkpoint: Path | None = None,
              resume: bool = False, progress=None):
    times, alpha_t, alpha_prev, sigmas = _ddim_schedule(steps)
    shape = tuple(cond.shape)
    if shape not in ((1, 16, 64, 32), (1, 16, 128, 32)):
        raise ValueError(f"Unsupported DDIM condition shape: {shape}")
    next_index = times.numel()
    if resume and progress_checkpoint is not None and progress_checkpoint.is_file():
        with np.load(progress_checkpoint, allow_pickle=False) as saved:
            saved_sample = saved["sample"]
            saved_state = saved["generator_state"]
            saved_next_index = saved["next_index"]
        if saved_sample.shape != shape or saved_sample.dtype != np.float32 \
                or not np.isfinite(saved_sample).all():
            raise RuntimeError(f"Invalid DDIM progress sample: {progress_checkpoint}")
        if saved_state.ndim != 1 or saved_state.dtype != np.uint8 \
                or saved_state.size == 0:
            raise RuntimeError(f"Invalid DDIM generator state: {progress_checkpoint}")
        if saved_next_index.shape != () or saved_next_index.dtype.kind not in "iu":
            raise RuntimeError(f"Invalid DDIM progress step: {progress_checkpoint}")
        next_index = int(saved_next_index)
        if not 0 <= next_index < times.numel():
            raise RuntimeError(f"DDIM progress step out of range: {next_index}")
        sample = torch.from_numpy(saved_sample.copy())
        generator.set_state(torch.from_numpy(saved_state.copy()))
        print(f"stage=resume-ddim completed_steps={times.numel() - next_index}/{times.numel()} "
              f"checkpoint={progress_checkpoint}", flush=True)
    else:
        sample = torch.randn(shape, generator=generator, dtype=torch.float32)
    uncond = torch.full_like(cond, -11.4981) if guidance != 1.0 else None

    for i in range(next_index - 1, -1, -1):
        timestep = int(times[i])
        v_cond = _infer_ddpm(ddpm, sample, timestep, cond)
        if uncond is not None:
            v_uncond = _infer_ddpm(ddpm, sample, timestep, uncond)
            v = v_uncond + guidance * (v_cond - v_uncond)
        else:
            v = v_cond

        at = alpha_t[i]
        ap = alpha_prev[i]
        sigma = sigmas[i]
        eps = at.sqrt() * v + (1 - at).sqrt() * sample
        pred_x0 = at.sqrt() * sample - (1 - at).sqrt() * v
        direction = torch.sqrt(torch.clamp(1 - ap - sigma.square(), min=0)) * eps
        noise = torch.randn(sample.shape, generator=generator, dtype=sample.dtype)
        sample = ap.sqrt() * pred_x0 + direction + sigma * noise
        if progress_checkpoint is not None:
            _atomic_npz(
                progress_checkpoint,
                sample=sample.detach().cpu().numpy().astype(np.float32, copy=False),
                generator_state=generator.get_state().numpy(),
                next_index=np.asarray(i, dtype=np.int32),
            )
        print(f"DDIM {times.numel() - i}/{times.numel()} (t={timestep})", flush=True)
        if progress:
            progress((times.numel() - i) / times.numel())
    return sample


def _postprocess_vocoder(waveform: torch.Tensor, lowpass_wave: torch.Tensor) -> torch.Tensor:
    """Restore low-frequency STFT bins and gently match their energy."""
    out = waveform.reshape(-1).float()
    original = lowpass_wave.reshape(-1).float()
    if out.numel() != original.numel():
        size = min(out.numel(), original.numel())
        out, original = out[:size], original[:size]
    window = torch.hann_window(N_FFT, dtype=torch.float32)
    stft_in = torch.stft(original, N_FFT, N_FFT // 4, N_FFT, window,
                         center=True, pad_mode="constant", return_complex=True)
    stft_out = torch.stft(out, N_FFT, N_FFT // 4, N_FFT, window,
                          center=True, pad_mode="constant", return_complex=True)
    cutoff = max(1, min(_spectral_cutoff(stft_in, 0.985), stft_in.shape[0] - 1))
    energy_in = stft_in[cutoff].abs().sum()
    energy_out = stft_out[cutoff].abs().sum().clamp_min(1e-12)
    ratio = torch.clamp(energy_in / energy_out, 0.8, 1.2)
    stft_out[:cutoff] = stft_in[:cutoff] / ratio
    out = torch.istft(stft_out, N_FFT, N_FFT // 4, N_FFT, window,
                      center=True, length=original.numel())
    peak = out.abs().max().clamp_min(1e-8)
    out = 0.5 * out / peak
    return out - out.mean()


@dataclass(frozen=True)
class HybridVocoderSettings:
    python: Path
    checkpoint: Path
    work_dir: Path
    threads: int
    timeout_seconds: float
    min_free_gib: float
    min_running_free_gib: float
    resume: bool
    tile_frames: int = 0
    frames: int = 1024
    gpu_python: Path | None = None
    gpu_generator_source: Path | None = None
    parallel_cpu_gpu: bool = False
    preloaded_gpu: object = None
    progress: object = None
    profile_output: Path | None = None


@dataclass(frozen=True)
class ExperimentalDirectMLDDPM:
    python: Path
    model_dir: Path
    precision: str = "fp16"
    min_free_gib: float = 3.5
    fallback_cpu: bool = False
    preloaded_gpu: object = None


@dataclass(frozen=True)
class ExperimentalDirectMLConditioner:
    python: Path
    model: Path
    min_free_gib: float = 3.5


@dataclass
class GPUPreload:
    process: subprocess.Popen
    lines: queue.Queue
    reader: threading.Thread


@dataclass
class GPUMelHelper:
    worker: GPUPreload
    work_dir: Path
    minimum_free_gib: float = 4.0
    sequence: int = 0
    disabled: bool = False

    def project(self, basis: torch.Tensor, spec: torch.Tensor) -> torch.Tensor | None:
        if self.disabled:
            return None
        try:
            if self.worker.process.poll() is not None or _available_physical_gib() < self.minimum_free_gib:
                raise RuntimeError("worker stopped or RAM below helper floor")
            request = self.work_dir / f"request_{self.sequence:06d}.npz"
            result = self.work_dir / f"result_{self.sequence:06d}.npz"
            started = time.monotonic()
            _atomic_npz(request, basis=basis.numpy(), spec=spec.numpy())
            deadline = time.monotonic() + 120
            while not result.is_file():
                if self.worker.process.poll() is not None:
                    raise RuntimeError(f"worker exited {self.worker.process.returncode}")
                if _available_physical_gib() < self.minimum_free_gib:
                    raise MemoryError("RAM below helper floor")
                if time.monotonic() >= deadline:
                    raise TimeoutError("GPU mel helper exceeded 120 seconds")
                time.sleep(0.1)
            with np.load(result, allow_pickle=False) as packed:
                value = packed["mel"].copy()
            if value.shape != (spec.shape[1], 256) or not np.isfinite(value).all():
                raise ValueError("Invalid GPU mel output")
            gpu_seconds = time.monotonic() - started
            request.unlink(missing_ok=True)
            result.unlink(missing_ok=True)
            self.sequence += 1
            if self.sequence <= 2:
                cpu_started = time.monotonic()
                reference = torch.log(torch.clamp(basis @ spec, min=1e-5)).transpose(0, 1).contiguous()
                cpu_seconds = time.monotonic() - cpu_started
                max_difference = float(np.max(np.abs(value - reference.numpy())))
                print(f"stage=mel-helper-validate item={self.sequence} "
                      f"gpu_seconds={gpu_seconds:.3f} cpu_seconds={cpu_seconds:.3f} "
                      f"max_abs_difference={max_difference:.6g}", flush=True)
                if max_difference > 0.001 or (
                        self.sequence == 2 and gpu_seconds > max(0.25, cpu_seconds * 1.2)):
                    raise RuntimeError("helper failed numeric or speed check")
            return torch.from_numpy(value)
        except (OSError, RuntimeError, ValueError, MemoryError, TimeoutError) as exc:
            self.disabled = True
            print(f"stage=mel-helper-disabled reason={type(exc).__name__}: {exc} "
                  "fallback=cpu remainder=job", flush=True)
            _stop_vocoder_process_tree(self.worker.process)
            return None


def _start_gpu_preload(command: list[str], label: str, capture: bool = True) -> GPUPreload:
    process = subprocess.Popen(command, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace", bufsize=1)
    lines: queue.Queue[str] = queue.Queue()
    def read_output() -> None:
        assert process.stdout is not None
        for raw in process.stdout:
            line = raw.rstrip()
            print(f"{label} {line}", flush=True)
            if capture:
                lines.put(line)
    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    print(f"stage=gpu-preload-start label={label} pid={process.pid}", flush=True)
    return GPUPreload(process, lines, reader)


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def _run_directml_conditioner(mel: torch.Tensor, seed: int, stage_checkpoint: Path,
                              settings: ExperimentalDirectMLConditioner,
                              short_tail: bool = False) -> np.ndarray | None:
    """Try GPU, then same-graph CPU, leaving OpenVINO as the caller's fallback."""
    frames = mel.shape[0]
    shape = (1, 16, frames // 8, 32)
    trial_dir = stage_checkpoint.with_name(stage_checkpoint.stem + ".conditioner")
    trial_dir.mkdir(parents=True, exist_ok=True)
    fixture_path = trial_dir / "fixture.npz"
    output_path = trial_dir / "condition.npy"
    arrays = {
        "mel": np.ascontiguousarray(mel.numpy()[None, None], dtype=np.float32),
        "noise": np.random.default_rng(seed % (2 ** 32)).standard_normal(shape).astype(np.float32),
    }
    if fixture_path.is_file():
        with np.load(fixture_path, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays) or any(
                    not np.array_equal(saved[name], value) for name, value in arrays.items()):
                raise RuntimeError("DirectML conditioner checkpoint fixture differs")
    else:
        _atomic_npz(fixture_path, **arrays)
    worker = Path(__file__).with_name("audio_sr_directml_conditioner_worker.py")
    for provider in ("gpu", "cpu"):
        command = [str(settings.python), str(worker), "--fixture", str(fixture_path),
                   "--output", str(output_path), "--model", str(settings.model),
                   "--provider", provider, "--min-free-gib", str(settings.min_free_gib)]
        if short_tail:
            command.append("--allow-short-tail")
        if provider == "gpu":
            command.append("--confirm-gpu-risk")
        log_path = trial_dir / f"{provider}.log"
        try:
            with log_path.open("w", encoding="utf-8") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                try:
                    code = process.wait(timeout=600)
                except BaseException:
                    _stop_vocoder_process_tree(process)
                    raise
            for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]:
                print(f"conditioner-{provider} {line}", flush=True)
            if code != 0:
                raise RuntimeError(f"{provider} conditioner exited {code}; see {log_path}")
            result = np.load(output_path, allow_pickle=False)
            if result.shape != shape or result.dtype != np.float32 or not np.isfinite(result).all():
                raise RuntimeError(f"Invalid {provider} conditioner checkpoint")
            saved_report = json.loads(output_path.with_suffix(".json").read_text(encoding="utf-8"))
            print(f"stage=conditioner-backend selected={saved_report['provider']}", flush=True)
            return result.copy()
        except Exception as exc:
            print(f"stage=conditioner-{provider}-failed type={type(exc).__name__} "
                  f"detail={exc} fallback={'onnx-cpu' if provider == 'gpu' else 'openvino-cpu'}",
                  flush=True)
            if short_tail:
                raise ShortTailFallback(f"Short-tail GPU conditioner failed: {exc}") from exc
    return None


def _directml_fixture_arrays(cond: np.ndarray | torch.Tensor, steps: int,
                             guidance: float, generator: torch.Generator) -> dict:
    """Use one DDIM fixture builder for per-window and reused-session paths."""
    times, at, ap, sigmas = _ddim_schedule(steps)
    cond_array = cond.detach().cpu().numpy() if isinstance(cond, torch.Tensor) else cond
    shape = tuple(cond_array.shape)
    return {
        "cond": np.ascontiguousarray(cond_array, dtype=np.float32),
        "start": torch.randn(shape, generator=generator, dtype=torch.float32).numpy(),
        "noises": np.stack([torch.randn(shape, generator=generator,
                                         dtype=torch.float32).numpy() for _ in range(steps)]),
        "times": times.numpy(), "alpha_t": at.numpy(),
        "alpha_prev": ap.numpy(), "sigmas": sigmas.numpy(),
        "guidance": np.asarray(guidance, dtype=np.float32),
    }


def _run_ddim_directml(cond: torch.Tensor, steps: int, guidance: float,
                       generator: torch.Generator, stage_checkpoint: Path,
                       settings: ExperimentalDirectMLDDPM, progress=None,
                       short_tail: bool = False) -> torch.Tensor:
    """Checkpointed GPU DDIM; short shapes need explicit tail admission."""
    shape = tuple(cond.shape)
    supported = ((1, 16, 16, 32), (1, 16, 32, 32)) if short_tail else ((1, 16, 64, 32), (1, 16, 128, 32))
    if shape not in supported:
        raise ValueError(f"Unsupported DirectML DDIM shape: {shape}")
    trial_dir = stage_checkpoint.with_name(stage_checkpoint.stem + ".directml")
    trial_dir.mkdir(parents=True, exist_ok=True)
    fixture_path = trial_dir / "fixture.npz"
    arrays = _directml_fixture_arrays(cond, steps, guidance, generator)
    if fixture_path.is_file():
        with np.load(fixture_path, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays) or any(
                    not np.array_equal(saved[name], value) for name, value in arrays.items()):
                raise RuntimeError("DirectML DDIM checkpoint fixture differs; use a new output path")
        print(f"stage=directml-ddim-fixture-resumed path={fixture_path}", flush=True)
    else:
        _atomic_npz(fixture_path, **arrays)
        print(f"stage=directml-ddim-fixture-created path={fixture_path}", flush=True)
    worker = Path(__file__).with_name("audio_sr_directml_ddim_worker.py")
    command = [str(settings.python), str(worker), "--fixture", str(fixture_path),
               "--step-dir", str(trial_dir / "steps"), "--model-dir", str(settings.model_dir),
               "--precision", settings.precision,
               "--min-free-gib", str(settings.min_free_gib), "--confirm-gpu-risk"]
    if short_tail:
        command.append("--allow-short-tail")
    if settings.preloaded_gpu is not None:
        preloaded = settings.preloaded_gpu
        process, messages, reader = preloaded.process, preloaded.lines, preloaded.reader
        print(f"stage=directml-ddim-preload-handoff pid={process.pid}", flush=True)
    else:
        messages: queue.Queue[str] = queue.Queue()
        process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        def forward_output():
            assert process.stdout is not None
            for line in process.stdout:
                messages.put(line.rstrip())
        reader = threading.Thread(target=forward_output, daemon=True)
        reader.start()
    last_output = time.monotonic()
    try:
        while process.poll() is None or not messages.empty() or reader.is_alive():
            try:
                line = messages.get(timeout=1)
            except queue.Empty:
                if process.poll() is None and time.monotonic() - last_output > 1200:
                    raise TimeoutError("DirectML DDIM worker produced no output for 20 minutes; checkpoints retained")
                continue
            last_output = time.monotonic()
            if settings.preloaded_gpu is None:
                print(f"gpu-ddim {line}", flush=True)
            if "stage=directml-ddim-step" in line and progress:
                import re
                match = re.search(r"step=(\d+)/(\d+)", line)
                if match:
                    progress(int(match.group(1)) / int(match.group(2)))
    except BaseException:
        _stop_vocoder_process_tree(process)
        raise
    if process.returncode != 0:
        raise RuntimeError(f"Full-chunk DirectML DDIM trial failed (exit {process.returncode}); "
                           f"check the last gpu-ddim line. GPU checkpoint: {trial_dir}")
    final = trial_dir / "steps" / f"step_{steps:03d}.npy"
    sample = np.load(final, allow_pickle=False)
    if sample.shape != shape or sample.dtype != np.float32 or not np.isfinite(sample).all():
        raise RuntimeError(f"Invalid final GPU DDIM checkpoint: {final}")
    return torch.from_numpy(sample.copy())


def _load_hybrid_waveform(path: Path, frames: int = 1024) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        waveform = data["waveform"].copy()
    nominal = frames * HOP
    if (waveform.ndim != 3 or waveform.shape[:2] != (1, 1)
            or not nominal <= waveform.shape[-1] <= nominal + 32
            or waveform.dtype != np.float32 or not np.isfinite(waveform).all()):
        raise RuntimeError(f"Invalid hybrid vocoder checkpoint: {path}; shape={waveform.shape}")
    return waveform


def _vocoder_timeout_for_attempt(configured: float, tiled: bool, attempt: int) -> float:
    """Grow the deadline for each timed-out tile attempt until success/cancel."""
    if attempt < 0:
        raise ValueError("attempt must be nonnegative")
    return max(configured, 900) * (2 ** attempt) if tiled else configured


def _available_physical_gib() -> float:
    # This module uses only the standard library until its worker starts.
    from audio_sr_hybrid_vocoder_probe import _free_gib
    return _free_gib()


def _stop_vocoder_process_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           capture_output=True, timeout=10, check=False)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
    else:
        process.kill()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()


def _gpu_vocoder_command(settings: HybridVocoderSettings, wait_for_input: bool = False) -> list[str] | None:
    if not settings.gpu_python or not settings.gpu_generator_source or settings.tile_frames != 128:
        return None
    starts = [start for start in range(0, settings.frames, 128)
              if not (settings.parallel_cpu_gpu and settings.frames > 128 and start == 0)
              and not (settings.work_dir / f"vocoder_tile_{start // 128:03d}.npz").is_file()]
    if not starts:
        return None
    tile_timeout = _vocoder_timeout_for_attempt(settings.timeout_seconds, True, 0)
    command = [
        str(settings.gpu_python), str(Path(__file__).with_name("audio_sr_hybrid_vocoder_probe.py")),
        "--checkpoint", str(settings.checkpoint), "--work-dir", str(settings.work_dir),
        "--backend", "directml", "--generator-source", str(settings.gpu_generator_source),
        "--threads", "1", "--frames", str(settings.frames), "--tile-count", "128",
        "--tile-context", "64", "--tile-starts", *(str(start) for start in starts),
        "--tile-output-dir", str(settings.work_dir), "--production-tile-output",
        "--timeout-seconds", str(tile_timeout + (86400 if wait_for_input else 0)),
        "--min-free-gib", str(settings.min_free_gib),
        "--min-running-free-gib", str(settings.min_running_free_gib),
    ]
    if wait_for_input:
        command.extend(("--wait-for-input", "--input-wait-seconds", "86400"))
    if settings.profile_output is not None:
        command.extend(("--profile-output", str(settings.profile_output)))
    return command


def _render_hybrid_vocoder(decoded: np.ndarray, lowpass_mel: torch.Tensor,
                           lowpass_wave: torch.Tensor,
                           settings: HybridVocoderSettings) -> np.ndarray:
    output = settings.work_dir / "vocoder.npz"
    if settings.resume and output.is_file():
        print(f"stage=resume-after-vocoder checkpoint={output}", flush=True)
        return _load_hybrid_waveform(output, settings.frames)
    _atomic_npz(settings.work_dir / "decoded.npz",
                decoded=np.asarray(decoded, dtype=np.float32))
    _atomic_npz(settings.work_dir / "prepared.npz",
                lowpass_mel=lowpass_mel.numpy().astype(np.float32, copy=False),
                lowpass_wave=lowpass_wave.numpy().astype(np.float32, copy=False))
    script = Path(__file__).with_name("audio_sr_hybrid_vocoder_probe.py")
    cpu_threads = settings.threads
    command = [
        str(settings.python), str(script), "--checkpoint", str(settings.checkpoint),
        "--work-dir", str(settings.work_dir), "--frames", str(settings.frames),
        "--threads", str(cpu_threads),
        "--min-free-gib", str(settings.min_free_gib),
        "--min-running-free-gib", str(settings.min_running_free_gib),
    ]
    if settings.tile_frames:
        print(f"stage=vocoder-tile-timeout initial_seconds="
              f"{_vocoder_timeout_for_attempt(settings.timeout_seconds, True, 0):.0f} "
              f"configured_seconds={settings.timeout_seconds:.0f}", flush=True)
    def run_worker(destination: Path, extra: list[str], stage_fraction: float = 0.75,
                   report_memory_wait: bool = True) -> float:
        attempt = 0
        memory_stops = 0
        while True:
            timeout = _vocoder_timeout_for_attempt(settings.timeout_seconds,
                                                   bool(settings.tile_frames), attempt)
            worker_command = command + ["--timeout-seconds", str(timeout),
                                        "--output-npz", str(destination)] + extra
            print(f"stage=hybrid-vocoder-worker-start output={destination} "
                  f"attempt={attempt + 1} timeout_seconds={timeout:.0f}",
                  flush=True)
            worker_started = time.monotonic()
            with subprocess.Popen(worker_command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace", bufsize=1) as worker:
                assert worker.stdout is not None
                for line in worker.stdout:
                    print(f"hybrid-vocoder {line.rstrip()}", flush=True)
                exit_code = worker.wait()
            if exit_code == 0:
                return time.monotonic() - worker_started
            if exit_code == 124 and settings.tile_frames:
                attempt += 1
                print(f"stage=vocoder-tile-retry reason=timeout output={destination} "
                      f"next_timeout_seconds="
                      f"{_vocoder_timeout_for_attempt(settings.timeout_seconds, True, attempt):.0f}",
                      flush=True)
                continue
            if exit_code == 125 and settings.tile_frames:
                memory_stops += 1
                cooldown = min(5 * (2 ** min(memory_stops - 1, 6)), 300)
                waited = 0.0
                interval = 5.0
                stable = 0
                print(f"stage=vocoder-memory-backoff-start output={destination} "
                      f"cooldown_seconds={cooldown:.0f}", flush=True)
                while True:
                    time.sleep(interval)
                    waited += interval
                    available = _available_physical_gib()
                    stable = stable + 1 if available >= settings.min_free_gib + 0.5 else 0
                    print(f"stage=vocoder-memory-backoff free_gib={available:.2f} "
                          f"waited_seconds={waited:.0f} target_gib={settings.min_free_gib + 0.5:.2f}",
                          flush=True)
                    if settings.progress and report_memory_wait:
                        settings.progress(stage_fraction, memory_wait_seconds=interval,
                                          memory_waiting=True)
                    if waited >= cooldown and stable >= 2:
                        if settings.progress and report_memory_wait:
                            settings.progress(stage_fraction, memory_waiting=False)
                        print(f"stage=vocoder-memory-recovered waited_seconds={waited:.0f} "
                              f"free_gib={available:.2f}", flush=True)
                        break
                    interval = 5.0 if stable else min(interval * 2, 60.0)
                attempt += 1
                continue
            raise RuntimeError(f"Hybrid vocoder worker exited with code {exit_code}; "
                               f"completed tiles are saved in {settings.work_dir}")

    if settings.tile_frames:
        def load_tile(tile: Path, count: int) -> np.ndarray | None:
            if not tile.is_file():
                return None
            try:
                with np.load(tile, allow_pickle=False) as saved:
                    part = saved["waveform"].copy()
                if part.shape != (1, 1, count * HOP) or part.dtype != np.float32 \
                        or not np.isfinite(part).all():
                    raise ValueError(f"shape={part.shape} dtype={part.dtype}")
                return part
            except Exception as exc:
                print(f"stage=vocoder-tile-invalid checkpoint={tile} "
                      f"detail={exc} fallback=cpu", flush=True)
                return None

        gpu_worker = settings.preloaded_gpu.process if settings.preloaded_gpu else None
        gpu_reader = settings.preloaded_gpu.reader if settings.preloaded_gpu else None
        gpu_command = _gpu_vocoder_command(settings)
        if gpu_worker is not None or gpu_command is not None:
            schedule = "cpu-gpu-parallel" if settings.parallel_cpu_gpu else "gpu-only-cpu-fallback"
            print(f"stage=vocoder-schedule mode={schedule} frames={settings.frames} "
                  f"tiles={(settings.frames + 127) // 128}", flush=True)
        if gpu_worker is not None:
            print(f"stage=vocoder-gpu-preload-handoff pid={gpu_worker.pid}", flush=True)
        elif gpu_command:
            print(f"stage=vocoder-gpu-primary-start cpu_fallback_threads={cpu_threads}", flush=True)
            try:
                gpu_worker = subprocess.Popen(
                    gpu_command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", bufsize=1)
            except OSError as exc:
                print(f"stage=vocoder-gpu-launch-failed detail={exc} fallback=cpu", flush=True)
            if gpu_worker is not None:
                def read_gpu_output() -> None:
                    assert gpu_worker.stdout is not None
                    for line in gpu_worker.stdout:
                        print(f"hybrid-vocoder-gpu {line.rstrip()}", flush=True)
                gpu_reader = threading.Thread(target=read_gpu_output, daemon=True)
                gpu_reader.start()
        parts = []
        total = math.ceil(settings.frames / settings.tile_frames)
        cpu_tile_thread = None
        cpu_tile_failure = []
        cpu_tile_seconds = []
        completed_tile_ids: set[int] = set()
        try:
            if gpu_worker is not None:
                first_tile = settings.work_dir / "vocoder_tile_000.npz"
                free_before_parallel = _available_physical_gib()
                parallel_floor = max(6.0, settings.min_free_gib + 2.0)
                if (settings.parallel_cpu_gpu and total > 1
                        and load_tile(first_tile, 128) is None
                        and free_before_parallel >= parallel_floor):
                    def compute_cpu_tile() -> None:
                        try:
                            seconds = run_worker(first_tile,
                                                 ["--tile-start", "0", "--tile-count", "128",
                                                  "--tile-context", "64"], 0.75,
                                                 report_memory_wait=False)
                            cpu_tile_seconds.append(seconds)
                        except Exception as exc:
                            cpu_tile_failure.append(exc)
                    cpu_tile_thread = threading.Thread(target=compute_cpu_tile, daemon=True)
                    cpu_tile_thread.start()
                    print(f"stage=vocoder-cpu-gpu-parallel-start cpu_tile=0 "
                          f"gpu_tiles=1..{total - 1} free_ram_gib={free_before_parallel:.2f}",
                          flush=True)
                elif settings.parallel_cpu_gpu and total > 1:
                    print(f"stage=vocoder-cpu-gpu-parallel-deferred free_ram_gib={free_before_parallel:.2f} "
                          f"required_gib={parallel_floor:.2f}", flush=True)
                deadline = time.monotonic() + (
                    _vocoder_timeout_for_attempt(settings.timeout_seconds, True, 0) + 90)
                seen_tiles: set[int] = set()
                valid_tiles: set[int] = set()
                while True:
                    gpu_code = gpu_worker.poll()
                    for tile_index in range(total):
                        tile_path = settings.work_dir / f"vocoder_tile_{tile_index:03d}.npz"
                        if tile_index not in seen_tiles and tile_path.is_file():
                            seen_tiles.add(tile_index)
                            if load_tile(tile_path, 128) is not None:
                                valid_tiles.add(tile_index)
                                completed_tile_ids.add(tile_index)
                                print(f"stage=vocoder-gpu-tile-progress "
                                      f"tiles_done={len(completed_tile_ids)}/{total}", flush=True)
                                if settings.progress:
                                    settings.progress(0.75 + 0.23 * len(completed_tile_ids) / total,
                                                      tile_done=len(completed_tile_ids))
                    if gpu_code is not None:
                        break
                    if time.monotonic() >= deadline:
                        _stop_vocoder_process_tree(gpu_worker)
                        gpu_code = 124
                        break
                    time.sleep(1)
                if cpu_tile_thread is not None:
                    cpu_tile_thread.join()
                    if cpu_tile_failure:
                        print(f"stage=vocoder-parallel-cpu-tile-failed "
                              f"detail={type(cpu_tile_failure[0]).__name__}: {cpu_tile_failure[0]} "
                              "fallback=retry-missing-tiles", flush=True)
                if gpu_reader:
                    gpu_reader.join(timeout=2)
                valid_gpu_tiles = sum(
                    load_tile(settings.work_dir / f"vocoder_tile_{index:03d}.npz", 128) is not None
                    for index in range(total))
                print(f"stage=vocoder-gpu-primary-complete exit_code={gpu_code} "
                      f"valid_tiles={valid_gpu_tiles}/{total} "
                      f"fallback={'cpu-missing-or-invalid-tiles' if valid_gpu_tiles < total else 'none'}",
                      flush=True)
            for index, start in enumerate(range(0, settings.frames, settings.tile_frames)):
                count = min(settings.tile_frames, settings.frames - start)
                tile = settings.work_dir / f"vocoder_tile_{index:03d}.npz"
                tile_seconds = None
                part = load_tile(tile, count) if settings.resume or settings.gpu_python else None
                if part is None:
                    if settings.gpu_python:
                        print(f"stage=vocoder-cpu-fallback tile={index + 1}/{total}", flush=True)
                    tile_seconds = run_worker(tile, ["--tile-start", str(start), "--tile-count", str(count),
                                                     "--tile-context", "64"],
                                              0.75 + 0.23 * index / total)
                    part = load_tile(tile, count)
                    if part is None:
                        raise RuntimeError(f"CPU fallback produced invalid vocoder tile: {tile}")
                elif index == 0 and cpu_tile_seconds:
                    tile_seconds = cpu_tile_seconds[0]
                parts.append(part)
                completed_tile_ids.add(index)
                print(f"stage=vocoder-tile-complete tile={index + 1}/{total} checkpoint={tile}", flush=True)
                if settings.progress:
                    settings.progress(0.75 + 0.23 * len(completed_tile_ids) / total,
                                      tile_seconds, len(completed_tile_ids))
        finally:
            if cpu_tile_thread is not None and cpu_tile_thread.is_alive():
                cpu_tile_thread.join()
            if gpu_worker is not None and gpu_worker.poll() is None:
                _stop_vocoder_process_tree(gpu_worker)
        _atomic_npz(output, waveform=np.concatenate(parts, axis=-1))
    else:
        run_worker(output, [])
    print(f"stage=hybrid-vocoder-worker-complete checkpoint={output}", flush=True)
    return _load_hybrid_waveform(output, settings.frames)


def enhance_chunk(wav: torch.Tensor, models, mel_basis: torch.Tensor,
                  steps: int, guidance: float, seed: int,
                  stage_checkpoint: Path | None = None,
                  resume_stage: bool = False,
                  hybrid_vocoder: HybridVocoderSettings | None = None,
                  experimental_ddpm: ExperimentalDirectMLDDPM | None = None,
                  experimental_conditioner: ExperimentalDirectMLConditioner | None = None,
                  experimental_gpu_vae: GPUVaeSettings | None = None,
                  gpu_vae_model_ready=None,
                  gpu_vae_preload_holder=None,
                  gpu_mel_helper: GPUMelHelper | None = None,
                  stage_progress=None, chunk_samples: int = CHUNK_SAMPLES,
                  short_tail: bool = False) -> torch.Tensor:
    frames = chunk_samples // HOP
    latent_shape = (1, 16, frames // 8, 32)
    original_length = min(wav.numel(), chunk_samples)
    if resume_stage and stage_checkpoint is not None and stage_checkpoint.is_file():
        print(f"stage=resume-after-ddim checkpoint={stage_checkpoint}", flush=True)
        with np.load(stage_checkpoint, allow_pickle=False) as checkpoint:
            samples_array = checkpoint["samples"]
            lowpass_array = checkpoint["lowpass_wave"]
            lowpass_mel_array = checkpoint["lowpass_mel"]
        if samples_array.shape != latent_shape:
            raise RuntimeError(f"Invalid DDIM stage checkpoint latent shape: {samples_array.shape}")
        if lowpass_mel_array.shape != (frames, 256):
            raise RuntimeError(
                f"Invalid DDIM stage checkpoint low-pass mel shape: {lowpass_mel_array.shape}"
            )
        if lowpass_array.ndim != 1 or lowpass_array.size == 0:
            raise RuntimeError(
                f"Invalid DDIM stage checkpoint low-pass waveform shape: {lowpass_array.shape}"
            )
        # Earlier runner versions saved the output of a down/up resampling
        # round trip without trimming its small (usually +/- a few samples)
        # length rounding. Repair those checkpoints in memory, but reject a
        # larger discrepancy that could signal a genuinely wrong checkpoint.
        length_delta = chunk_samples - lowpass_array.size
        if abs(length_delta) > HOP:
            raise RuntimeError(
                "Invalid DDIM stage checkpoint low-pass waveform length: "
                f"{lowpass_array.size}; expected {chunk_samples} (tolerance {HOP})"
            )
        if length_delta > 0:
            lowpass_array = np.pad(lowpass_array, (0, length_delta))
        elif length_delta < 0:
            lowpass_array = lowpass_array[:chunk_samples]
        if not np.isfinite(samples_array).all() or not np.isfinite(lowpass_array).all() \
                or not np.isfinite(lowpass_mel_array).all():
            raise RuntimeError("Invalid non-finite values in DDIM stage checkpoint")
        samples = torch.from_numpy(samples_array.copy())
        lowpass_wave = torch.from_numpy(lowpass_array.copy())
        lowpass_mel = torch.from_numpy(lowpass_mel_array.copy())
        _memory_note("resumed-after-ddim")
        if stage_progress:
            stage_progress(0.65)
    else:
        # The plug-in normalizes each chunk independently and pads to the chosen window.
        wav = wav[:original_length].float()
        wav = wav - wav.mean()
        wav = wav / (wav.abs().max() + 1e-8) * 0.5
        if wav.numel() < chunk_samples:
            wav = torch.nn.functional.pad(wav, (0, chunk_samples - wav.numel()))
        if stage_progress:
            stage_progress(0.01)

        print("stage=features start", flush=True)
        stft = _magnitude_stft(wav)
        if stft.shape != (frames, N_FFT // 2 + 1):
            raise RuntimeError(f"AudioSR front-end shape mismatch: got {tuple(stft.shape)}")
        if stage_progress:
            stage_progress(0.03)
        # _spectral_cutoff takes [frequency, frames]; feature tensors are stored
        # as [frames, frequency] for the model, so transpose only for analysis.
        cutoff_bin = _spectral_cutoff(stft.transpose(0, 1))
        cutoff_hz = cutoff_bin / 1024.0 * 24_000.0
        if cutoff_hz < 1_000:
            cutoff_hz = 24_000.0
        print(f"features=stft:{tuple(stft.shape)} cutoff={cutoff_hz:.0f} Hz", flush=True)

        print("stage=condition-lowpass start", flush=True)
        lowpass_wave = _lowpass_for_condition(wav, cutoff_hz)
        if stage_progress:
            stage_progress(0.055)
        lowpass_mel, _ = _features(lowpass_wave, mel_basis, gpu_mel_helper)
        print("stage=condition-lowpass complete", flush=True)
        if stage_progress:
            stage_progress(0.075)

        print("stage=conditioner start", flush=True)
        conditioner_started = time.perf_counter()
        cond_array = (_run_directml_conditioner(
            lowpass_mel, seed, stage_checkpoint, experimental_conditioner,
            short_tail=short_tail)
            if experimental_conditioner and stage_checkpoint is not None else None)
        if cond_array is None:
            if short_tail:
                raise ShortTailFallback("Short-tail GPU conditioner unavailable")
            conditioner_model = _get_model(models, "conditioner")
            conditioner_infer_started = time.perf_counter()
            cond_array = _infer_one(
                conditioner_model,
                lowpass_mel.numpy()[None].astype(np.float32, copy=False),
            )
            print(f"stage=conditioner-inference-complete backend=openvino "
                  f"seconds={time.perf_counter() - conditioner_infer_started:.2f}", flush=True)
            _release_model(models, "conditioner")
        cond = torch.from_numpy(cond_array.copy()).float()
        if tuple(cond.shape) != latent_shape:
            raise RuntimeError(f"Unexpected AudioSR conditioner output shape: {tuple(cond.shape)}")
        # The separate full-band audiosr_encoder/quant_conv latent is unused
        # by DDIM. The active vae_feature_extract graph supplies conditioning
        # and its checked output shape supplies the needed latent dimensions.
        # Preserve the posterior draw's generator state for existing seeds.
        gen = _sampler_generator_after_encode(seed, tuple(cond.shape))
        print("stage=fullband-vae-encode-skipped reason=latent-values-unused "
              "shape=conditioner-output rng=preserved", flush=True)
        print(f"condition={tuple(cond.shape)} seconds={time.perf_counter() - conditioner_started:.2f}", flush=True)
        if stage_progress:
            stage_progress(0.15)

        # Stage 2: classifier-free-guided DDIM using the basic music/general model.
        # The sampler consumes the generator after the posterior-equivalent draw.
        print("stage=ddim start", flush=True)
        progress_checkpoint = (
            stage_checkpoint.with_name(stage_checkpoint.stem + ".progress.npz")
            if stage_checkpoint is not None else None
        )
        ddim_progress = ((lambda completed: stage_progress(0.15 + 0.50 * completed))
                         if stage_progress else None)
        if experimental_ddpm:
            if stage_checkpoint is None:
                raise RuntimeError("DirectML DDIM trial requires a stage checkpoint")
            # The VAE/feature intermediates are no longer needed. Release them
            # before opening a second process on a small shared-memory PC.
            del cond_array, stft
            gc.collect()
            _memory_note("before-directml-ddim")
            cpu_fallback_marker = stage_checkpoint.with_name(
                stage_checkpoint.stem + ".directml") / "cpu_fallback.json"
            generator_state = gen.get_state().clone()
            if cpu_fallback_marker.is_file() and experimental_ddpm.fallback_cpu:
                print(f"stage=ddim-directml-skipped prior_cpu_fallback={cpu_fallback_marker}", flush=True)
                use_cpu = True
            else:
                use_cpu = False
                try:
                    samples = _run_ddim_directml(cond, steps, guidance, gen, stage_checkpoint,
                                                 experimental_ddpm, progress=ddim_progress,
                                                 short_tail=short_tail)
                except (RuntimeError, TimeoutError, OSError) as error:
                    if short_tail:
                        raise ShortTailFallback(f"Short-tail GPU DDIM failed: {error}") from error
                    if not experimental_ddpm.fallback_cpu or "fixture differs" in str(error):
                        raise
                    print(f"stage=ddim-directml-failed type={type(error).__name__} "
                          f"detail={error} fallback=cpu", flush=True)
                    _atomic_json(cpu_fallback_marker, {
                        "backend": "cpu", "reason": f"{type(error).__name__}: {error}",
                    })
                    use_cpu = True
            if use_cpu:
                if short_tail:
                    raise ShortTailFallback("Short-tail GPU DDIM previously fell back to CPU")
                gen.set_state(generator_state)
                samples = _run_ddim(
                    _get_model(models, "ddpm"), cond, steps, guidance, gen,
                    progress_checkpoint=progress_checkpoint, resume=resume_stage,
                    progress=ddim_progress,
                )
                _release_model(models, "ddpm")
        else:
            if short_tail:
                raise ShortTailFallback("Short-tail GPU DDIM unavailable")
            samples = _run_ddim(
                _get_model(models, "ddpm"), cond, steps, guidance, gen,
                progress_checkpoint=progress_checkpoint, resume=resume_stage,
                progress=ddim_progress,
            )
            _release_model(models, "ddpm")
        print("stage=ddim complete", flush=True)
        if stage_checkpoint is not None:
            temporary = stage_checkpoint.with_name(stage_checkpoint.name + ".tmp")
            with temporary.open("wb") as stream:
                np.savez(
                    stream,
                    samples=samples.detach().cpu().numpy().astype(np.float32, copy=False),
                    lowpass_wave=lowpass_wave.detach().cpu().numpy().astype(np.float32, copy=False),
                    lowpass_mel=lowpass_mel.detach().cpu().numpy().astype(np.float32, copy=False),
                )
            os.replace(temporary, stage_checkpoint)
            print(f"checkpoint stage=after-ddim path={stage_checkpoint}", flush=True)
            if progress_checkpoint is not None:
                progress_checkpoint.unlink(missing_ok=True)

    # Stage 3: VAE decode, vocoder, then low-frequency waveform restoration.
    # The hybrid path checkpoints each expensive substage for safe resumption.
    vocoder_output = hybrid_vocoder.work_dir / "vocoder.npz" if hybrid_vocoder else None
    if hybrid_vocoder and hybrid_vocoder.resume and vocoder_output.is_file():
        print(f"stage=resume-after-vocoder checkpoint={vocoder_output}", flush=True)
        generated = _load_hybrid_waveform(vocoder_output, frames)
    else:
        decoded_path = hybrid_vocoder.work_dir / "decoded.npz" if hybrid_vocoder else None
        if hybrid_vocoder and hybrid_vocoder.resume and decoded_path.is_file():
            print(f"stage=resume-after-decode checkpoint={decoded_path}", flush=True)
            with np.load(decoded_path, allow_pickle=False) as data:
                decoded = data["decoded"].copy()
        else:
            print("stage=vae-decode start", flush=True)
            decoded = (try_gpu_vae_decode(
                samples.detach().cpu().numpy().astype(np.float32, copy=False),
                hybrid_vocoder.work_dir, experimental_gpu_vae,
                on_model_ready=gpu_vae_model_ready,
                short_tail=short_tail)
                if experimental_gpu_vae and hybrid_vocoder else None)
            if gpu_vae_preload_holder and gpu_vae_preload_holder[0] is not None:
                if decoded is None:
                    _stop_vocoder_process_tree(gpu_vae_preload_holder[0].process)
                    gpu_vae_preload_holder[0] = None
                else:
                    hybrid_vocoder = replace(hybrid_vocoder,
                                             preloaded_gpu=gpu_vae_preload_holder[0])
            if decoded is None:
                if short_tail:
                    raise ShortTailFallback("Short-tail GPU VAE unavailable")
                post_quant_started = time.perf_counter()
                decoder_input = (samples / LATENT_SCALE).numpy().astype(np.float32, copy=False)
                decoder_latent = _infer_one(_get_model(models, "post_quant_conv"), decoder_input)
                _release_model(models, "post_quant_conv")
                print(f"stage=vae-decode post-quant-conv-complete seconds={time.perf_counter() - post_quant_started:.2f}", flush=True)
                if stage_progress:
                    stage_progress(0.69)
                decoder_started = time.perf_counter()
                decoded = _infer_one(_get_model(models, "decoder"), decoder_latent)
                _release_model(models, "decoder")
                print(f"stage=vae-decode decoder-complete seconds={time.perf_counter() - decoder_started:.2f}", flush=True)
                if decoded.ndim == 4 and decoded.shape[1] == 1:
                    decoded = decoded[:, 0]
            elif stage_progress:
                stage_progress(0.69)
            if hybrid_vocoder:
                _atomic_npz(decoded_path, decoded=np.asarray(decoded, dtype=np.float32))
                print(f"checkpoint stage=after-decode path={decoded_path}", flush=True)
        if decoded.shape != (1, frames, 256) or not np.isfinite(decoded).all():
            raise RuntimeError(f"Invalid AudioSR decoder output: shape={decoded.shape}")
        if stage_progress:
            stage_progress(0.75)

        if hybrid_vocoder:
            generated = _render_hybrid_vocoder(decoded, lowpass_mel, lowpass_wave,
                                               hybrid_vocoder)
        else:
            # Preserve the source low-band mel below its inferred cutoff.
            mel_energy = torch.exp(lowpass_mel).sum(dim=0).cumsum(dim=0)
            total = float(mel_energy[-1])
            cutoff_mel = 256
            if math.isfinite(total) and total > 1e-12:
                threshold = total * 0.985
                for i in range(1, mel_energy.numel() + 1):
                    if float(mel_energy[-i]) < threshold:
                        cutoff_mel = max(0, mel_energy.numel() - i)
                        break
            decoded[:, :, :cutoff_mel] = lowpass_mel.numpy()[None, :, :cutoff_mel]
            vocoder_mel = np.ascontiguousarray(decoded.transpose(0, 2, 1), dtype=np.float32)
            print("stage=vocoder start", flush=True)
            _memory_note("before-vocoder")
            generated = _infer_one(_get_model(models, "vocoder"), vocoder_mel)
            _memory_note("after-vocoder-inference")
            _release_model(models, "vocoder")
    generated = torch.from_numpy(generated.copy()).float().reshape(-1)
    restored = _postprocess_vocoder(generated, lowpass_wave)
    print("stage=vocoder complete", flush=True)
    if stage_progress:
        stage_progress(0.98)
    return restored[:original_length]


def _stage_reuse_prefix(channel: int, index: int, channels: int,
                        short_tail: bool | int) -> str:
    base = (f"chunk_{index:05d}" if channels == 1 else
            f"channel_{channel:02d}.chunk_{index:05d}")
    frames = 256 if short_tail is True else short_tail
    return base + (f".tail{frames}" if frames else "")


def _ensure_stage_reuse_fixture(path: Path, arrays: dict) -> None:
    """Preserve fixture bytes so resumed DDIM identity hashes remain stable."""
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays) or any(
                    not np.array_equal(saved[name], value)
                    for name, value in arrays.items()):
                raise RuntimeError(f"Stage reuse fixture differs: {path}")
        return
    _atomic_npz(path, **arrays)


def _prepare_stage_reuse_item(segment: torch.Tensor, mel_basis: torch.Tensor,
                              window_samples: int, seed: int, folder: Path) -> dict:
    """Map the existing AudioSR front end to an independently saved GPU input."""
    folder.mkdir(parents=True, exist_ok=True)
    actual = min(segment.numel(), window_samples)
    value = segment[:actual].float()
    value = value - value.mean()
    value = value / (value.abs().max() + 1e-8) * 0.5
    if actual < window_samples:
        value = torch.nn.functional.pad(value, (0, window_samples - actual))
    frames = window_samples // HOP
    stft = _magnitude_stft(value)
    if stft.shape != (frames, N_FFT // 2 + 1):
        raise RuntimeError(f"AudioSR batch front-end shape mismatch: {tuple(stft.shape)}")
    cutoff_bin = _spectral_cutoff(stft.transpose(0, 1))
    cutoff_hz = cutoff_bin / 1024.0 * 24_000.0
    if cutoff_hz < 1_000:
        cutoff_hz = 24_000.0
    lowpass_wave = _lowpass_for_condition(value, cutoff_hz)
    lowpass_mel, _ = _features(lowpass_wave, mel_basis)
    if lowpass_mel.shape != (frames, 256):
        raise RuntimeError(f"AudioSR batch mel shape mismatch: {tuple(lowpass_mel.shape)}")
    latent_shape = (1, 16, frames // 8, 32)
    fixture = folder / "conditioner_fixture.npz"
    _ensure_stage_reuse_fixture(fixture, {
        "mel": np.ascontiguousarray(lowpass_mel.numpy()[None, None], dtype=np.float32),
        "noise": np.random.default_rng(seed % (2 ** 32)).standard_normal(
            latent_shape).astype(np.float32),
    })
    return {"folder": folder, "fixture": fixture, "condition": folder / "condition.npy",
            "ddim_fixture": folder / "ddim_fixture.npz", "steps_dir": folder / "steps",
            "seed": seed, "latent_shape": latent_shape,
            "lowpass_wave": lowpass_wave.numpy().astype(np.float32, copy=True),
            "lowpass_mel": lowpass_mel.numpy().astype(np.float32, copy=True)}


def _run_stage_reuse_worker(command: list[str], on_line=None,
                            timeout_seconds: float = 3600,
                            label: str = "stage-reuse-worker") -> None:
    process = subprocess.Popen(command, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace", bufsize=1)
    lines: queue.Queue[str] = queue.Queue()

    def forward():
        assert process.stdout is not None
        for line in process.stdout:
            lines.put(line.rstrip())

    reader = threading.Thread(target=forward, daemon=True)
    reader.start()
    started = awake_seconds()
    last_lines = []
    gpu_allocation_error = False
    try:
        while process.poll() is None or reader.is_alive() or not lines.empty():
            if awake_seconds() - started > timeout_seconds:
                raise TimeoutError(f"GPU stage batch exceeded {timeout_seconds:.0f} seconds")
            try:
                line = lines.get(timeout=1)
            except queue.Empty:
                continue
            print(f"{label} {line}", flush=True)
            if ("could not allocate tensor" in line.lower()
                    or "not enough gpu video memory" in line.lower()
                    or "gpu local budget guard" in line.lower()):
                gpu_allocation_error = True
            last_lines.append(line)
            if len(last_lines) > 8:
                last_lines.pop(0)
            if on_line:
                on_line(line)
    except BaseException:
        _stop_vocoder_process_tree(process)
        raise
    finally:
        reader.join(timeout=2)
    if process.returncode != 0:
        raise RuntimeError(f"GPU stage batch exited {process.returncode}: "
                           + ("Could not allocate tensor; " if gpu_allocation_error else "")
                           + " | ".join(last_lines))


def _fixed_ddim_batch_eligible(items: list[dict], steps: int, enabled: bool,
                               validated_100: bool = False) -> bool:
    return bool(enabled and (steps == 50 or (steps == 100 and validated_100))
                and 2 <= len(items) <= 4
                and all(item["latent_shape"] == (1, 16, 64, 32) for item in items))


def _fixed_ddim_partitions(items: list[dict]) -> list[list[dict]]:
    """Bound a fixed-shape session to four windows without a singleton batch."""
    count = (len(items) + 3) // 4
    base, extra = divmod(len(items), count)
    sizes = [base + (index < extra) for index in range(count)]
    result = []
    offset = 0
    for size in sizes:
        result.append(items[offset:offset + size])
        offset += size
    return result


def _ddim_session_groups(items: list[dict], fixed_requested: bool) -> list[list[dict]]:
    """Use validated four-window GPU sessions for either 50 or 100 steps."""
    return (_fixed_ddim_partitions(items)
            if fixed_requested and len(items) > 4 else [items])


def _run_stage_reuse_group(items: list[dict], conditioner_python: Path,
                           ddpm_python: Path,
                           conditioner_model: Path, ddpm_model_dir: Path,
                           steps: int, guidance: float, work_dir: Path,
                           progress=None, fast_unprofiled: bool = False,
                           max_windows: int = 4,
                           fixed_ddim_shape: bool = False,
                           fixed_ddim_shape_100: bool = False) -> None:
    """Keep exactly one GPU model resident at a time for bounded saved windows."""
    if max_windows not in (4, 12) or not 2 <= len(items) <= max_windows \
            or len({item["latent_shape"] for item in items}) != 1:
        raise ValueError(f"Stage reuse requires 2-{max_windows} equal-shape windows")
    worker = Path(__file__).with_name("audio_sr_gpu_stage_batch_worker.py")
    allow_short = items[0]["latent_shape"][2] in (16, 32)
    conditioner_manifest = work_dir / "conditioner-batch.json"
    _atomic_json(conditioner_manifest, {"stage": "conditioner", "items": [
        {"fixture": str(item["fixture"]), "output": str(item["condition"])}
        for item in items]})
    common = ["--min-free-gib", "4.0", "--confirm-gpu-risk"]
    if max_windows > 4:
        common.extend(("--experimental-max-items", str(max_windows)))
    if fast_unprofiled:
        common.append("--fast-unprofiled")
    if allow_short:
        common.append("--allow-short-tail")
    _run_stage_reuse_worker([
        str(conditioner_python), str(worker), "--stage", "conditioner",
        "--batch-manifest", str(conditioner_manifest),
        "--model", str(conditioner_model), *common,
    ], on_line=progress, timeout_seconds=600 * len(items))
    for item in items:
        cond = np.load(item["condition"], allow_pickle=False)
        shape = item["latent_shape"]
        if cond.shape != shape or cond.dtype != np.float32 or not np.isfinite(cond).all():
            raise RuntimeError("Invalid batched GPU conditioner output")
        gen = _sampler_generator_after_encode(item["seed"], shape)
        _ensure_stage_reuse_fixture(
            item["ddim_fixture"],
            _directml_fixture_arrays(cond, steps, guidance, gen))
    fixed_requested = (fixed_ddim_shape and
                       (steps == 50 or (steps == 100 and fixed_ddim_shape_100)) and
                       items[0]["latent_shape"] == (1, 16, 64, 32))
    ddim_groups = _ddim_session_groups(items, fixed_requested)
    offset = 0
    for group_index, ddim_group in enumerate(ddim_groups):
        ddim_manifest = work_dir / f"ddim-batch-{group_index:02d}.json"
        _atomic_json(ddim_manifest, {"stage": "ddim", "items": [
            {"fixture": str(item["ddim_fixture"]), "step_dir": str(item["steps_dir"])}
            for item in ddim_group]})

        def group_progress(line, group_offset=offset):
            if progress is None:
                return
            import re
            line = re.sub(r"(stage=batch-ddim-start item=)(\d+)",
                          lambda match: match.group(1) + str(group_offset + int(match.group(2))),
                          line)
            progress(line)

        _run_stage_reuse_worker([
            str(ddpm_python), str(worker), "--stage", "ddim",
            "--batch-manifest", str(ddim_manifest),
            "--model", str(ddpm_model_dir), "--precision", "fp32", *common,
            *(["--fixed-ddim-shape"] if _fixed_ddim_batch_eligible(
                ddim_group, steps, fixed_ddim_shape, fixed_ddim_shape_100) else []),
        ], on_line=group_progress, timeout_seconds=900 * len(ddim_group))
        offset += len(ddim_group)
    for item in items:
        sample = np.load(item["steps_dir"] / f"step_{steps:03d}.npy", allow_pickle=False)
        if sample.shape != item["latent_shape"] or sample.dtype != np.float32 \
                or not np.isfinite(sample).all():
            raise RuntimeError("Invalid batched GPU DDIM result")
        _atomic_npz(item["stage_checkpoint"],
                    samples=np.ascontiguousarray(sample),
                    lowpass_wave=item["lowpass_wave"],
                    lowpass_mel=item["lowpass_mel"])
        print(f"stage=stage-reuse-checkpoint path={item['stage_checkpoint']}", flush=True)


def _precompute_reused_stages(wav: torch.Tensor, starts: list[int],
                              chunk_samples: int, mel_basis: torch.Tensor,
                              args, work_dir: Path,
                              timing: dict | None = None,
                              bypass_indices: set[int] | None = None) -> int:
    """Bounded prepass; failure leaves normal per-window inference available."""
    channels, original_length = wav.shape
    plans = []
    for channel in range(channels):
        for index, start in enumerate(starts):
            if bypass_indices and index in bypass_indices:
                continue
            window = _short_tail_window(
                chunk_samples, start, original_length,
                args.experimental_short_tail and index == len(starts) - 1,
                args.experimental_short_tail_frames)
            prefix = _stage_reuse_prefix(channel, index, channels,
                                         window // HOP if window < chunk_samples else 0)
            checkpoint = work_dir / f"{prefix}.after_ddim.npz"
            base = prefix.split(".tail")[0]
            if (work_dir / f"{base}.npy").is_file() or checkpoint.is_file() \
                    or (work_dir / f"{base}.tail256-fallback.json").is_file() \
                    or (work_dir / f"{base}.short-tail-fallback.json").is_file():
                continue
            plans.append((channel, index, start, window, checkpoint))
    if len(plans) < 2:
        print(f"stage=stage-reuse-deferred windows={len(plans)} "
              "reason=too-few-windows fallback=normal", flush=True)
        return 0
    started = awake_seconds()

    def finish() -> int:
        if timing is not None:
            timing["seconds"] = max(0.0, awake_seconds() - started)
            timing["paths"] = {checkpoint for _, _, _, _, checkpoint in plans
                               if checkpoint.is_file()}
            print(f"stage=stage-reuse-timing seconds={timing['seconds']:.2f} "
                  f"checkpoints={len(timing['paths'])}", flush=True)
        return completed

    max_windows = getattr(args, "experimental_gpu_stage_reuse_max_windows", 4)
    if max_windows not in (4, 12):
        raise ValueError("GPU stage reuse batch must be 4 or 12 windows")
    print(f"stage=stage-reuse-start windows={len(plans)} max_batch={max_windows}", flush=True)
    completed = 0
    total = channels * len(starts)
    for frames in sorted({window // HOP for _, _, _, window, _ in plans}, reverse=True):
        same_shape = [plan for plan in plans if plan[3] // HOP == frames]
        for offset in range(0, len(same_shape), max_windows):
            group = same_shape[offset:offset + max_windows]
            if len(group) < 2:
                continue
            group_key = "-".join(f"c{channel:02d}i{index:05d}"
                                 for channel, index, _, _, _ in group)
            folder = work_dir / f"stage-reuse-{frames}-{group_key}"
            folder.mkdir(parents=True, exist_ok=True)
            try:
                items = []
                for channel, index, start, window, checkpoint in group:
                    seed = args.seed
                    item = _prepare_stage_reuse_item(
                        wav[channel, start:min(start + chunk_samples, original_length)],
                        mel_basis, window, seed,
                        folder / f"channel_{channel:02d}_chunk_{index:05d}")
                    item["stage_checkpoint"] = checkpoint
                    items.append(item)
                    print(f"stage=stage-reuse-prepared channel={channel} chunk={index} "
                          f"frames={frames}", flush=True)
                active_item = [0]

                def on_line(line):
                    import re
                    fraction = None
                    match = re.search(r"stage=batch-conditioner-complete item=(\d+)/(\d+)", line)
                    if match:
                        fraction = 0.15 * int(match.group(1)) / len(group)
                    match = re.search(r"stage=batch-ddim-start item=(\d+)/(\d+)", line)
                    if match:
                        active_item[0] = int(match.group(1))
                    match = re.search(r"stage=directml-ddim-step step=(\d+)/(\d+)", line)
                    if match and active_item[0]:
                        fraction = 0.15 + 0.85 * (
                            active_item[0] - 1 + int(match.group(1)) / int(match.group(2))) / len(group)
                    if fraction is not None:
                        value = 0.08 + 0.38 * (completed + len(group) * fraction) / total
                        print(f"bridge_progress={value:.5f} chunks_done=0 chunks_total={total} "
                              "measured_chunks=0 measured_seconds=0", flush=True)
                _run_stage_reuse_group(items,
                                       args.experimental_conditioner_directml_python,
                                       args.experimental_ddpm_directml_python,
                                       args.experimental_conditioner_directml_model,
                                       args.experimental_ddpm_directml_model_dir,
                                       args.steps, args.guidance, folder, on_line,
                                       fast_unprofiled=getattr(args, "experimental_gpu_stage_fast", False),
                                       max_windows=max_windows,
                                       fixed_ddim_shape=getattr(args, "experimental_ddim_fixed_shape", False),
                                       fixed_ddim_shape_100=getattr(args, "experimental_ddim_fixed_shape_100", False))
                completed += len(group)
            except Exception as exc:
                print(f"stage=stage-reuse-failed type={type(exc).__name__} "
                      f"detail={exc} fallback=normal-per-window", flush=True)
                return finish()
    print(f"stage=stage-reuse-complete windows={completed}/{len(plans)}", flush=True)
    return finish()


def _precompute_grouped_gpu_tail(work_dir: Path, precomputed_paths: set[Path],
                                 args, channels: int, starts: list[int],
                                 chunk_samples: int,
                                 original_length: int | None = None) -> tuple[set[Path], float]:
    """Commit bounded GPU VAE/vocoder groups; leave failures to the normal path.

    Each child owns exactly one GPU model. No production checkpoint is
    published until both child processes have exited and all tensors validate.
    """
    if args.resume or not precomputed_paths:
        print("stage=grouped-gpu-tail-deferred reason=resume-or-no-precompute", flush=True)
        return set(), 0.0
    if original_length is None:
        original_length = starts[-1] + chunk_samples
    candidates_by_frames: dict[int, list[tuple]] = {}
    for channel in range(channels):
        for index, start in enumerate(starts):
            window = _short_tail_window(
                chunk_samples, start, original_length,
                getattr(args, "experimental_short_tail", False) and index == len(starts) - 1,
                getattr(args, "experimental_short_tail_frames", 256))
            frames = window // HOP
            if frames != 512 and not (
                    getattr(args, "experimental_grouped_short_tail", False)
                    and frames == 128):
                continue
            prefix = _stage_reuse_prefix(channel, index, channels,
                                         frames if frames != 512 else 0)
            checkpoint = work_dir / f"{prefix}.after_ddim.npz"
            if checkpoint in precomputed_paths and checkpoint.is_file():
                hybrid = work_dir / f"{prefix}.hybrid-vocoder"
                if not (hybrid / "vocoder.npz").is_file():
                    candidates_by_frames.setdefault(frames, []).append(
                        (prefix, checkpoint, hybrid, frames))
    candidates = [item for group in candidates_by_frames.values() for item in group]
    if len(candidates) < 2:
        print(f"stage=grouped-gpu-tail-deferred reason=too-few-windows count={len(candidates)}",
              flush=True)
        return set(), 0.0
    started = awake_seconds()
    committed: set[Path] = set()
    group_size = getattr(args, "experimental_grouped_gpu_tail_windows", 2)
    if group_size not in (2, 4, 8, 12):
        raise ValueError("Grouped GPU tail supports 2, 4, 8, or 12 windows")
    pending = [same_shape[offset:offset + (2 if frames == 128 else group_size)]
               for frames, same_shape in candidates_by_frames.items()
               for offset in range(0, len(same_shape), 2 if frames == 128 else group_size)]
    group_number = 0
    while pending:
        group = [item for item in pending.pop(0) if item[1] not in committed]
        if len(group) < 2:
            continue
        frames = group[0][3]
        window_samples = frames * HOP
        folder = work_dir / f"grouped-gpu-tail-g{group_number:03d}"
        group_number += 1
        vae_dir = folder / "vae"
        vocoder_dir = folder / "vocoder"
        try:
            vae_dir.mkdir(parents=True, exist_ok=True)
            vocoder_dir.mkdir(parents=True, exist_ok=True)
            for local in range(len(group)):
                (folder / f"handoff_{local:02d}").mkdir(parents=True, exist_ok=True)
            print(f"stage=grouped-gpu-tail-start windows={','.join(item[0] for item in group)}",
                  flush=True)
            vae_command = [
                str(args.experimental_gpu_vae_python),
                str(Path(__file__).with_name("audio_sr_vae_window_reuse_trial.py")),
                "--worker", "--latent-inputs", *(str(item[1]) for item in group),
                "--output-dir", str(vae_dir),
                "--gpu-python", str(args.experimental_gpu_vae_python),
                "--checkpoint", str(args.vocoder_checkpoint),
                "--audiosr-site-packages",
                str(args.vocoder_python.parent.parent / "Lib" / "site-packages"),
                "--min-start-free-gib", "5.0", "--min-running-free-gib", "3.5",
                "--gpu-reserve-mib", "128",
                *(["--allow-short-tail"] if frames == 128 else []),
            ]
            _run_stage_reuse_worker(vae_command, timeout_seconds=600,
                                    label="grouped-gpu-vae-worker")
            decoded_arrays = []
            for local, (_, checkpoint, _, _) in enumerate(group):
                with np.load(checkpoint, allow_pickle=False) as saved:
                    samples = saved["samples"].copy()
                    lowpass_mel = saved["lowpass_mel"].copy()
                    lowpass_wave = saved["lowpass_wave"].copy()
                with np.load(vae_dir / f"decoded_{local:02d}.npz", allow_pickle=False) as saved:
                    decoded = saved["decoded"].copy()
                if (samples.shape != (1, 16, frames // 8, 32) or samples.dtype != np.float32
                        or lowpass_mel.shape != (frames, 256) or lowpass_mel.dtype != np.float32
                        or lowpass_wave.ndim != 1
                        or abs(lowpass_wave.size - window_samples) > HOP
                        or lowpass_wave.dtype != np.float32
                        or decoded.shape != (1, frames, 256) or decoded.dtype != np.float32
                        or not all(np.isfinite(value).all() for value in
                                   (samples, lowpass_mel, lowpass_wave, decoded))):
                    raise ValueError(f"Invalid grouped GPU VAE/checkpoint input: {checkpoint}")
                if lowpass_wave.size < window_samples:
                    lowpass_wave = np.pad(lowpass_wave, (0, window_samples - lowpass_wave.size))
                elif lowpass_wave.size > window_samples:
                    lowpass_wave = lowpass_wave[:window_samples]
                handoff = folder / f"handoff_{local:02d}"
                _atomic_npz(handoff / "decoded.npz", decoded=decoded)
                _atomic_npz(handoff / "prepared.npz", lowpass_mel=lowpass_mel,
                            lowpass_wave=lowpass_wave)
                decoded_arrays.append((decoded, lowpass_mel, lowpass_wave))
            vocoder_command = [
                str(args.vocoder_gpu_python),
                str(Path(__file__).with_name("audio_sr_vocoder_window_reuse_trial.py")),
                "--worker", "--work-dirs",
                *(str(folder / f"handoff_{local:02d}") for local in range(len(group))),
                "--output-dir", str(vocoder_dir),
                "--gpu-python", str(args.vocoder_gpu_python),
                "--checkpoint", str(args.vocoder_checkpoint),
                "--generator-source", str(args.vocoder_gpu_generator_source),
                "--min-start-free-gib", "5.0", "--min-running-free-gib", "3.5",
                "--gpu-reserve-mib", "128",
                *(["--allow-short-tail"] if frames == 128 else []),
            ]
            for attempt in (1, 2):
                try:
                    _run_stage_reuse_worker(vocoder_command,
                                            timeout_seconds=450 * len(group),
                                            label=f"grouped-gpu-vocoder-worker-attempt-{attempt}")
                    break
                except RuntimeError as exc:
                    message = str(exc).lower()
                    allocation_failure = ("could not allocate tensor" in message
                                          or "not enough gpu video memory" in message
                                          or "gpu local budget guard" in message)
                    if attempt == 2 or len(group) != 4 or not allocation_failure:
                        raise
                    print("stage=grouped-gpu-tail-oom-retry attempt=2 "
                          "reason=directml-allocation fresh_worker=true cooldown_seconds=10", flush=True)
                    time.sleep(10)
                    vocoder_dir = folder / "vocoder-retry"
                    vocoder_dir.mkdir()
                    vocoder_command[vocoder_command.index("--output-dir") + 1] = str(vocoder_dir)
            tile_arrays = []
            for local in range(len(group)):
                tiles = []
                for tile in range(frames // 128):
                    path = vocoder_dir / f"window_{local:02d}" / f"vocoder_tile_{tile:03d}.npz"
                    with np.load(path, allow_pickle=False) as saved:
                        value = saved["waveform"].copy()
                    if (value.shape != (1, 1, 128 * HOP) or value.dtype != np.float32
                            or not np.isfinite(value).all()):
                        raise ValueError(f"Invalid grouped GPU vocoder tile: {path}")
                    tiles.append(value)
                tile_arrays.append(tiles)
            # Publish all validated tensors. vocoder.npz is the per-window
            # commit marker and is written last, after the recoverable tiles.
            for local, (_, checkpoint, hybrid, _) in enumerate(group):
                hybrid.mkdir(parents=True, exist_ok=True)
                decoded, lowpass_mel, lowpass_wave = decoded_arrays[local]
                _atomic_npz(hybrid / "decoded.npz", decoded=decoded)
                _atomic_npz(hybrid / "prepared.npz", lowpass_mel=lowpass_mel,
                            lowpass_wave=lowpass_wave)
                for tile, value in enumerate(tile_arrays[local]):
                    _atomic_npz(hybrid / f"vocoder_tile_{tile:03d}.npz", waveform=value)
                _atomic_npz(hybrid / "vocoder.npz",
                            waveform=np.concatenate(tile_arrays[local], axis=-1))
                committed.add(checkpoint)
                print(f"stage=grouped-gpu-tail-committed checkpoint={hybrid / 'vocoder.npz'}",
                      flush=True)
            fraction = len(committed) / len(candidates)
            print(f"bridge_progress={0.50 + 0.15 * fraction:.5f} chunks_done=0 "
                  f"chunks_total={channels * len(starts)} measured_chunks=0 measured_seconds=0",
                  flush=True)
        except Exception as exc:
            message = str(exc).lower()
            allocation_failure = ("could not allocate tensor" in message
                                  or "not enough gpu video memory" in message
                                  or "gpu local budget guard" in message)
            if len(group) > 4 and allocation_failure:
                smaller = 8 if len(group) > 8 else 4
                fallback = f"fresh-{smaller}-window-groups"
                pending[0:0] = [group[:smaller], group[smaller:]]
            elif len(group) == 4:
                fallback = "two-window-groups"
                pending[0:0] = [group[:2], group[2:]]
            else:
                fallback = "normal-per-window"
            print(f"stage=grouped-gpu-tail-failed type={type(exc).__name__} "
                  f"detail={exc} fallback={fallback}",
                  flush=True)
            if fallback == "normal-per-window":
                break
    elapsed = max(0.0, awake_seconds() - started)
    print(f"stage=grouped-gpu-tail-complete windows={len(committed)}/{len(candidates)} "
          f"seconds={elapsed:.2f}", flush=True)
    return committed, elapsed


def _chunk_timing_sample(partial_resume: bool, checkpoint: Path,
                         precomputed_paths: set[Path], precompute_share: float,
                         chunk_seconds: float) -> float | None:
    """Account for batched GPU work; exclude checkpoints from earlier runs."""
    if checkpoint in precomputed_paths:
        return chunk_seconds + precompute_share
    if not partial_resume:
        return chunk_seconds
    return None


def _write_pcm24(path: Path, audio: torch.Tensor, rate: int = SAMPLE_RATE):
    """Write standards-compliant 24-bit PCM WAV using only the stdlib."""
    samples = audio.detach().cpu().numpy().astype(np.float64)
    if samples.ndim == 1:
        channels = 1
    elif samples.ndim == 2 and samples.shape[0] in (1, 2):
        channels = samples.shape[0]
        samples = samples.T.reshape(-1)
    else:
        raise ValueError(f"Expected mono or stereo channels-first audio, got {samples.shape}")
    samples = np.clip(samples, -1.0, 1.0 - (1.0 / 8_388_608.0))
    quantized = np.rint(samples * 8_388_608.0).astype(np.int32)
    packed = np.empty((quantized.size, 3), dtype=np.uint8)
    packed[:, 0] = quantized & 0xFF
    packed[:, 1] = (quantized >> 8) & 0xFF
    packed[:, 2] = (quantized >> 16) & 0xFF
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(3)
        writer.setframerate(rate)
        writer.writeframes(packed.tobytes())


def _atomic_json(path: Path, data):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _save_chunk(path: Path, audio: torch.Tensor):
    """Commit a chunk atomically, so an interrupted write is never resumed."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, audio.detach().cpu().numpy().astype(np.float32, copy=False))
    os.replace(temporary, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--model-variant", choices=("basic", "speech"), default="basic")
    ap.add_argument("--device", default="CPU")
    ap.add_argument("--require-gpu", action="store_true",
                    help="Fail if any OpenVINO model cannot run on the requested GPU")
    ap.add_argument("--threads", type=int, default=2,
                    help="CPU threads for OpenVINO and PyTorch inference (default: 2)")
    ap.add_argument("--vocoder-backend", choices=("openvino", "pytorch"),
                    default="openvino")
    ap.add_argument("--vocoder-python", type=Path,
                    help="Python in the separate AudioSR/PyTorch environment")
    ap.add_argument("--vocoder-checkpoint", type=Path,
                    help="AudioSR basic pytorch_model.bin containing HiFi-GAN weights")
    ap.add_argument("--vocoder-gpu-python", type=Path,
                    help="Opt-in DirectML Python for parallel vocoder tiles; falls back to CPU")
    ap.add_argument("--vocoder-gpu-generator-source", type=Path,
                    help="HiFi-GAN models.py from the CPU AudioSR installation")
    ap.add_argument("--vocoder-timeout-seconds", type=float, default=1200)
    ap.add_argument("--vocoder-tile-frames", type=int, choices=(0, 128), default=0,
                    help="0 uses the original full inference; 128 checkpoints bounded vocoder tiles")
    ap.add_argument("--vocoder-parallel-cpu-gpu", action="store_true",
                    help="Experimental: reserve tile 0 for CPU while one DirectML worker handles other tiles")
    ap.add_argument("--vocoder-min-free-gib", type=float, default=4.0)
    ap.add_argument("--vocoder-min-running-free-gib", type=float, default=1.5)
    ap.add_argument("--low-memory", action="store_true",
                    help="Compile one model at a time and release it after its last use; slower for multi-chunk files")
    ap.add_argument("--window-seconds", choices=("auto", "5.12", "10.24"), default="auto",
                    help="Auto uses a validated 5.12s window for short CPU or DirectML DDPM jobs")
    default_window_report = (Path(os.environ["LOCALAPPDATA"]) / "OpenVINOBridge" / "window-validation.json"
                             if os.environ.get("LOCALAPPDATA") else Path(tempfile.gettempdir()) / "OpenVINOBridge" / "window-validation.json")
    ap.add_argument("--window-validation-report", type=Path, default=default_window_report)
    ap.add_argument("--steps", type=int, default=50, help="DDIM steps (1-100; default: 50)")
    ap.add_argument("--guidance", type=float, default=3.5, help="Classifier-free guidance (default: 3.5)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-rms", choices=("off", "intel-per-channel"), default="off",
                    help="Restore each channel's source RMS per model window before crossfading")
    ap.add_argument("--experimental-ddpm-directml-python", type=Path,
                    help="Isolated full-chunk DirectML DDPM trial (not enabled by Audacity)")
    ap.add_argument("--experimental-ddpm-directml-model-dir", type=Path)
    ap.add_argument("--experimental-ddpm-directml-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--experimental-ddpm-fp32-validation-report", type=Path)
    ap.add_argument("--experimental-ddpm-directml-fallback-cpu", action="store_true")
    ap.add_argument("--experimental-conditioner-directml-python", type=Path)
    ap.add_argument("--experimental-conditioner-directml-model", type=Path)
    ap.add_argument("--experimental-gpu-overlap", action="store_true",
                    help="Preload separate DirectML diffusion/vocoder workers while CPU prepares a chunk")
    ap.add_argument("--experimental-gpu-mel-helper", action="store_true",
                    help="Third model-free GPU worker for bounded mel projection (auto-disables on failure/slowness)")
    ap.add_argument("--experimental-gpu-vae-python", type=Path,
                    help="Isolated DirectML VAE decoder; OpenVINO CPU fallback on failure")
    ap.add_argument("--experimental-short-tail", action="store_true",
                    help="Try a short final FP32 GPU window; retry at 5.12 seconds on failure")
    ap.add_argument("--experimental-short-tail-frames", type=int, choices=(128, 256),
                    default=256, help="Try 1.28 seconds when the final remainder fits; otherwise 2.56 seconds")
    ap.add_argument("--experimental-gpu-stage-reuse", action="store_true",
                    help="Batch equal-shape windows with sequential GPU conditioner/DDIM session reuse")
    ap.add_argument("--experimental-gpu-stage-reuse-max-windows", type=int,
                    choices=(4, 12), default=4,
                    help="Experimental stage reuse group limit; 12 requires the isolated trial gate")
    ap.add_argument("--experimental-gpu-stage-fast", action="store_true",
                    help="Skip per-node GPU profiler traces for validated stage-reuse batches")
    ap.add_argument("--experimental-ddim-fixed-shape", action="store_true",
                    help="Opt-in fixed dimensions for validated FP32 50-step 5.12-second batches")
    ap.add_argument("--experimental-ddim-fixed-shape-100", action="store_true",
                    help="Extend validated fixed dimensions to FP32 100-step batches")
    ap.add_argument("--experimental-grouped-gpu-tail", action="store_true",
                    help="Checkpoint bounded VAE then vocoder groups with sequential GPU model reuse")
    ap.add_argument("--experimental-grouped-short-tail", action="store_true",
                    help="Group two validated 1.28-second GPU tails sequentially")
    ap.add_argument("--experimental-grouped-gpu-tail-windows", type=int,
                    choices=(2, 4, 8, 12), default=2,
                    help="Bounded VAE/vocoder group size; allocation failures retry with fresh smaller groups")
    ap.add_argument("--confirm-gpu-risk", action="store_true")
    silence_options = ap.add_mutually_exclusive_group()
    silence_options.add_argument("--experimental-silence-bypass", dest="silence_bypass",
                                 action="store_true",
                                 help="Diagnostic only: bypass exact-zero and quiet final windows")
    silence_options.add_argument("--no-silence-bypass", dest="silence_bypass",
                                 action="store_false",
                                 help="Use the Intel-style model path for every window (default)")
    ap.set_defaults(silence_bypass=False)
    ap.add_argument("--resume", action="store_true",
                    help="Reuse completed chunks from the matching .audiosr-work folder")
    args = ap.parse_args()

    try:
        validate_device(args.device)
    except ValueError as exc:
        ap.error(str(exc))
    if args.require_gpu and args.device == "CPU":
        ap.error("--require-gpu needs --device GPU or GPU.<index>")
    if args.device != "CPU":
        available = ov.Core().available_devices
        print(f"stage=openvino-devices available={','.join(available)} "
              f"requested={args.device}", flush=True)
        if not device_available(args.device, available):
            ap.error(f"OpenVINO GPU {args.device} is unavailable; check Intel graphics drivers")
        if not args.low_memory:
            args.low_memory = True
            print("stage=openvino-gpu-low-memory enabled=1", flush=True)

    if args.threads < 1:
        ap.error("--threads must be at least 1")
    if args.vocoder_parallel_cpu_gpu and (
            args.vocoder_backend != "pytorch" or args.vocoder_tile_frames != 128
            or not args.vocoder_gpu_python or not args.vocoder_gpu_generator_source):
        ap.error("CPU/GPU vocoder parallelism requires PyTorch, 128-frame tiles, and DirectML worker paths")
    if not 1 <= args.steps <= 100:
        ap.error("--steps must be between 1 and 100")
    if bool(args.experimental_ddpm_directml_python) != bool(args.experimental_ddpm_directml_model_dir):
        ap.error("Experimental DirectML DDPM requires both Python and model directory")
    if args.experimental_ddpm_directml_fallback_cpu and not args.experimental_ddpm_directml_python:
        ap.error("DirectML CPU fallback requires the experimental DirectML DDPM option")
    if bool(args.experimental_conditioner_directml_python) != bool(args.experimental_conditioner_directml_model):
        ap.error("DirectML conditioner requires both Python and model")
    if args.experimental_conditioner_directml_python:
        if not args.confirm_gpu_risk:
            ap.error("DirectML conditioner requires --confirm-gpu-risk")
        if not args.experimental_conditioner_directml_python.is_file() \
                or not args.experimental_conditioner_directml_model.is_file():
            ap.error("DirectML conditioner Python or model is missing")
    if args.experimental_ddpm_directml_precision == "fp32" and not args.experimental_ddpm_directml_python:
        ap.error("FP32 precision requires DirectML DDPM")
    if args.experimental_ddpm_directml_python:
        if not args.confirm_gpu_risk:
            ap.error("Experimental DirectML DDPM requires --confirm-gpu-risk")
        if not args.experimental_ddpm_directml_python.is_file():
            ap.error("DirectML DDPM Python does not exist")
        if not (args.experimental_ddpm_directml_model_dir / "ddpm.onnx").is_file():
            ap.error("DirectML DDPM model is missing")
    if args.experimental_ddpm_directml_precision == "fp32" and not args.experimental_ddpm_fp32_validation_report:
        ap.error("FP32 requires a validated short-window report")
    if args.experimental_gpu_overlap and (not args.experimental_ddpm_directml_python
                                           or not args.vocoder_gpu_python or args.vocoder_tile_frames != 128):
        ap.error("GPU overlap requires DirectML diffusion and 128-frame DirectML vocoder tiles")
    if args.experimental_gpu_overlap and args.device.upper() != "CPU":
        ap.error("The main OpenVINO runner must remain on CPU for GPU overlap")
    if args.experimental_gpu_mel_helper and not args.experimental_gpu_overlap:
        ap.error("GPU mel helper requires --experimental-gpu-overlap")
    if args.experimental_gpu_vae_python:
        if not args.confirm_gpu_risk:
            ap.error("Experimental GPU VAE requires --confirm-gpu-risk")
        if args.vocoder_backend != "pytorch" or not args.vocoder_python or not args.vocoder_checkpoint:
            ap.error("Experimental GPU VAE requires the PyTorch vocoder runtime and checkpoint")
        if not args.experimental_gpu_vae_python.is_file():
            ap.error("DirectML VAE Python does not exist")
    if args.experimental_short_tail and not (
            args.experimental_ddpm_directml_precision == "fp32"
            and args.experimental_ddpm_directml_python
            and args.experimental_conditioner_directml_python
            and args.experimental_gpu_vae_python
            and args.vocoder_gpu_python and args.vocoder_tile_frames == 128
            and args.vocoder_backend == "pytorch" and args.confirm_gpu_risk):
        ap.error("Short GPU tail needs FP32 GPU conditioner, DDIM, VAE and tiled vocoder")
    if args.experimental_gpu_stage_reuse and not (
            args.experimental_ddpm_directml_precision == "fp32"
            and args.experimental_ddpm_directml_python
            and args.experimental_conditioner_directml_python
            and args.confirm_gpu_risk):
        ap.error("GPU stage reuse needs FP32 DirectML conditioner and DDIM")
    if args.experimental_gpu_stage_fast and not args.experimental_gpu_stage_reuse:
        ap.error("Fast GPU stages require GPU stage reuse")
    if args.experimental_ddim_fixed_shape and not (
            args.experimental_gpu_stage_reuse
            and args.experimental_ddpm_directml_precision == "fp32"):
        ap.error("Fixed DDIM shape requires FP32 GPU stage reuse")
    if args.experimental_ddim_fixed_shape_100 and not args.experimental_ddim_fixed_shape:
        ap.error("100-step fixed DDIM shape requires the base fixed-shape path")
    if (args.experimental_gpu_stage_reuse_max_windows != 4
            and not args.experimental_gpu_stage_reuse):
        ap.error("Long GPU stage reuse requires enabled GPU stage reuse")
    if args.experimental_grouped_gpu_tail and not (
            args.experimental_gpu_stage_reuse and args.experimental_gpu_vae_python
            and args.vocoder_gpu_python and args.vocoder_gpu_generator_source
            and args.vocoder_backend == "pytorch" and args.vocoder_tile_frames == 128
            and args.experimental_ddpm_directml_precision == "fp32"
            and args.confirm_gpu_risk):
        ap.error("Grouped GPU tail needs FP32 GPU stage reuse, GPU VAE and 128-frame GPU vocoder")
    if args.experimental_grouped_short_tail and not (
            args.experimental_grouped_gpu_tail and args.experimental_short_tail
            and args.experimental_short_tail_frames == 128):
        ap.error("Grouped short tail requires enabled 1.28-second FP32 tail and GPU grouping")
    if args.vocoder_backend != "pytorch" and (args.vocoder_gpu_python or args.vocoder_gpu_generator_source):
        ap.error("DirectML vocoder options require --vocoder-backend pytorch")
    if args.vocoder_backend == "pytorch":
        if args.device.upper() != "CPU":
            ap.error("The hybrid bridge is CPU-only on this PC; use --device CPU")
        if not args.vocoder_python or not args.vocoder_python.is_file():
            ap.error("--vocoder-python must name an existing Python executable")
        if not args.vocoder_checkpoint or not args.vocoder_checkpoint.is_file():
            ap.error("--vocoder-checkpoint must name an existing AudioSR basic checkpoint")
        if bool(args.vocoder_gpu_python) != bool(args.vocoder_gpu_generator_source):
            ap.error("DirectML requires both --vocoder-gpu-python and --vocoder-gpu-generator-source")
        if args.vocoder_gpu_python:
            if args.vocoder_tile_frames != 128:
                ap.error("DirectML parallel tiles require --vocoder-tile-frames 128")
            if not args.vocoder_gpu_python.is_file() or not args.vocoder_gpu_generator_source.is_file():
                ap.error("DirectML Python or generator source does not exist")
            if args.vocoder_gpu_python.resolve() == args.vocoder_python.resolve():
                ap.error("DirectML Python must be separate from CPU AudioSR Python")
        if args.vocoder_timeout_seconds <= 0 or args.vocoder_min_free_gib <= 0 \
                or args.vocoder_min_running_free_gib <= 0:
            ap.error("Hybrid vocoder timeout and free-memory limits must be positive")
        if not args.low_memory:
            print("hybrid-vocoder: enabling low-memory OpenVINO model loading", flush=True)
            args.low_memory = True

    # Keep Torch/torchaudio CPU work bounded too. Previously --threads only
    # constrained OpenVINO, allowing preprocessing and postprocessing to
    # oversubscribe the machine and consume excessive memory/time.
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError as exc:
        print(f"warning=could-not-set-torch-interop-threads detail={exc}", flush=True)
    print(
        f"torch_threads=intra:{torch.get_num_threads()} interop:1 "
        f"openvino_threads={args.threads}",
        flush=True,
    )

    print("stage=load-input", flush=True)
    wav = load_audio(args.input, preserve_channels=True)
    if wav.ndim != 2 or wav.shape[0] not in (1, 2):
        raise ValueError(f"AudioSR bridge supports mono/stereo input; got shape {tuple(wav.shape)}")
    channels, original_length = wav.shape
    print(f"input={args.input} channels={channels} samples_per_channel={original_length} rate={SAMPLE_RATE}", flush=True)
    short_validated = _short_window_validated(args.models, args.window_validation_report)
    short_gpu_validated = False
    if (args.experimental_ddpm_directml_model_dir and short_validated
            and _needs_short_gpu_validation(args.window_seconds,
                                            args.experimental_ddpm_directml_precision,
                                            original_length)):
        if args.experimental_ddpm_directml_precision == "fp32":
            short_gpu_validated, validation_reason = _fp32_short_window_validated(
                args.experimental_ddpm_directml_model_dir,
                args.experimental_ddpm_fp32_validation_report)
        else:
            short_gpu_validated, validation_reason = short_gpu_window_validated(
                args.experimental_ddpm_directml_model_dir,
                _model_paths(args.models)["ddpm"])
        print(f"stage=short-gpu-validation passed={short_gpu_validated} "
              f"reason={validation_reason}", flush=True)
    try:
        if args.experimental_ddpm_directml_precision == "fp32" and args.window_seconds == "10.24":
            ap.error("FP32 DirectML DDPM has only passed the 5.12-second model-window gate")
        effective_window = ("5.12" if args.experimental_ddpm_directml_precision == "fp32"
                            and args.window_seconds == "auto" else args.window_seconds)
        chunk_samples = _choose_chunk_samples(
            original_length, effective_window,
            bool(args.experimental_ddpm_directml_python), short_validated,
            short_gpu_validated)
    except ValueError as exc:
        ap.error(str(exc))
    frames = chunk_samples // HOP
    if frames == 512 and args.vocoder_backend == "openvino":
        if args.window_seconds == "auto":
            chunk_samples = CHUNK_SAMPLES
            frames = 1024
            print("stage=select-window short-openvino-vocoder-unvalidated fallback=10.24", flush=True)
        else:
            ap.error("5.12-second OpenVINO vocoder has not passed the short-window validation")
    print(f"stage=select-window seconds={chunk_samples / SAMPLE_RATE:.2f} "
          f"frames={frames} mode={args.window_seconds} short_validated={short_validated}", flush=True)
    if args.experimental_short_tail and not short_gpu_validated:
        ap.error("Short GPU tail needs the validated FP32 5.12-second path")

    # Process validated 5.12s or 10.24s windows with 100ms crossfades.
    overlap = 4_800
    chunk_step = chunk_samples - overlap
    starts = [0]
    while starts[-1] + chunk_samples < original_length:
        starts.append(starts[-1] + chunk_step)
    print(f"stage=prepare-chunks count={len(starts)} chunk_seconds={chunk_samples / SAMPLE_RATE:.2f} "
          f"overlap_seconds={overlap / SAMPLE_RATE:.2f} steps={args.steps} guidance={args.guidance}",
          flush=True)
    bypass_decisions = {}
    if args.silence_bypass:
        source_frames = wav.detach().cpu().transpose(0, 1).numpy()
        decisions = classify_windows(source_frames, starts, chunk_samples, SAMPLE_RATE)
        bypass_decisions = {item["index"]: item for item in decisions
                            if item["decision"] != "process_normally"}
        print(f"stage=silence-bypass-policy policy={POLICY_NAME} "
              f"windows={len(bypass_decisions)}/{len(starts)}", flush=True)
    mel_basis = None
    models = None
    if len(bypass_decisions) < len(starts):
        mel_basis = load_mel_basis(args.models)
        streams = "1" if args.device.upper().startswith("CPU") else "device-default"
        print(f"stage=prepare-models device={args.device} threads={args.threads} streams={streams} "
              f"low_memory={args.low_memory}", flush=True)
        cache_dir = args.window_validation_report.parent / "compiled-model-cache"
        models = compile_models(args.models, args.device, args.threads, args.low_memory,
                                skip_vocoder=args.vocoder_backend == "pytorch", frames=frames,
                                cache_dir=cache_dir, variant=args.model_variant,
                                require_gpu=args.require_gpu)
        if not args.low_memory:
            _memory_note("all-models-compiled")
    else:
        print("stage=prepare-models-skipped reason=all-windows-bypassed", flush=True)

    work_dir = args.output.with_name(args.output.name + ".audiosr-work")
    work_dir.mkdir(parents=True, exist_ok=True)
    input_stat = args.input.stat()
    manifest = {
        "checkpoint_schema": 3,
        "model_variant": args.model_variant,
        "input": str(args.input.resolve()),
        "input_size": input_stat.st_size,
        "input_mtime_ns": input_stat.st_mtime_ns,
        "samples": original_length,
        "channels": channels,
        "sample_rate": SAMPLE_RATE,
        "models": str(args.models.resolve()),
        "device": args.device,
        "threads": args.threads,
        "low_memory": args.low_memory,
        "conditioning_resampler": "exact_rate_soxr_v1",
        "vocoder_backend": args.vocoder_backend,
        "vocoder_tile_frames": args.vocoder_tile_frames,
        "vocoder_checkpoint": str(args.vocoder_checkpoint.resolve())
        if args.vocoder_checkpoint else "",
        "vocoder_checkpoint_size": args.vocoder_checkpoint.stat().st_size
        if args.vocoder_checkpoint else 0,
        "vocoder_checkpoint_mtime_ns": args.vocoder_checkpoint.stat().st_mtime_ns
        if args.vocoder_checkpoint else 0,
        "steps": args.steps,
        "guidance": args.guidance,
        "seed": args.seed,
        "seed_schedule": "same_seed_each_window_v1",
        "output_rms": args.output_rms,
        "ddpm_backend": ("directml-fp32-experimental-v1"
                         if args.experimental_ddpm_directml_python
                         and args.experimental_ddpm_directml_precision == "fp32" else
                         "directml-experimental-v1" if args.experimental_ddpm_directml_python
                         else "openvino-cpu"),
        "ddpm_directml_model": (str(args.experimental_ddpm_directml_model_dir.resolve())
                                if args.experimental_ddpm_directml_model_dir else ""),
        "ddpm_directml_fallback_cpu": args.experimental_ddpm_directml_fallback_cpu,
        "conditioner_backend": ("directml-fp32-onnx-experimental-v1"
                                if args.experimental_conditioner_directml_python else "openvino-cpu"),
        "conditioner_model": (str(args.experimental_conditioner_directml_model.resolve())
                              if args.experimental_conditioner_directml_model else ""),
        "gpu_vae_backend": "directml-experimental-v1" if args.experimental_gpu_vae_python else "openvino-cpu",
        "chunk_samples": chunk_samples,
        "short_tail_policy": (f"fp32-gpu-tail{args.experimental_short_tail_frames}-v1"
                              if args.experimental_short_tail else "off"),
        "silence_bypass_policy": POLICY_NAME if args.silence_bypass else "off",
        "stage_reuse_policy": (("fp32-sequential-batch-fixed-shape-100-eligible-v2"
                                if args.experimental_ddim_fixed_shape_100 else
                                "fp32-sequential-batch-fixed-shape-eligible-v1"
                                if args.experimental_ddim_fixed_shape else "fp32-sequential-batch-v1")
                               if args.experimental_gpu_stage_reuse else "off"),
        "grouped_gpu_tail_policy": ("vae-vocoder-sequential-short128-v2"
                                    if args.experimental_grouped_short_tail else
                                    "vae-vocoder-sequential-pairs-v1"
                                    if args.experimental_grouped_gpu_tail else "off"),
        "overlap_samples": overlap,
    }
    manifest_path = work_dir / "run.json"
    if args.resume:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"No checkpoint manifest to resume: {manifest_path}")
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Thread count and final output RMS are independent of the raw model
        # checkpoints. The latter may be changed for an offline A/B on resume.
        output_only = ("threads", "output_rms")
        previous_identity = {key: value for key, value in previous.items() if key not in output_only}
        current_identity = {key: value for key, value in manifest.items() if key not in output_only}
        previous_identity.setdefault("channels", 1)
        previous_identity.setdefault("model_variant", "basic")
        previous_identity.setdefault("vocoder_tile_frames", 0)
        previous_identity.setdefault("ddpm_backend", "openvino-cpu")
        previous_identity.setdefault("ddpm_directml_model", "")
        previous_identity.setdefault("ddpm_directml_fallback_cpu", False)
        previous_identity.setdefault("conditioner_backend", "openvino-cpu")
        previous_identity.setdefault("conditioner_model", "")
        previous_identity.setdefault("gpu_vae_backend", "openvino-cpu")
        previous_identity.setdefault("short_tail_policy", "off")
        previous_identity.setdefault("silence_bypass_policy", "off")
        previous_identity.setdefault("stage_reuse_policy", "off")
        previous_identity.setdefault("grouped_gpu_tail_policy", "off")
        previous_identity.setdefault("seed_schedule", "increment_each_window_v1")
        if "conditioning_resampler" not in previous_identity:
            # A prior run may have finished DDIM with the old resampler;
            # its checkpoint already contains the conditioned tensors. Never
            # mix completed old-algorithm chunks with new ones, however.
            completed = list(work_dir.glob("chunk_*.npy"))
            completed.extend(work_dir.glob("channel_*.chunk_*.npy"))
            if completed:
                raise RuntimeError(
                    "This run contains completed chunks from the previous "
                    "conditioning resampler. Choose a new output path."
                )
            previous_identity["conditioning_resampler"] = "nearest_upper_1khz_v1"
        if previous_identity.get("checkpoint_schema") == 2:
            # Existing OpenVINO-only runs remain resumable after this upgrade.
            previous_identity["checkpoint_schema"] = 3
            previous_identity.setdefault("vocoder_backend", "openvino")
            previous_identity.setdefault("vocoder_checkpoint", "")
            previous_identity.setdefault("vocoder_checkpoint_size", 0)
            previous_identity.setdefault("vocoder_checkpoint_mtime_ns", 0)
            previous_identity.setdefault("channels", 1)
        if previous_identity != current_identity:
            raise RuntimeError(
                f"Checkpoint settings/input do not match this run: {work_dir}. "
                "Use the original options or choose a new output path."
            )
        if previous.get("threads") != args.threads or previous.get("output_rms", "off") != args.output_rms:
            print(
                f"resume=output-settings-changed threads={previous.get('threads')}->{args.threads} "
                f"output_rms={previous.get('output_rms', 'off')}->{args.output_rms}",
                flush=True,
            )
            _atomic_json(manifest_path, manifest)
        print(f"resume=enabled work_dir={work_dir}", flush=True)
    else:
        if manifest_path.is_file():
            raise FileExistsError(
                f"An AudioSR run already owns this output path: {work_dir}. "
                "Use --resume or choose a new output path."
            )
        _atomic_json(manifest_path, manifest)
        print(f"checkpointing=enabled work_dir={work_dir}", flush=True)

    stage_reuse_completed = 0
    stage_reuse_timing = {}
    if args.experimental_gpu_stage_reuse and len(bypass_decisions) < len(starts):
        stage_reuse_completed = _precompute_reused_stages(
            wav, starts, chunk_samples, mel_basis, args, work_dir,
            timing=stage_reuse_timing, bypass_indices=set(bypass_decisions))
    precomputed_paths = stage_reuse_timing.get("paths", set())
    precompute_share = (stage_reuse_timing.get("seconds", 0.0) / len(precomputed_paths)
                        if precomputed_paths else 0.0)

    grouped_tail_paths: set[Path] = set()
    grouped_tail_seconds = 0.0
    if args.experimental_grouped_gpu_tail and precomputed_paths:
        grouped_tail_paths, grouped_tail_seconds = _precompute_grouped_gpu_tail(
            work_dir, precomputed_paths, args, channels, starts, chunk_samples,
            original_length)
    elif args.experimental_grouped_gpu_tail:
        print("stage=grouped-gpu-tail-deferred reason=incomplete-stage-precompute "
              "fallback=normal-per-window", flush=True)
    grouped_tail_share = (grouped_tail_seconds / len(grouped_tail_paths)
                          if grouped_tail_paths else 0.0)

    output = torch.zeros((channels, original_length), dtype=torch.float32)
    weights = torch.zeros(original_length, dtype=torch.float32)
    completed_chunks = 0
    measured_chunks = 0
    measured_seconds = 0.0
    total_chunks = channels * len(starts)
    mel_helper = None
    mel_helper_unavailable = False
    for channel, index, start in (
        (channel, index, start)
        for channel in range(channels)
        for index, start in enumerate(starts)
    ):
        end = min(start + chunk_samples, original_length)
        prefix = f"chunk_{index:05d}" if channels == 1 else f"channel_{channel:02d}.chunk_{index:05d}"
        fallback_marker = work_dir / (f"{prefix}.short-tail-fallback.json"
                                      if args.experimental_short_tail_frames == 128
                                      else f"{prefix}.tail256-fallback.json")
        window_samples = _short_tail_window(
            chunk_samples, start, original_length,
            args.experimental_short_tail and index == len(starts) - 1
            and not fallback_marker.is_file(), args.experimental_short_tail_frames)
        short_tail = window_samples in (TAIL128_CHUNK_SAMPLES, TAIL_CHUNK_SAMPLES)
        tail_suffix = f".tail{window_samples // HOP}" if short_tail else ""
        window_frames = window_samples // HOP
        if short_tail:
            print(f"stage=tail{window_frames}-selected channel={channel} chunk={index} "
                  f"remaining_seconds={(end - start) / SAMPLE_RATE:.3f} "
                  f"window_seconds={window_samples / SAMPLE_RATE:.2f} fallback_seconds=5.12", flush=True)
        checkpoint = work_dir / f"{prefix}.npy"
        stage_checkpoint = work_dir / f"{prefix}{tail_suffix}.after_ddim.npz"
        tile_measurements = [0, 0.0, 0, 0.0, False]
        def report_progress(stage_fraction, tile_seconds=None, tile_done=None,
                            memory_wait_seconds=0.0, memory_waiting=None):
            if tile_seconds is not None:
                tile_measurements[0] += 1
                tile_measurements[1] += tile_seconds
            if tile_done is not None:
                tile_measurements[2] = tile_done
            tile_measurements[3] += memory_wait_seconds
            if memory_waiting is not None:
                tile_measurements[4] = memory_waiting
            completed = channel * len(starts) + index + stage_fraction
            if grouped_tail_paths:
                fraction = 0.65 + 0.26 * completed / total_chunks
            elif stage_reuse_completed == total_chunks:
                fraction = 0.50 + 0.41 * completed / total_chunks
            else:
                fraction = 0.08 + 0.83 * completed / total_chunks
            print(f"bridge_progress={fraction:.5f} chunks_done={completed_chunks} "
                  f"chunks_total={total_chunks} measured_chunks={measured_chunks} "
                  f"measured_seconds={measured_seconds:.3f} "
                  f"tile_samples={tile_measurements[0]} "
                  f"tile_seconds={tile_measurements[1]:.3f} "
                  f"tiles_done={tile_measurements[2]} "
                  f"memory_wait_seconds={tile_measurements[3]:.1f} "
                  f"memory_waiting={int(tile_measurements[4])}", flush=True)
        if args.resume and checkpoint.is_file():
            processed = torch.from_numpy(np.load(checkpoint, allow_pickle=False))
            if processed.ndim != 1 or processed.numel() != end - start:
                raise RuntimeError(f"Invalid chunk checkpoint; remove or rename it and retry: {checkpoint}")
            stage_checkpoint.unlink(missing_ok=True)
            print(f"channel={channel + 1}/{channels} chunk={index + 1}/{len(starts)} status=resumed", flush=True)
            completed_chunks += 1
            report_progress(1.0)
        elif index in bypass_decisions:
            decision = bypass_decisions[index]
            processed = wav[channel, start:end].clone()
            _save_chunk(checkpoint, processed)
            completed_chunks += 1
            print(f"stage=silence-bypass channel={channel} chunk={index} "
                  f"reason={decision['decision']} centered_peak={decision['centered_peak']:.8f} "
                  f"samples={processed.numel()} checkpoint={checkpoint}", flush=True)
            print(f"channel={channel + 1}/{channels} chunk={index + 1}/{len(starts)} "
                  "status=checkpointed source_bypass=1", flush=True)
            report_progress(1.0)
        else:
            print(f"channel={channel + 1}/{channels} chunk={index + 1}/{len(starts)} status=starting "
                  f"range_seconds={start / SAMPLE_RATE:.2f}-{end / SAMPLE_RATE:.2f}", flush=True)
            report_progress(0.0)
            segment = wav[channel, start:end]
            grouped_tail_ready = (stage_checkpoint in grouped_tail_paths
                                  and (work_dir / f"{prefix}{tail_suffix}.hybrid-vocoder"
                                       / "vocoder.npz").is_file())
            partial_resume = (args.resume or args.experimental_gpu_stage_reuse) and (
                stage_checkpoint.is_file()
                or stage_checkpoint.with_name(stage_checkpoint.stem + ".progress.npz").is_file()
                or (work_dir / f"{prefix}{tail_suffix}.hybrid-vocoder").is_dir()
            )
            chunk_started = awake_seconds()
            ddpm_settings = ExperimentalDirectMLDDPM(
                    python=args.experimental_ddpm_directml_python,
                    model_dir=args.experimental_ddpm_directml_model_dir,
                    precision=args.experimental_ddpm_directml_precision,
                    fallback_cpu=args.experimental_ddpm_directml_fallback_cpu,
                ) if args.experimental_ddpm_directml_python else None
            conditioner_settings = ExperimentalDirectMLConditioner(
                    python=args.experimental_conditioner_directml_python,
                    model=args.experimental_conditioner_directml_model,
                ) if args.experimental_conditioner_directml_python else None
            hybrid_settings = HybridVocoderSettings(
                    python=args.vocoder_python,
                    checkpoint=args.vocoder_checkpoint,
                    work_dir=work_dir / f"{prefix}{tail_suffix}.hybrid-vocoder",
                    threads=args.threads,
                    timeout_seconds=args.vocoder_timeout_seconds,
                    min_free_gib=args.vocoder_min_free_gib,
                    min_running_free_gib=args.vocoder_min_running_free_gib,
                    resume=args.resume or grouped_tail_ready,
                    tile_frames=args.vocoder_tile_frames,
                    frames=window_frames,
                    gpu_python=args.vocoder_gpu_python,
                    gpu_generator_source=args.vocoder_gpu_generator_source,
                    parallel_cpu_gpu=args.vocoder_parallel_cpu_gpu,
                    progress=report_progress,
                    profile_output=work_dir / "gpu-vocoder-memory-profile.json",
                ) if args.vocoder_backend == "pytorch" else None
            gpu_vae_settings = GPUVaeSettings(
                python=args.experimental_gpu_vae_python,
                checkpoint=args.vocoder_checkpoint,
                audiosr_site_packages=args.vocoder_python.parent.parent / "Lib" / "site-packages",
            ) if args.experimental_gpu_vae_python else None
            preloads = []
            gpu_vae_preload_holder = [None]
            gpu_vae_model_ready = None
            preload_eligible = ((not partial_resume or stage_checkpoint in precomputed_paths)
                                and not grouped_tail_ready)
            try:
                if args.experimental_gpu_overlap and not grouped_tail_ready:
                    # Both sessions can initialize while CPU prepares the current input.
                    # Each process owns and releases its own GPU allocations.
                    vocoder_command = _gpu_vocoder_command(hybrid_settings, wait_for_input=True)
                    # The VAE decoder needs its own GPU model. Start the vocoder
                    # after decoding instead of holding both model loads at once.
                    if vocoder_command and preload_eligible and not gpu_vae_settings:
                        try:
                            preload = _start_gpu_preload(vocoder_command, "gpu-vocoder", capture=False)
                            preloads.append(preload)
                            hybrid_settings = replace(hybrid_settings, preloaded_gpu=preload)
                        except OSError as exc:
                            print(f"stage=vocoder-preload-unavailable reason={exc} fallback=normal-start", flush=True)
                    elif vocoder_command and preload_eligible and gpu_vae_settings:
                        admission_queue = GPUPreloadQueue(
                            hybrid_settings.profile_output,
                            hybrid_settings.checkpoint.stat().st_size,
                        )

                        def start_queued_vocoder():
                            preload = _start_gpu_preload(vocoder_command, "gpu-vocoder", capture=False)
                            preloads.append(preload)
                            gpu_vae_preload_holder[0] = preload
                            return preload

                        admission_queue.submit("gpu-vocoder", priority=20,
                                               start=start_queued_vocoder)

                        def gpu_vae_model_ready(snapshot):
                            preload = admission_queue.try_start(snapshot)
                            if preload is None:
                                print(f"stage=gpu-preload-deferred "
                                      f"reason={admission_queue.last_reason} "
                                      "start=after-vae", flush=True)
                            else:
                                print("stage=gpu-preload-admitted reason=measured-headroom "
                                      "phase=vae-decode", flush=True)
                    if not stage_checkpoint.is_file() and conditioner_settings is None:
                        trial_dir = stage_checkpoint.with_name(stage_checkpoint.stem + ".directml")
                        trial_dir.mkdir(parents=True, exist_ok=True)
                        ddpm_command = [
                            str(ddpm_settings.python),
                            str(Path(__file__).with_name("audio_sr_directml_ddim_worker.py")),
                            "--fixture", str(trial_dir / "fixture.npz"),
                            "--step-dir", str(trial_dir / "steps"),
                            "--model-dir", str(ddpm_settings.model_dir),
                            "--precision", ddpm_settings.precision,
                            "--min-free-gib", str(ddpm_settings.min_free_gib),
                            "--wait-for-fixture", "--input-wait-seconds", "10800",
                            "--confirm-gpu-risk",
                        ]
                        if short_tail:
                            ddpm_command.append("--allow-short-tail")
                        try:
                            preload = _start_gpu_preload(ddpm_command, "gpu-ddim")
                            preloads.append(preload)
                            ddpm_settings = replace(ddpm_settings, preloaded_gpu=preload)
                        except OSError as exc:
                            print(f"stage=ddim-preload-unavailable reason={exc} fallback=normal-start", flush=True)
                if (args.experimental_gpu_mel_helper and not partial_resume
                        and mel_helper is None and not mel_helper_unavailable):
                    helper_dir = Path(tempfile.mkdtemp(prefix="gpu-mel-helper-", dir=work_dir))
                    helper_command = [
                        str(args.vocoder_gpu_python),
                        str(Path(__file__).with_name("audio_sr_gpu_mel_helper.py")),
                        "--work-dir", str(helper_dir), "--min-free-gib", "4.0",
                        "--confirm-gpu-risk",
                    ]
                    try:
                        helper_worker = _start_gpu_preload(helper_command, "gpu-mel-helper", capture=False)
                        atexit.register(_stop_vocoder_process_tree, helper_worker.process)
                        mel_helper = GPUMelHelper(helper_worker, helper_dir)
                    except OSError as exc:
                        mel_helper_unavailable = True
                        print(f"stage=mel-helper-unavailable reason={exc} fallback=cpu", flush=True)
                chunk_seed = args.seed
                try:
                    processed = enhance_chunk(
                    segment, models, mel_basis, args.steps, args.guidance,
                    chunk_seed,
                    stage_checkpoint=stage_checkpoint,
                    resume_stage=args.resume or (args.experimental_gpu_stage_reuse and stage_checkpoint.is_file()),
                    stage_progress=report_progress,
                    experimental_ddpm=ddpm_settings,
                    experimental_conditioner=conditioner_settings,
                    experimental_gpu_vae=gpu_vae_settings,
                    gpu_vae_model_ready=gpu_vae_model_ready,
                    gpu_vae_preload_holder=gpu_vae_preload_holder,
                    hybrid_vocoder=hybrid_settings,
                    gpu_mel_helper=mel_helper,
                    chunk_samples=window_samples, short_tail=short_tail,
                    )
                except Exception as error:
                    if not short_tail:
                        raise
                    print(f"stage=tail{window_frames}-failed channel={channel} chunk={index} "
                          f"reason={type(error).__name__}: {error} "
                          "fallback=5.12", flush=True)
                    _atomic_json(fallback_marker, {
                        "window_samples": chunk_samples,
                        "reason": f"{type(error).__name__}: {error}",
                    })
                    for preload in preloads:
                        if preload.process.poll() is None:
                            _stop_vocoder_process_tree(preload.process)
                        preload.reader.join(timeout=2)
                    preloads.clear()
                    fallback_stage = work_dir / f"{prefix}.after_ddim.npz"
                    fallback_hybrid = replace(
                        hybrid_settings, work_dir=work_dir / f"{prefix}.hybrid-vocoder",
                        frames=frames, preloaded_gpu=None) if hybrid_settings else None
                    fallback_ddpm = replace(ddpm_settings, preloaded_gpu=None) if ddpm_settings else None
                    report_progress(0.0)
                    processed = enhance_chunk(
                        segment, models, mel_basis, args.steps, args.guidance,
                        chunk_seed, stage_checkpoint=fallback_stage,
                        resume_stage=args.resume, stage_progress=report_progress,
                        experimental_ddpm=fallback_ddpm,
                        experimental_conditioner=conditioner_settings,
                        experimental_gpu_vae=gpu_vae_settings,
                        hybrid_vocoder=fallback_hybrid,
                        gpu_mel_helper=mel_helper,
                        chunk_samples=chunk_samples,
                    )
            finally:
                for preload in preloads:
                    if preload.process.poll() is None:
                        _stop_vocoder_process_tree(preload.process)
                    preload.reader.join(timeout=2)
            processed = processed[:end - start]
            _save_chunk(checkpoint, processed)
            chunk_seconds = awake_seconds() - chunk_started
            sample_seconds = _chunk_timing_sample(
                partial_resume, stage_checkpoint, precomputed_paths,
                precompute_share + (grouped_tail_share if grouped_tail_ready else 0.0),
                chunk_seconds)
            if sample_seconds is not None:
                measured_chunks += 1
                measured_seconds += sample_seconds
            completed_chunks += 1
            stage_checkpoint.unlink(missing_ok=True)
            print(f"channel={channel + 1}/{channels} chunk={index + 1}/{len(starts)} "
                  f"status=checkpointed elapsed_seconds={chunk_seconds:.1f}", flush=True)
            report_progress(1.0)
        if args.output_rms == "intel-per-channel":
            gain, source_rms, generated_rms = source_rms_gain(
                wav[channel, start:end].detach().cpu().numpy(),
                processed.detach().cpu().numpy())
            print(f"stage=output-rms channel={channel} chunk={index} "
                  f"source_rms={source_rms:.8g} generated_rms={generated_rms:.8g} "
                  f"gain={gain:.8g}", flush=True)
            processed = processed * gain
        weight = torch.ones(processed.numel(), dtype=torch.float32)
        if index > 0:
            fade_len = min(overlap, weight.numel())
            weight[:fade_len] = torch.linspace(0, 1, fade_len)
        if index + 1 < len(starts):
            fade_len = min(overlap, weight.numel())
            weight[-fade_len:] = torch.minimum(weight[-fade_len:], torch.linspace(1, 0, fade_len))
        output[channel, start:end] += processed * weight
        if channel == 0:
            weights[start:end] += weight
    output /= weights.clamp_min(1e-8)[None, :]
    if args.output_rms == "intel-per-channel":
        if not torch.isfinite(output).all():
            raise RuntimeError("Output RMS produced non-finite samples; raw checkpoints are intact")
        output_peak = float(output.abs().max())
        print(f"stage=output-rms-final peak={output_peak:.8g}", flush=True)
        if output_peak > 1.0:
            print("stage=output-rms-over-full-scale format=float32 no-clipping=1", flush=True)
    print("stage=write-output", flush=True)
    if args.output_rms == "intel-per-channel":
        write_float32(args.output, output.detach().cpu().numpy())
    else:
        _write_pcm24(args.output, output)
    if mel_helper is not None:
        _stop_vocoder_process_tree(mel_helper.worker.process)
    print(f"wrote={args.output} channels={channels} samples_per_channel={original_length} "
          f"rate={SAMPLE_RATE} format={'float32' if args.output_rms == 'intel-per-channel' else 'PCM24'}", flush=True)


if __name__ == "__main__":
    main()
