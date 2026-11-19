"""Bounded DirectML AudioSR Basic backend for Linux under WSL.

Each neural stage runs in its own process. Only one model resides on the GPU
at a time; a group of at most four windows reuses that model. Stage outputs
and DDIM steps are checkpointed on disk before the next stage begins.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import sysconfig
import time
from types import SimpleNamespace

import numpy as np

from audio_sr_float_wav import write_float32
from audio_sr_gpu_device import wsl_gpu_available
from linux_dml_frontend import mel_basis, prepare as prepare_windows_frontend
from linux_dml_windows import OVERLAP, plan_windows, assemble_windows

RATE = 48_000
FRAMES = 128  # The only DirectML shape validated end to end on this GPU.
SAMPLES = FRAMES * 480
LATENT_SCALE = 0.3342401385307312
MAX_GROUP = 4


def window_frames(args) -> int:
    """Larger shapes are explicit trial choices; production stays at 128 frames."""
    return {"auto": 128, "1.28": 128, "2.56": 256, "5.12": 512}[
        getattr(args, "window_seconds", "auto")]


def latent_shape(args) -> tuple[int, ...]:
    return (1, 16, window_frames(args) // 8, 32)


def windows_conditioner_rng(seed: int, shape: tuple[int, ...]):
    """Match Windows' independent conditioner noise and DDIM CPU generator."""
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    # Windows consumes the original encoder posterior draw before DDIM.
    torch.randn(shape, generator=generator, dtype=torch.float32)
    state = generator.get_state().numpy().copy()
    noise = np.random.default_rng(seed % (2 ** 32)).standard_normal(
        shape).astype(np.float32)
    return noise, state


def window_seed(args, index: int, channel: int | None = None) -> int:
    """Use a saved Windows job's old seed schedule only for isolated parity trials."""
    if not getattr(args, "legacy_increment_seed_for_saved_job", False):
        return args.seed
    if channel is None:
        channel = args.channel
    if args.windows_per_channel < 1 or channel is None:
        raise ValueError("Legacy seed schedule requires channel and window count")
    return args.seed + channel * args.windows_per_channel + index


def vocoder_tiles(frames: int, tile_frames: int = 128,
                  context: int = 64) -> list[tuple[int, int, int, int]]:
    """Return the same bounded tile spans and context as the Windows worker."""
    if frames < 1 or tile_frames < 1 or frames % tile_frames or context < 0:
        raise ValueError("Invalid vocoder tile geometry")
    return [(start, min(frames, start + tile_frames),
             max(0, start - context), min(frames, start + tile_frames + context))
            for start in range(0, frames, tile_frames)]


def free_gib() -> float:
    available = None
    with open("/proc/meminfo", encoding="ascii") as stream:
        for line in stream:
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
                break
    if available is None:
        raise OSError("MemAvailable unavailable")
    # WSL containers can have less usable RAM than /proc/meminfo reports.
    for limit_path, used_path in (
        (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
         Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")),
    ):
        try:
            limit = limit_path.read_text(encoding="ascii").strip()
            if limit != "max":
                available = min(available, max(0, int(limit) - int(
                    used_path.read_text(encoding="ascii").strip())))
        except (OSError, ValueError):
            continue
    return available / 1024**3


def atomic_npz(path: Path, **arrays) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def atomic_npy(path: Path, array: np.ndarray) -> None:
    """Leave an existing checkpoint intact if a write is interrupted."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    os.replace(temporary, path)


def checkpoint_weights(checkpoint: Path, prefix: str) -> dict:
    import torch
    packed = torch.load(checkpoint, map_location="cpu", mmap=True,
                        weights_only=True)
    result = {key[len(prefix):]: value for key, value in packed["state_dict"].items()
              if key.startswith(prefix)}
    if not result:
        raise ValueError(f"Checkpoint lacks weights for {prefix}")
    return result


def ddim_schedule(steps: int):
    import torch
    n = 1000
    t = (torch.arange(n + 1, dtype=torch.float64) / n) + 0.008
    alphas = torch.cos((t / 1.008) * math.pi / 2).square()
    alphas = alphas / alphas[0]
    betas = 1 - alphas[1:] / alphas[:-1]
    cumulative = torch.cumprod(1 - betas, dim=0).float()
    times = (torch.arange(0, n, n // steps, dtype=torch.int64) + 1).clamp(max=999)
    at = cumulative[times]
    previous = torch.cat((cumulative[:1], cumulative[times[:-1]]))
    sigma = torch.sqrt(torch.clamp((1 - previous) / (1 - at) *
                                    (1 - at / previous), min=0))
    return times, at, previous, sigma


def window_items(args) -> tuple[tuple[int, int], ...]:
    if getattr(args, "items", None):
        return tuple(tuple(map(int, item.split(":"))) for item in args.items)
    return tuple((args.channel, index) for index in args.indices)


def window_indices(args) -> tuple[int, ...]:
    return tuple(index for _, index in window_items(args))


def folders(args) -> list[Path]:
    return [args.work_dir / f"channel_{channel:02d}_window_{index:05d}"
            for channel, index in window_items(args)]


def guard(args, label: str) -> None:
    remaining = free_gib()
    print(f"stage={label} free_gib={remaining:.2f}", flush=True)
    if remaining < args.min_running_free_gib:
        raise MemoryError(f"RAM floor reached at {label}")


def condition_group(args) -> None:
    import torch
    import torch_directml
    from audiosr.utils import get_basic_config
    from audiosr.latent_diffusion.modules.diffusionmodules.model import Encoder
    from audiosr.latent_diffusion.modules.distributions.distributions import DiagonalGaussianDistribution

    torch.set_num_threads(2)
    params = get_basic_config()["model"]["params"]["cond_stage_config"]["concat_lowpass_cond"]["params"]["first_stage_config"]["params"]
    ddconfig = params["ddconfig"]
    encoder = Encoder(**ddconfig).eval()
    quant = torch.nn.Conv2d(2 * ddconfig["z_channels"],
                            2 * params["embed_dim"], 1).eval()
    encoder.load_state_dict(checkpoint_weights(args.checkpoint,
                            "cond_stage_models.0.vae.encoder."), strict=True)
    quant.load_state_dict(checkpoint_weights(args.checkpoint,
                          "cond_stage_models.0.vae.quant_conv."), strict=True)
    gc.collect()
    device = torch_directml.device()
    encoder.to(device)
    quant.to(device)
    guard(args, "conditioner-ready")
    for (channel, index), folder in zip(window_items(args), folders(args)):
        with np.load(folder / "prepared.npz", allow_pickle=False) as packed:
            mel = torch.from_numpy(packed["lowpass_mel"].copy())[None, None].to(device)
        noise, sampler_state = windows_conditioner_rng(window_seed(args, index, channel),
                                                       latent_shape(args))
        started = time.monotonic()
        with torch.no_grad():
            moments = quant(encoder(mel)).cpu()
            posterior = DiagonalGaussianDistribution(moments)
            value = (posterior.mean + posterior.std * torch.from_numpy(noise)).numpy()
        if value.shape != latent_shape(args) or not np.isfinite(value).all():
            raise ValueError(f"Invalid conditioner output for window {index}")
        atomic_npz(folder / "condition.npz", cond=value.astype(np.float32),
                   rng_state=sampler_state)
        print(f"stage=conditioned window={index} seconds={time.monotonic()-started:.2f}",
              flush=True)
        guard(args, f"conditioner-window-{index}")


def diffuse_group(args) -> None:
    import torch
    import torch_directml
    from audiosr.utils import get_basic_config
    from audiosr.latent_diffusion.modules.diffusionmodules.openaimodel import UNetModel

    torch.set_num_threads(2)
    config = get_basic_config()["model"]["params"]["unet_config"]["params"]
    model = UNetModel(**config).eval()
    model.load_state_dict(checkpoint_weights(args.checkpoint,
                          "model.diffusion_model."), strict=True)
    gc.collect()
    device = torch_directml.device()
    model.to(device=device, dtype=torch.float16 if args.precision == "fp16" else torch.float32)
    if args.precision == "fp16":
        # Upstream UNetModel.forward creates a float32 timestep embedding even
        # when its time_embed linear layers are half precision, and otherwise
        # casts its input back to the constructor's default float32 dtype.
        model.dtype = torch.float16
        model.time_embed.register_forward_pre_hook(
            lambda _module, inputs: (inputs[0].to(dtype=torch.float16),))
    guard(args, "diffusion-ready")
    times, at, previous, sigmas = ddim_schedule(args.steps)
    for (channel, window), folder in zip(window_items(args), folders(args)):
        with np.load(folder / "condition.npz", allow_pickle=False) as packed:
            cond = torch.from_numpy(packed["cond"].copy()).float()
            torch.set_rng_state(torch.from_numpy(packed["rng_state"].copy()))
        shape = tuple(cond.shape)
        sample = torch.randn(shape, dtype=torch.float32)
        completed = 0
        checkpoints = sorted(folder.glob("ddim_step_*.npz"))
        if checkpoints:
            last = checkpoints[-1]
            completed = int(last.stem.rsplit("_", 1)[1])
            with np.load(last, allow_pickle=False) as packed:
                saved = packed["sample"].copy()
                next_index = int(packed["next_index"])
            if (not 1 <= completed <= args.steps or next_index != args.steps - completed
                    or saved.shape != shape or saved.dtype != np.float32
                    or not np.isfinite(saved).all()):
                raise ValueError(f"Invalid DDIM checkpoint: {last}")
            for _ in range(completed):
                torch.randn(shape, dtype=torch.float32)
            sample = torch.from_numpy(saved)
            print(f"stage=ddim-resume window={window} completed={completed}", flush=True)
        uncond = torch.full_like(cond, -11.4981)
        inference_dtype = torch.float16 if args.precision == "fp16" else torch.float32
        cond_gpu = (cond * LATENT_SCALE).to(device=device, dtype=inference_dtype)
        uncond_gpu = (uncond * LATENT_SCALE).to(device=device, dtype=inference_dtype)
        for index in range(args.steps - completed - 1, -1, -1):
            started = time.monotonic()
            timestep = int(times[index])
            ts = torch.tensor([timestep], dtype=torch.long, device=device)
            with torch.no_grad():
                x = sample.to(device=device, dtype=inference_dtype)
                v_cond = model(torch.cat((x, cond_gpu), 1), ts,
                               context_list=[], context_attn_mask_list=[]).float().cpu()
                v_uncond = model(torch.cat((x, uncond_gpu), 1), ts,
                                 context_list=[], context_attn_mask_list=[]).float().cpu()
            v = v_uncond + args.guidance * (v_cond - v_uncond)
            alpha, ap, sigma = at[index], previous[index], sigmas[index]
            eps = alpha.sqrt() * v + (1 - alpha).sqrt() * sample
            pred_x0 = alpha.sqrt() * sample - (1 - alpha).sqrt() * v
            noise = torch.randn(shape, dtype=torch.float32)
            sample = (ap.sqrt() * pred_x0 +
                      torch.sqrt(torch.clamp(1 - ap - sigma.square(), min=0)) * eps +
                      sigma * noise)
            if not torch.isfinite(sample).all():
                raise ValueError(f"Nonfinite DDIM sample in window {window}")
            atomic_npz(folder / f"ddim_step_{args.steps-index:03d}.npz",
                       sample=sample.numpy(), next_index=np.array(index, dtype=np.int32))
            step = args.steps - index
            if step % 5 == 0 or step == args.steps:
                print(f"stage=ddim-step channel={channel} window={window} step={step}/{args.steps} "
                      f"seconds={time.monotonic()-started:.2f}", flush=True)
                guard(args, f"ddim-window-{window}-step-{step}")
        atomic_npy(folder / "latent.npy", sample.numpy())
        print(f"stage=ddim-window-complete window={window}", flush=True)


def vae_group(args) -> None:
    import torch
    import torch_directml
    from audiosr.utils import get_basic_config
    from audiosr.latent_diffusion.modules.diffusionmodules.model import Decoder

    torch.set_num_threads(2)
    params = get_basic_config()["model"]["params"]["first_stage_config"]["params"]
    decoder = Decoder(**params["ddconfig"]).eval()
    post_quant = torch.nn.Conv2d(16, 16, 1).eval()
    decoder.load_state_dict(checkpoint_weights(args.checkpoint,
                            "first_stage_model.decoder."), strict=True)
    post_quant.load_state_dict(checkpoint_weights(args.checkpoint,
                               "first_stage_model.post_quant_conv."), strict=True)
    gc.collect()
    device = torch_directml.device()
    decoder.to(device)
    post_quant.to(device)
    guard(args, "vae-ready")
    for window, folder in zip(window_indices(args), folders(args)):
        value = np.load(folder / "latent.npy", allow_pickle=False)
        if value.shape != latent_shape(args) or not np.isfinite(value).all():
            raise ValueError(f"Invalid latent in window {window}")
        started = time.monotonic()
        with torch.no_grad():
            mel = decoder(post_quant(torch.from_numpy(value / LATENT_SCALE).to(device)))
            result = mel.cpu().numpy()
        if result.ndim == 4 and result.shape[1] == 1:
            result = result[:, 0]
        if result.shape != (1, window_frames(args), 256) or not np.isfinite(result).all():
            raise ValueError(f"Invalid VAE output in window {window}: {result.shape}")
        (folder / "vae").mkdir(exist_ok=True)
        atomic_npz(folder / "vae" / "directml_vae_decoded.npz",
                   decoded=result.astype(np.float32))
        print(f"stage=vae-window-complete window={window} "
              f"seconds={time.monotonic()-started:.2f}", flush=True)
        guard(args, f"vae-window-{window}")


def mel_group(args) -> None:
    for window, folder in zip(window_indices(args), folders(args)):
        with np.load(folder / "prepared.npz", allow_pickle=False) as packed:
            lowpass = packed["lowpass_mel"].copy()
        with np.load(folder / "vae" / "directml_vae_decoded.npz",
                     allow_pickle=False) as packed:
            mel = packed["decoded"].copy()
        energy = np.cumsum(np.exp(lowpass).sum(axis=0))
        threshold = energy[-1] * 0.985
        cutoff = next((256 - i for i in range(1, 256)
                       if energy[-i] < threshold), 0)
        mel[:, :, :cutoff] = lowpass[None, :, :cutoff]
        atomic_npz(folder / "decoded.npz", decoded=mel)
        print(f"stage=mel-window-complete window={window} cutoff={cutoff}", flush=True)


def vocoder_group(args) -> None:
    import torch

    pending = [(window, folder) for window, folder in zip(window_indices(args), folders(args))
               if not _stage_ready(folder, "vocoder", window_frames(args))]
    if not pending:
        print("stage=vocoder-all-windows-resumed", flush=True)
        return
    backend = getattr(args, "vocoder_device", "directml")
    if backend == "directml":
        import torch_directml
        device = torch_directml.device()
        try:
            adapter = torch_directml.default_device()
            name = torch_directml.device_name(adapter)
            print(f"stage=vocoder-device backend=directml adapter={adapter} name={name!r}",
                  flush=True)
        except (AttributeError, RuntimeError):
            print("stage=vocoder-device backend=directml adapter=unknown", flush=True)
    else:
        device = torch.device("cpu")
        print("stage=vocoder-device backend=cpu", flush=True)
    torch.set_num_threads(args.threads)
    print(f"stage=vocoder-model-load-start backend={backend} windows={len(pending)}",
          flush=True)
    load_started = time.monotonic()
    source = Path(sysconfig.get_paths()["purelib"]) / "audiosr/hifigan/models.py"
    spec = importlib.util.spec_from_file_location("bounded_hifigan", source)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load upstream HiFi-GAN generator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = SimpleNamespace(
        num_mels=256, upsample_rates=[6, 5, 4, 2, 2],
        upsample_kernel_sizes=[12, 10, 8, 4, 4],
        upsample_initial_channel=1536, resblock_kernel_sizes=[3, 7, 11, 15],
        resblock_dilation_sizes=[[1, 3, 5]] * 4)
    model = module.Generator(config).eval()
    model.remove_weight_norm()
    model.load_state_dict(checkpoint_weights(args.checkpoint,
                          "first_stage_model.vocoder."), strict=True)
    gc.collect()
    print(f"stage=vocoder-weights-ready backend={backend} "
          f"seconds={time.monotonic()-load_started:.2f}", flush=True)
    print(f"stage=vocoder-model-transfer-start backend={backend}", flush=True)
    transfer_started = time.monotonic()
    model = model.to(device)
    print(f"stage=vocoder-model-ready backend={backend} "
          f"seconds={time.monotonic()-load_started:.2f} "
          f"transfer_seconds={time.monotonic()-transfer_started:.2f}", flush=True)
    guard(args, "vocoder-ready")
    new_tiles = 0
    tile_budget = getattr(args, "vocoder_tiles_per_worker", 0)
    for window, folder in pending:
        with np.load(folder / "decoded.npz", allow_pickle=False) as packed:
            mel = packed["decoded"].copy()
        frames = window_frames(args)
        samples = frames * 480
        if mel.shape != (1, frames, 256) or not np.isfinite(mel).all():
            raise ValueError(f"Invalid vocoder mel in window {window}")
        started = time.monotonic()
        print(f"stage=vocoder-inference-start backend={backend} window={window} "
              f"frames={frames} tiles={max(1, frames // 128)}", flush=True)
        pieces = []
        # Retain the validated one-pass path at 128 frames. Longer trial
        # windows use the Windows worker's 128-frame tiles and 64-frame context.
        spans = [(0, frames, 0, frames)] if frames == 128 else vocoder_tiles(frames)
        for start, end, begin, stop in spans:
            tile_path = folder / f"vocoder_tile_{start // 128:03d}.npz"
            if frames > 128 and tile_path.is_file():
                try:
                    with np.load(tile_path, allow_pickle=False) as saved:
                        prior = saved["waveform"].copy()
                    if prior.shape == (1, 1, (end - start) * 480) and np.isfinite(prior).all():
                        pieces.append(prior)
                        print(f"stage=vocoder-tile-resumed window={window} start={start}", flush=True)
                        continue
                except (OSError, ValueError, KeyError):
                    pass
            with torch.no_grad():
                # Replace the GPU output with the synchronized CPU copy. Keeping
                # the old GPU tensor alive until the next tile can exhaust a
                # small DirectML adapter on the fourth tile.
                wave = model(torch.from_numpy(mel[:, begin:stop, :].copy())
                             .permute(0, 2, 1).to(device)).cpu()
                tile = wave.numpy()
            expected = (stop - begin) * 480
            if (tile.shape[:2] != (1, 1) or tile.shape[-1] < expected
                    or tile.shape[-1] > expected + 32 or not np.isfinite(tile).all()):
                raise ValueError(f"Invalid vocoder tile {start} in window {window}")
            left = (start - begin) * 480
            trimmed = tile[:, :, left:left + (end - start) * 480].astype(np.float32)
            if trimmed.shape != (1, 1, (end - start) * 480):
                raise ValueError(f"Invalid trimmed vocoder tile {start} in window {window}")
            pieces.append(trimmed)
            if frames > 128:
                atomic_npz(tile_path, waveform=trimmed)
                new_tiles += 1
            del wave, tile
            gc.collect()
            print(f"stage=vocoder-tile-complete window={window} start={start} "
                  f"context={start-begin},{stop-end}", flush=True)
            guard(args, f"vocoder-window-{window}-tile-{start}")
            if tile_budget and new_tiles >= tile_budget and end < frames:
                print(f"stage=vocoder-worker-budget saved_tiles={new_tiles} "
                      f"window={window} next_frame={end}", flush=True)
                return
        result = np.concatenate(pieces, axis=-1)
        if result.shape != (1, 1, samples):
            raise ValueError(f"Invalid vocoder output in window {window}")
        atomic_npz(folder / "vocoder.npz", waveform=result.astype(np.float32))
        if frames == 128:
            new_tiles += 1
        print(f"stage=vocoder-window-complete window={window} "
              f"backend={backend} seconds={time.monotonic()-started:.2f}", flush=True)
        guard(args, f"vocoder-window-{window}")
        if tile_budget and new_tiles >= tile_budget:
            print(f"stage=vocoder-worker-budget saved_tiles={new_tiles} "
                  f"window={window} next_window=1", flush=True)
            return


def stage_worker(args) -> None:
    {"prepare": prepare_group, "condition": condition_group,
     "diffuse": diffuse_group, "vae": vae_group, "mel": mel_group,
     "vocoder": vocoder_group, "finish": finish_group}[args.worker](args)


def prepare_group(args) -> None:
    import torch

    torch.set_num_threads(args.threads)
    basis = mel_basis()
    manifest = json.loads((args.work_dir / "run.json").read_text(encoding="utf-8"))
    total_samples = int(manifest["samples"])
    for index, folder in zip(window_indices(args), folders(args)):
        source = np.load(folder / "source.npy", allow_pickle=False)
        frames = window_frames(args)
        samples = frames * 480
        if source.shape != (samples,) or not np.isfinite(source).all():
            raise ValueError(f"Invalid input window {index}")
        resampler = getattr(args, "conditioning_resampler", "exact-rate-soxr")
        valid = min(samples, total_samples - index * (samples - OVERLAP))
        lowpass_wave, lowpass_mel, target_rate = prepare_windows_frontend(
            source, basis, resampler, valid_samples=valid)
        if tuple(lowpass_mel.shape) != (frames, 256):
            raise ValueError(f"Invalid prepared mel for window {index}")
        atomic_npz(folder / "prepared.npz", source=source,
                   lowpass_wave=lowpass_wave,
                   lowpass_mel=lowpass_mel)
        print(f"stage=prepared window={index} target_rate={target_rate} "
              f"resampler={resampler}", flush=True)


def postprocess_vocoder_torch(waveform: np.ndarray,
                             lowpass: np.ndarray) -> np.ndarray:
    """Match the Windows runner's CPU Torch STFT, gain, and peak normalization."""
    import torch

    original = torch.from_numpy(np.ascontiguousarray(lowpass, dtype=np.float32))
    out = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32))
    if out.numel() != original.numel():
        raise ValueError("Vocoder and low-pass waveforms must have the same length")
    window = torch.hann_window(2048, dtype=torch.float32)
    with torch.no_grad():
        stft_in = torch.stft(original, 2048, 512, 2048, window,
                             center=True, pad_mode="constant", return_complex=True)
        stft_out = torch.stft(out, 2048, 512, 2048, window,
                              center=True, pad_mode="constant", return_complex=True)
        energy = stft_in.abs().sum(dim=1).cumsum(dim=0)
        total = float(energy[-1])
        if not math.isfinite(total) or total <= 1e-12:
            cutoff = 1024
        else:
            threshold = total * .985
            cutoff = next((energy.numel() - i for i in range(1, energy.numel() + 1)
                           if float(energy[-i]) < threshold), 0)
        cutoff = max(1, min(cutoff, stft_in.shape[0] - 1))
        ratio = (stft_in[cutoff].abs().sum() /
                 stft_out[cutoff].abs().sum().clamp_min(1e-12)).clamp(.8, 1.2)
        stft_out[:cutoff] = stft_in[:cutoff] / ratio
        result = torch.istft(stft_out, 2048, 512, 2048, window,
                              center=True, length=original.numel())
        peak = result.abs().max().clamp_min(1e-8)
        result = .5 * result / peak
        result -= result.mean()
    return result.numpy()


def finish_group(args) -> None:

    for index, folder in zip(window_indices(args), folders(args)):
        with np.load(folder / "prepared.npz", allow_pickle=False) as packed:
            lowpass = packed["lowpass_wave"].copy()
            source = packed["source"].copy()
        with np.load(folder / "vocoder.npz", allow_pickle=False) as packed:
            waveform = packed["waveform"].reshape(-1).copy()[:window_frames(args) * 480]
        if waveform.shape != (window_frames(args) * 480,) or not np.isfinite(waveform).all():
            raise ValueError(f"Invalid vocoder waveform for window {index}")
        result = postprocess_vocoder_torch(waveform, lowpass)
        print(f"stage=window-level window={index} source_peak={np.max(np.abs(source)):.7g} "
              f"output_peak={np.max(np.abs(result)):.7g}", flush=True)
        if not np.isfinite(result).all():
            raise ValueError(f"Invalid final waveform for window {index}")
        atomic_npy(folder / "result.npy", result)
        print(f"stage=finished window={index}", flush=True)


STAGE_FILES = {
    "prepare": "prepared.npz", "condition": "condition.npz",
    "diffuse": "latent.npy", "vae": "vae/directml_vae_decoded.npz",
    "mel": "decoded.npz", "vocoder": "vocoder.npz",
    "finish": "result.npy",
}


def _fingerprint(path: Path, hash_contents: bool = True) -> dict:
    import hashlib

    if not hash_contents:
        stat = path.stat()
        return {"path": str(path.resolve()), "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns}
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"sha256": digest.hexdigest(), "size": path.stat().st_size}


def _manifest(path: Path, settings: dict, resume: bool) -> None:
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if not resume or any(previous.get(key) != value for key, value in settings.items()):
            raise ValueError("Existing bounded job differs; resume only the same input and settings")
    elif resume:
        raise ValueError("No bounded job checkpoint exists to resume")
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({**settings, "status": "running"}, indent=2) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def _valid_result(path: Path, frames: int = FRAMES) -> bool:
    try:
        data = np.load(path, allow_pickle=False)
        return data.shape == (frames * 480,) and data.dtype == np.float32 and np.isfinite(data).all()
    except (OSError, ValueError):
        return False


def _stage_ready(folder: Path, stage: str, frames: int = FRAMES) -> bool:
    path = folder / STAGE_FILES[stage]
    if not path.is_file():
        return False
    if stage == "finish":
        return _valid_result(path, frames)
    try:
        if stage == "diffuse":
            value = np.load(path, allow_pickle=False)
            return value.shape == (1, 16, frames // 8, 32) and np.isfinite(value).all()
        with np.load(path, allow_pickle=False) as packed:
            key = {"prepare": "lowpass_mel", "condition": "cond",
                   "vae": "decoded", "mel": "decoded",
                   "vocoder": "waveform"}[stage]
            value = packed[key]
            expected = {"prepare": (frames, 256), "condition": (1, 16, frames // 8, 32),
                        "vae": (1, frames, 256), "mel": (1, frames, 256)}
            shape_valid = (value.shape == expected[stage] if stage in expected else
                           value.shape[:2] == (1, 1) and frames * 480 <= value.shape[-1] <= frames * 480 + 32)
            return shape_valid and np.isfinite(value).all()
    except (OSError, ValueError, KeyError):
        return False


def _run_stage(args, stage: str, items: list[tuple[int, int]], work: Path,
               completed_base: int, total: int) -> None:
    folders_for_group = [work / f"channel_{channel:02d}_window_{index:05d}"
                         for channel, index in items]
    first_channel, first_index = items[0]
    if all(_stage_ready(folder, stage, window_frames(args)) for folder in folders_for_group):
        print(f"stage={stage} status=resumed channel={first_channel} windows={len(items)}",
              flush=True)
        return
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", stage,
               "--checkpoint", str(args.checkpoint), "--work-dir", str(work),
               "--parent-pid", str(os.getpid()),
               "--items", *(f"{channel}:{index}" for channel, index in items),
               "--steps", str(args.steps), "--guidance", str(args.guidance),
               "--seed", str(args.seed), "--threads", str(args.threads),
               "--windows-per-channel", str(getattr(args, "windows_per_channel", 0)),
               "--precision", getattr(args, "precision", "fp32"),
               "--conditioning-resampler", getattr(args, "conditioning_resampler",
                                                   "exact-rate-soxr"),
               "--window-seconds", getattr(args, "window_seconds", "auto"),
               "--min-running-free-gib", str(args.min_running_free_gib)]
    if getattr(args, "legacy_increment_seed_for_saved_job", False):
        command.append("--legacy-increment-seed-for-saved-job")
    log_path = work / f"channel_{first_channel:02d}_window_{first_index:05d}_{stage}.log"
    stage_started = time.monotonic()
    deadline = min(6500, max(600, args.steps * 25 * len(items))) \
        if stage == "diffuse" else 1200
    stage_share = {"prepare": .05, "condition": .10, "diffuse": .75,
                   "vae": .85, "mel": .88, "vocoder": .98, "finish": 1.0}
    def execute(worker_command: list[str], worker_log: Path) -> int:
        started = time.monotonic()
        position = worker_log.stat().st_size if worker_log.exists() else 0
        last_heartbeat = started - 15
        with worker_log.open("a", encoding="utf-8") as stream:
            try:
                process = subprocess.Popen(worker_command, stdout=stream, stderr=subprocess.STDOUT)
            except OSError as exc:
                print(f"stage={stage}-launch-failed detail={exc} log={worker_log}", flush=True)
                return 127
            try:
                while True:
                    elapsed = time.monotonic() - started
                    with worker_log.open("r", encoding="utf-8", errors="replace") as reader:
                        reader.seek(position)
                        lines = reader.readlines()
                        position = reader.tell()
                    if stage == "diffuse":
                        for line in lines:
                            match = re.search(r"stage=ddim-step channel=(\d+) window=(\d+) step=(\d+)/(\d+)", line)
                            if match and (int(match[1]), int(match[2])) in items:
                                slot = items.index((int(match[1]), int(match[2])))
                                done = completed_base + len(items) * .10 + \
                                    .65 * (slot + int(match[3]) / int(match[4]))
                                print(f"bridge_progress={.10 + .80 * done / total:.5f} "
                                      f"stage=diffuse channel={match[1]} window={match[2]} "
                                      f"step={match[3]}/{match[4]}", flush=True)
                    if process.poll() is not None:
                        break
                    if elapsed > deadline or free_gib() < args.min_running_free_gib:
                        process.kill()
                        process.wait()
                        if elapsed > deadline:
                            raise TimeoutError(f"{stage} exceeded {deadline}s; see {worker_log}")
                        raise MemoryError(f"RAM fell below running floor during {stage}; see {worker_log}")
                    if time.monotonic() - last_heartbeat >= 15:
                        print(f"bridge=heartbeat stage={stage} channel={first_channel} "
                              f"elapsed_seconds={elapsed:.0f}", flush=True)
                        last_heartbeat = time.monotonic()
                    time.sleep(5)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        return process.returncode

    gpu_command = command + (["--vocoder-device", "directml"] if stage == "vocoder" else [])
    if stage == "vocoder" and getattr(args, "vocoder_tiles_per_worker", 0):
        gpu_command.extend(("--vocoder-tiles-per-worker",
                            str(args.vocoder_tiles_per_worker)))
    retries = 0
    scheduled_restarts = 0
    max_scheduled_restarts = len(items) * max(1, window_frames(args) // 128)
    while True:
        prior_tiles = sum(len(list(folder.glob("vocoder_tile_*.npz")))
                          for folder in folders_for_group) if stage == "vocoder" else 0
        prior_ready = sum(_stage_ready(folder, stage, window_frames(args))
                          for folder in folders_for_group) if stage == "vocoder" else 0
        log_offset = log_path.stat().st_size if log_path.exists() else 0
        try:
            returncode = execute(gpu_command, log_path)
        except TimeoutError:
            if stage != "vocoder":
                raise
            returncode = 124
        all_ready = all(_stage_ready(folder, stage, window_frames(args))
                        for folder in folders_for_group)
        if stage != "vocoder" or all_ready:
            break
        current_tiles = sum(len(list(folder.glob("vocoder_tile_*.npz")))
                            for folder in folders_for_group)
        current_ready = sum(_stage_ready(folder, stage, window_frames(args))
                            for folder in folders_for_group)
        if (returncode == 0 and getattr(args, "vocoder_tiles_per_worker", 0)
                and current_tiles + current_ready > prior_tiles + prior_ready
                and scheduled_restarts < max_scheduled_restarts):
            scheduled_restarts += 1
            print(f"stage=vocoder-worker-restart count={scheduled_restarts} "
                  f"saved_tiles={current_tiles} ready_windows={current_ready}", flush=True)
            continue
        if returncode == 0 or retries >= 3:
            break
        with log_path.open("rb") as stream:
            stream.seek(log_offset)
            attempt_log = stream.read().decode("utf-8", errors="replace")
        if ("There is not enough GPU video memory available" not in attempt_log
                or current_tiles <= prior_tiles):
            break
        retries += 1
        print(f"stage=vocoder-gpu-oom-retry attempt={retries} "
              f"saved_tiles={current_tiles} log={log_path}", flush=True)
        time.sleep(5)
    if stage == "vocoder" and not all_ready and not getattr(args, "require_gpu_vocoder", False):
        cpu_log = log_path.with_name(log_path.stem + "_cpu.log")
        print(f"stage=vocoder-gpu-failed code={returncode} fallback=cpu "
              f"gpu_log={log_path} cpu_log={cpu_log}", flush=True)
        cpu_command = command + ["--vocoder-device", "cpu"]
        returncode = execute(cpu_command, cpu_log)
        log_path = cpu_log
        all_ready = all(_stage_ready(folder, stage, window_frames(args)) for folder in folders_for_group)
    if not all_ready or (returncode and stage != "vocoder"):
        raise RuntimeError(f"{stage} failed (exit {returncode}); see {log_path}")
    print(f"stage={stage} status=complete channel={first_channel} windows={len(items)} "
          f"seconds={time.monotonic()-stage_started:.1f} "
          f"bridge_progress={.10 + .80 * (completed_base + len(items)*stage_share[stage]) / total:.5f}",
          flush=True)


def _prune_intermediate(folder: Path) -> None:
    # A completed result is sufficient for job resume and final assembly.
    for pattern in ("ddim_step_*.npz", "vocoder_tile_*.npz", "prepared.npz", "condition.npz",
                    "latent.npy", "decoded.npz", "vocoder.npz", "source.npy"):
        for path in folder.glob(pattern):
            path.unlink(missing_ok=True)
    (folder / "vae" / "directml_vae_decoded.npz").unlink(missing_ok=True)


def run(args) -> None:
    import soundfile as sf
    from scipy.signal import resample_poly

    if sys.platform != "linux" or args.device != "DML":
        raise ValueError("Bounded DirectML requires Linux under WSL")
    if args.model_variant != "basic":
        raise ValueError("Bounded DirectML currently supports Basic only; use OpenVINO CPU for Speech")
    if not args.checkpoint or not args.checkpoint.is_file():
        raise FileNotFoundError("A local upstream Basic checkpoint is required")
    if args.output.exists():
        raise FileExistsError(args.output)
    if not 1 <= args.steps <= 100 or not 1 <= args.guidance <= 10:
        raise ValueError("Steps or guidance are outside the AudioSR range")
    if not wsl_gpu_available():
        raise RuntimeError("WSL DirectML requires /dev/dxg and a Windows GPU driver")
    # Keep the supervising process free of torch/DirectML GPU allocations.
    gpu_name = "DML"
    print(f"stage=bounded-gpu-ready provider=DML name={gpu_name} bridge_progress=0.08",
          flush=True)
    audio, rate = sf.read(args.input, dtype="float32", always_2d=True)
    if len(audio) == 0 or audio.shape[1] not in (1, 2) or not np.isfinite(audio).all():
        raise ValueError("AudioSR requires nonempty, finite mono or stereo audio")
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        audio = resample_poly(audio, RATE // divisor, rate // divisor, axis=0).astype(np.float32)
    channels = np.ascontiguousarray(audio.T)
    frames = window_frames(args)
    samples = frames * 480
    windows = plan_windows(channels.shape[1], frames)
    legacy_count = getattr(args, "legacy_seed_windows_per_channel", 0)
    args.windows_per_channel = legacy_count or len(windows)
    if legacy_count and (
            not getattr(args, "legacy_increment_seed_for_saved_job", False) or
            legacy_count < len(windows)):
        raise ValueError("Saved-job window count requires the legacy seed schedule and must cover the trial")
    work = args.output.with_name(args.output.name + ".audiosr-work")
    work.mkdir(parents=True, exist_ok=True)
    manifest_path = work / "run.json"
    settings = {"schema": 1, "backend": "linux-bounded-dml", "input": _fingerprint(args.input),
                "checkpoint": _fingerprint(args.checkpoint, hash_contents=False), "device": gpu_name,
                "channels": len(channels), "samples": channels.shape[1], "rate": RATE,
                "frames": frames, "group_size": MAX_GROUP, "window_count": len(windows),
                "steps": args.steps, "guidance": args.guidance, "seed": args.seed,
                "seed_schedule": ("increment_each_window_v1" if getattr(args, "legacy_increment_seed_for_saved_job", False)
                                  else "same_seed_each_window_v1"),
                "seed_windows_per_channel": args.windows_per_channel,
                "precision": getattr(args, "precision", "fp32"),
                "conditioning_resampler": getattr(args, "conditioning_resampler",
                                                  "exact-rate-soxr"),
                "output_rms": args.output_rms}
    if getattr(args, "cross_channel_group", False):
        settings["cross_channel_group"] = True
    _manifest(manifest_path, settings, args.resume)
    total = len(channels) * len(windows)
    try:
        planned = [(channel, window) for channel in range(len(channels))
                   for window in windows]
        if getattr(args, "cross_channel_group", False):
            groups = [planned[start:start + MAX_GROUP]
                      for start in range(0, len(planned), MAX_GROUP)]
        else:
            groups = [[(channel, window) for window in windows[start:start + MAX_GROUP]]
                      for channel in range(len(channels))
                      for start in range(0, len(windows), MAX_GROUP)]
        completed_base = 0
        for group in groups:
            items = [(channel, window.index) for channel, window in group]
            if all(_valid_result(work / f"channel_{channel:02d}_window_{index:05d}" /
                                 "result.npy", frames) for channel, index in items):
                completed_base += len(group)
                print(f"stage=group-resumed first={items[0]} "
                      f"bridge_progress={.10+.80*completed_base/total:.5f}", flush=True)
                continue
            active = []
            for channel, window in group:
                folder = work / f"channel_{channel:02d}_window_{window.index:05d}"
                folder.mkdir(exist_ok=True)
                if _valid_result(folder / "result.npy", frames):
                    continue
                padded = np.zeros(samples, dtype=np.float32)
                padded[:window.valid] = channels[channel, window.start:window.start + window.valid]
                if not np.any(padded):
                    atomic_npy(folder / "result.npy", padded)
                    continue
                atomic_npy(folder / "source.npy", padded)
                active.append((channel, window.index))
            for stage in STAGE_FILES:
                if active:
                    _run_stage(args, stage, active, work, completed_base, total)
            for channel, index in items:
                folder = work / f"channel_{channel:02d}_window_{index:05d}"
                if not _valid_result(folder / "result.npy", frames):
                    raise RuntimeError(f"Invalid completed window {channel}/{index}")
                if not getattr(args, "keep_stage_artifacts", False):
                    _prune_intermediate(folder)
            completed_base += len(group)
            print(f"stage=group-complete first={items[0]} windows={len(group)} "
                  f"bridge_progress={0.10+0.80*completed_base/total:.5f}", flush=True)
        parts = [[np.load(work / f"channel_{channel:02d}_window_{window.index:05d}" /
                          "result.npy", allow_pickle=False)
                  for window in windows] for channel in range(len(channels))]
        output = assemble_windows(parts, windows, channels.shape[1],
                                  args.output_rms, channels)
        print(f"stage=output-level peak={np.max(np.abs(output)):.7g} "
              f"over_full_scale={int(np.count_nonzero(np.abs(output) > 1.0))} "
              f"source_peak={np.max(np.abs(channels)):.7g}", flush=True)
        temporary = work / "output.wav.tmp"
        write_float32(temporary, output, RATE)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, args.output)
    except Exception:
        print(f"stage=bounded-failed work={work} resume_available=1", flush=True)
        raise
    manifest_path.write_text(json.dumps({**settings, "status": "complete"}, indent=2) + "\n",
                             encoding="utf-8")
    print(f"stage=output-complete path={args.output} channels={len(channels)} "
          f"samples={channels.shape[1]}", flush=True)


def _worker_parent_guard(expected_pid: int) -> None:
    """Terminate the GPU worker if Audacity kills its supervisor."""
    if sys.platform != "linux" or expected_pid <= 1:
        raise RuntimeError("Bounded worker requires a Linux supervisor")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = (ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong,
                          ctypes.c_ulong, ctypes.c_ulong)
    libc.prctl.restype = ctypes.c_int
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Could not attach worker to its parent")
    if os.getppid() != expected_pid:
        raise RuntimeError("Bounded worker supervisor exited")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--model-variant", choices=("basic", "speech"), default="basic")
    parser.add_argument("--device", choices=("DML",), default="DML")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=3.5)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--conditioning-resampler",
                        choices=("nearest-upper-1khz", "exact-rate-soxr"),
                        default="exact-rate-soxr")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--windows-per-channel", type=int, default=0,
                        help=argparse.SUPPRESS)
    parser.add_argument("--legacy-increment-seed-for-saved-job", action="store_true",
                        help=argparse.SUPPRESS)
    parser.add_argument("--legacy-seed-windows-per-channel", type=int, default=0,
                        help=argparse.SUPPRESS)
    parser.add_argument("--output-rms", choices=("off", "intel-per-channel"), default="intel-per-channel")
    parser.add_argument("--window-seconds", choices=("auto", "1.28", "2.56", "5.12"), default="auto")
    parser.add_argument("--cross-channel-group", action="store_true",
                        help="Reuse each GPU model across up to four windows from either channel")
    parser.add_argument("--vocoder-backend")
    parser.add_argument("--vocoder-device", choices=("directml", "cpu"),
                        default="directml", help=argparse.SUPPRESS)
    parser.add_argument("--vocoder-tiles-per-worker", type=int, default=0,
                        help="Restart the DirectML vocoder after this many saved 128-frame tiles")
    parser.add_argument("--require-gpu-vocoder", action="store_true",
                        help="Fail an isolated trial if the GPU vocoder cannot finish")
    parser.add_argument("--keep-stage-artifacts", action="store_true",
                        help="Retain intermediate tensors for an isolated parity trial")
    parser.add_argument("--low-memory", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--min-running-free-gib", type=float, default=2.5)
    parser.add_argument("--worker", choices=tuple(STAGE_FILES))
    parser.add_argument("--parent-pid", type=int)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--channel", type=int)
    parser.add_argument("--indices", nargs="*", type=int)
    parser.add_argument("--items", nargs="*",
                        help="Internal channel:window pairs for one bounded model group")
    args = parser.parse_args()
    if args.threads < 1 or not 0 <= args.seed <= 2147483647:
        parser.error("Invalid threads or seed")
    if not 0 <= args.vocoder_tiles_per_worker <= 4:
        parser.error("Vocoder tiles per worker must be between 0 and 4")
    if args.worker:
        if not args.work_dir or not (args.items or (args.channel is not None and args.indices)) \
                or not args.checkpoint or args.parent_pid is None:
            parser.error("Worker requires work directory, items, checkpoint, and parent")
        if args.items and any(not re.fullmatch(r"\d+:\d+", item) for item in args.items):
            parser.error("Worker items must be channel:window pairs")
        if len(window_items(args)) > MAX_GROUP:
            parser.error("Worker group exceeds memory bound")
        _worker_parent_guard(args.parent_pid)
        stage_worker(args)
    else:
        if not args.input or not args.output:
            parser.error("Input and output WAV paths are required")
        _worker_parent_guard(os.getppid())
        run(args)


if __name__ == "__main__":
    main()
