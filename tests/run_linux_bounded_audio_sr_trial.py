"""Isolated, checkpointed 1.28-second Basic AudioSR DirectML pipeline trial.

Each neural stage runs in a separate process so its model is released before
the next stage loads. The 1.28-second shape is experimental, not upstream's
normal 5.12-second padding. This script never changes the installed effect.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VAE_WORKER = ROOT / "effects/audio_sr/audio_sr_gpu_vae_trial.py"
VOCODER_WORKER = ROOT / "effects/audio_sr/audio_sr_hybrid_vocoder_probe.py"
RATE = 48000
FRAMES = 128
SAMPLES = FRAMES * 480
LATENT_SCALE = 0.3342401385307312


def free_gib() -> float:
    with open("/proc/meminfo", encoding="ascii") as stream:
        for line in stream:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024**2
    raise OSError("MemAvailable unavailable")


def atomic_npz(path: Path, **arrays) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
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


def prepare(args) -> None:
    import soundfile as sf
    from scipy.signal import resample_poly
    import torch
    torch.set_num_threads(2)
    from audiosr import utils

    source, rate = sf.read(args.input_wav, dtype="float32", always_2d=True)
    if source.shape[1] != 1 or not np.isfinite(source).all():
        raise ValueError("First bounded trial requires finite mono WAV")
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        source = resample_poly(source[:, 0], RATE // divisor, rate // divisor)
    else:
        source = source[:, 0]
    start = round(args.start_seconds * RATE)
    source = np.asarray(source[start:start + SAMPLES], dtype=np.float32)
    if source.shape != (SAMPLES,):
        raise ValueError("Selected source excerpt must contain 1.28 seconds")
    original = source.copy()
    np.random.seed(args.seed)
    normalized = utils.normalize_wav(source.copy())[None, :]
    mel, stft = utils.wav_feature_extraction(normalized, FRAMES)
    batch = {"waveform": torch.from_numpy(normalized.copy()),
             "stft": stft, "sampling_rate": RATE}
    lowpass_wave = utils.lowpass_filtering_prepare_inference(batch)["waveform_lowpass"]
    lowpass_mel, _ = utils.wav_feature_extraction(lowpass_wave, FRAMES)
    if lowpass_mel.shape != (FRAMES, 256):
        raise ValueError(f"Invalid prepared mel shape: {tuple(lowpass_mel.shape)}")
    atomic_npz(args.output_dir / "prepared.npz",
               source=original, lowpass_wave=lowpass_wave.numpy()[0],
               lowpass_mel=lowpass_mel.numpy())
    print(f"stage=prepared input_rate={rate} frames={FRAMES} "
          f"free_gib={free_gib():.2f}", flush=True)


def condition(args) -> None:
    import torch
    import torch_directml
    from audiosr.utils import get_basic_config
    from audiosr.latent_diffusion.modules.diffusionmodules.model import Encoder
    from audiosr.latent_diffusion.modules.distributions.distributions import DiagonalGaussianDistribution

    if free_gib() < args.min_free_gib:
        raise MemoryError("Insufficient host RAM before conditioner")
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
    with np.load(args.output_dir / "prepared.npz", allow_pickle=False) as packed:
        mel = torch.from_numpy(packed["lowpass_mel"].copy())[None, None].to(device)
    torch.manual_seed(args.seed)
    # Upstream samples the first-stage encoder before the conditioner. Its
    # value is unused for generation, but its RNG draw precedes conditioning.
    torch.randn((1, 16, 16, 32))
    started = time.monotonic()
    with torch.no_grad():
        moments = quant(encoder(mel)).cpu()
        cond = DiagonalGaussianDistribution(moments).sample().numpy()
    if cond.shape != (1, 16, 16, 32) or not np.isfinite(cond).all():
        raise ValueError(f"Invalid condition {cond.shape}")
    atomic_npz(args.output_dir / "condition.npz", cond=cond.astype(np.float32),
               rng_state=torch.get_rng_state().numpy())
    print(f"stage=conditioned seconds={time.monotonic()-started:.3f} "
          f"free_gib={free_gib():.2f}", flush=True)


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


def diffuse(args) -> None:
    import torch
    import torch_directml
    from audiosr.utils import get_basic_config
    from audiosr.latent_diffusion.modules.diffusionmodules.openaimodel import UNetModel

    if free_gib() < args.min_free_gib:
        raise MemoryError("Insufficient host RAM before diffusion")
    torch.set_num_threads(2)
    config = get_basic_config()["model"]["params"]["unet_config"]["params"]
    model = UNetModel(**config).eval()
    model.load_state_dict(checkpoint_weights(args.checkpoint,
                          "model.diffusion_model."), strict=True)
    gc.collect()
    device = torch_directml.device()
    model.to(device)
    if free_gib() < args.min_running_free_gib:
        raise MemoryError("Insufficient host RAM after diffusion model load")
    with np.load(args.output_dir / "condition.npz", allow_pickle=False) as packed:
        cond = torch.from_numpy(packed["cond"].copy()).float()
        torch.set_rng_state(torch.from_numpy(packed["rng_state"].copy()))
    shape = tuple(cond.shape)
    times, at, previous, sigmas = ddim_schedule(args.steps)
    sample = torch.randn(shape, dtype=torch.float32)
    completed = 0
    if args.resume:
        checkpoints = sorted(args.output_dir.glob("ddim_step_*.npz"))
        if checkpoints:
            last = checkpoints[-1]
            completed = int(last.stem.rsplit("_", 1)[1])
            with np.load(last, allow_pickle=False) as packed:
                saved = packed["sample"].copy()
                next_index = int(packed["next_index"])
            if (not 1 <= completed <= args.steps or next_index != args.steps - completed
                    or saved.shape != shape or saved.dtype != np.float32
                    or not np.isfinite(saved).all()):
                raise ValueError(f"Invalid DDIM resume checkpoint: {last}")
            for _ in range(completed):
                torch.randn(shape, dtype=torch.float32)
            sample = torch.from_numpy(saved)
            print(f"stage=ddim-resume completed={completed} checkpoint={last}", flush=True)
    for index in range(args.steps - completed - 1, -1, -1):
        started = time.monotonic()
        timestep = int(times[index])
        ts = torch.tensor([timestep], dtype=torch.long, device=device)
        with torch.no_grad():
            x = sample.to(device)
            value = model(torch.cat((x, (cond * LATENT_SCALE).to(device)), 1),
                          ts, context_list=[], context_attn_mask_list=[]).cpu()
            uncond = torch.full_like(cond, -11.4981)
            value_uncond = model(torch.cat((x, (uncond * LATENT_SCALE).to(device)), 1),
                                 ts, context_list=[], context_attn_mask_list=[]).cpu()
        v = value_uncond + args.guidance * (value - value_uncond)
        alpha = at[index]
        ap = previous[index]
        sigma = sigmas[index]
        eps = alpha.sqrt() * v + (1 - alpha).sqrt() * sample
        pred_x0 = alpha.sqrt() * sample - (1 - alpha).sqrt() * v
        noise = torch.randn(shape, dtype=torch.float32)
        sample = ap.sqrt() * pred_x0 + torch.sqrt(torch.clamp(
            1 - ap - sigma.square(), min=0)) * eps + sigma * noise
        if not torch.isfinite(sample).all():
            raise ValueError("Nonfinite DDIM sample")
        atomic_npz(args.output_dir / f"ddim_step_{args.steps-index:03d}.npz",
                   sample=sample.numpy(), next_index=np.array(index, dtype=np.int32))
        print(f"stage=ddim-step step={args.steps-index}/{args.steps} "
              f"seconds={time.monotonic()-started:.3f} free_gib={free_gib():.2f}",
              flush=True)
        if free_gib() < args.min_running_free_gib:
            raise MemoryError("Host RAM floor reached during diffusion")
    np.save(args.output_dir / "latent.npy", sample.numpy(), allow_pickle=False)


def finalize(args) -> None:
    with np.load(args.output_dir / "prepared.npz", allow_pickle=False) as packed:
        lowpass_mel = packed["lowpass_mel"].copy()
    with np.load(args.output_dir / "vae" / "directml_vae_decoded.npz",
                 allow_pickle=False) as packed:
        decoded = packed["decoded"].copy()
    if decoded.shape != (1, FRAMES, 256):
        raise ValueError(f"Invalid VAE output {decoded.shape}")
    # Match upstream mel_replace_ops before the vocoder stage.
    mel = decoded[0]
    energy = np.cumsum(np.exp(lowpass_mel).sum(axis=0))
    threshold = energy[-1] * 0.985
    cutoff = next((256 - i for i in range(1, 256)
                   if energy[-i] < threshold), 0)
    mel[:, :cutoff] = lowpass_mel[:, :cutoff]
    atomic_npz(args.output_dir / "decoded.npz", decoded=mel[None])
    print(f"stage=mel-replaced cutoff={cutoff}", flush=True)

    # The worker's waveform is generated in the following separate process.
    # This function is called again with --stage finish after that process.


def finish(args) -> None:
    import librosa
    import soundfile as sf

    with np.load(args.output_dir / "prepared.npz", allow_pickle=False) as packed:
        source = packed["source"].copy()
        lowpass = packed["lowpass_wave"].copy()
    with np.load(args.output_dir / "vocoder.npz", allow_pickle=False) as packed:
        waveform = packed["waveform"].reshape(-1).copy()[:SAMPLES]
    if waveform.shape != source.shape:
        raise ValueError("Vocoder output length mismatch")
    # Mirror upstream low-band STFT replacement and final 0.5-peak normalization.
    in_stft = librosa.stft(lowpass)
    out_stft = librosa.stft(waveform)
    energy = np.cumsum(np.abs(in_stft).sum(axis=1))
    threshold = energy[-1] * 0.985
    cutoff = next((len(energy) - i for i in range(1, len(energy))
                   if energy[-i] < threshold), 0)
    denominator = np.abs(out_stft[cutoff]).sum()
    ratio = np.clip(np.abs(in_stft[cutoff]).sum() / max(denominator, 1e-12),
                    0.8, 1.2)
    out_stft[:cutoff] = in_stft[:cutoff] / ratio
    result = librosa.istft(out_stft, length=SAMPLES)
    peak = np.max(np.abs(result))
    if peak <= 1e-12 or not np.isfinite(peak):
        raise ValueError("Invalid final peak")
    result = (0.5 * result / peak).astype(np.float32)
    result -= result.mean()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite output waveform")
    sf.write(args.output_dir / "bounded_audio_sr.wav", result, RATE, subtype="FLOAT")
    sf.write(args.output_dir / "source_excerpt.wav", source, RATE, subtype="FLOAT")
    print(f"stage=audio-complete samples={len(result)} peak={float(np.max(np.abs(result))):.4f}",
          flush=True)


def run_stage(args) -> None:
    {"prepare": prepare, "condition": condition, "diffuse": diffuse,
     "mel": finalize, "finish": finish}[args.stage](args)


def run_command(args, name: str, command: list[str]) -> dict:
    if free_gib() < args.min_free_gib:
        raise MemoryError(f"RAM floor reached before {name}")
    path = args.output_dir / f"{name}.log"
    started = time.monotonic()
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT), str(ROOT / "effects/audio_sr"),
                                         env.get("PYTHONPATH", "")))
    with path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, env=env, stdout=log,
                                   stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                if time.monotonic() - started > args.timeout_seconds or free_gib() < args.min_running_free_gib:
                    process.kill()
                    process.wait()
                    raise RuntimeError(f"{name} exceeded time or RAM limit; see {path}")
                time.sleep(1)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    result = {"exit_code": process.returncode,
              "wall_seconds": round(time.monotonic() - started, 3),
              "log": str(path), "free_gib_after": round(free_gib(), 3)}
    print(f"trial=stage-complete name={name} exit={process.returncode} "
          f"seconds={result['wall_seconds']}", flush=True)
    if process.returncode:
        raise RuntimeError(f"{name} failed; see {path}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input-wav", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start-seconds", type=float, default=0)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--guidance", type=float, default=2.6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout-seconds", type=float, default=240)
    parser.add_argument("--min-free-gib", type=float, default=3)
    parser.add_argument("--min-running-free-gib", type=float, default=2.5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stage", choices=("prepare", "condition", "diffuse", "mel", "finish"),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform != "linux" or not args.checkpoint.is_file() or not args.input_wav.is_file():
        parser.error("Linux, a local Basic checkpoint, and an input WAV are required")
    if args.steps not in (2, 4, 10, 50, 100) or not 1 <= args.guidance <= 8:
        parser.error("Use 2, 4, 10, 50, or 100 steps and guidance 1..8")
    if args.stage:
        run_stage(args)
        return 0
    if args.resume:
        report_path = args.output_dir / "report.json"
        if not report_path.is_file():
            parser.error("Resume requires an existing trial report")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (report.get("steps") != args.steps
                or not math.isclose(report.get("guidance", -1), args.guidance)
                or report.get("production_modified") is not False):
            parser.error("Resume settings do not match the saved trial")
        report["status"] = "running"
        report.pop("error", None)
    else:
        try:
            args.output_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error(f"Use a fresh output directory: {args.output_dir}")
        report = {"scope": "isolated checkpointed 1.28-second real-audio Basic trial",
                  "production_modified": False, "steps": args.steps,
                  "guidance": args.guidance, "stages": {}, "status": "running"}
    common = ["--checkpoint", str(args.checkpoint), "--input-wav", str(args.input_wav),
              "--output-dir", str(args.output_dir), "--start-seconds", str(args.start_seconds),
              "--steps", str(args.steps), "--guidance", str(args.guidance),
              "--seed", str(args.seed), "--min-free-gib", str(args.min_free_gib),
              "--min-running-free-gib", str(args.min_running_free_gib)]
    if args.resume:
        common.append("--resume")
    try:
        for stage in ("prepare", "condition", "diffuse"):
            if args.resume and report["stages"].get(stage, {}).get("exit_code") == 0:
                print(f"trial=stage-reuse name={stage}", flush=True)
                continue
            print(f"trial=stage-start name={stage}", flush=True)
            report["stages"][stage] = run_command(args, stage,
                [sys.executable, str(Path(__file__).resolve()), *common,
                 "--stage", stage])
        print("trial=stage-start name=vae", flush=True)
        report["stages"]["vae"] = run_command(args, "vae", [
            sys.executable, str(VAE_WORKER), "--worker", "--backend", "directml",
            "--latent-input", str(args.output_dir / "latent.npy"),
            "--checkpoint", str(args.checkpoint),
            "--audiosr-site-packages", sysconfig.get_paths()["purelib"],
            "--output-dir", str(args.output_dir / "vae"), "--allow-short-tail",
            "--min-free-gib", str(args.min_free_gib),
            "--confirm-job-stopped", "--confirm-gpu-risk"])
        report["stages"]["mel"] = run_command(args, "mel", [
            sys.executable, str(Path(__file__).resolve()), *common, "--stage", "mel"])
        print("trial=stage-start name=vocoder", flush=True)
        report["stages"]["vocoder"] = run_command(args, "vocoder", [
            sys.executable, str(VOCODER_WORKER), "--checkpoint", str(args.checkpoint),
            "--work-dir", str(args.output_dir), "--backend", "directml",
            "--frames", str(FRAMES), "--output-npz", str(args.output_dir / "vocoder.npz"),
            "--timeout-seconds", str(args.timeout_seconds),
            "--min-free-gib", str(args.min_free_gib),
            "--min-running-free-gib", str(args.min_running_free_gib)])
        report["stages"]["finish"] = run_command(args, "finish", [
            sys.executable, str(Path(__file__).resolve()), *common, "--stage", "finish"])
        report["status"] = "passed"
        report["audio"] = str(args.output_dir / "bounded_audio_sr.wav")
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n",
                                                  encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
