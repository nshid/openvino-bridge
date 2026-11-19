"""Complete a six-second DirectML trial with sequential model reuse.

The first two windows may come from earlier isolated runs, or all five
1.28-second windows can share each GPU stage model in turn. This never
updates the installed Audacity effect.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import time
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from run_linux_bounded_audio_sr_trial import (
    LATENT_SCALE, RATE, SAMPLES, atomic_npz, checkpoint_weights,
    ddim_schedule, finish, free_gib, prepare,
)
from run_linux_bounded_six_second_trial import (
    DURATION, STARTS, assemble, check_window, input_excerpt,
)


def window_indices(args) -> tuple[int, ...]:
    return tuple(range(5)) if args.all_windows else (2, 3, 4)


def folders(args) -> list[Path]:
    return [args.output_dir / f"window_{index:02d}" for index in window_indices(args)]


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
    for index, folder in zip(window_indices(args), folders(args)):
        with np.load(folder / "prepared.npz", allow_pickle=False) as packed:
            mel = torch.from_numpy(packed["lowpass_mel"].copy())[None, None].to(device)
        torch.manual_seed(args.seed)
        torch.randn((1, 16, 16, 32))
        started = time.monotonic()
        with torch.no_grad():
            moments = quant(encoder(mel)).cpu()
            value = DiagonalGaussianDistribution(moments).sample().numpy()
        if value.shape != (1, 16, 16, 32) or not np.isfinite(value).all():
            raise ValueError(f"Invalid conditioner output for window {index}")
        atomic_npz(folder / "condition.npz", cond=value.astype(np.float32),
                   rng_state=torch.get_rng_state().numpy())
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
    model.to(device)
    guard(args, "diffusion-ready")
    times, at, previous, sigmas = ddim_schedule(args.steps)
    for window, folder in zip(window_indices(args), folders(args)):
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
        cond_gpu = (cond * LATENT_SCALE).to(device)
        uncond_gpu = (uncond * LATENT_SCALE).to(device)
        for index in range(args.steps - completed - 1, -1, -1):
            started = time.monotonic()
            timestep = int(times[index])
            ts = torch.tensor([timestep], dtype=torch.long, device=device)
            with torch.no_grad():
                x = sample.to(device)
                v_cond = model(torch.cat((x, cond_gpu), 1), ts,
                               context_list=[], context_attn_mask_list=[]).cpu()
                v_uncond = model(torch.cat((x, uncond_gpu), 1), ts,
                                 context_list=[], context_attn_mask_list=[]).cpu()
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
                print(f"stage=ddim-step window={window} step={step}/{args.steps} "
                      f"seconds={time.monotonic()-started:.2f}", flush=True)
                guard(args, f"ddim-window-{window}-step-{step}")
        np.save(folder / "latent.npy", sample.numpy(), allow_pickle=False)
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
        if value.shape != (1, 16, 16, 32) or not np.isfinite(value).all():
            raise ValueError(f"Invalid latent in window {window}")
        started = time.monotonic()
        with torch.no_grad():
            mel = decoder(post_quant(torch.from_numpy(value / LATENT_SCALE).to(device)))
            result = mel.cpu().numpy()
        if result.ndim == 4 and result.shape[1] == 1:
            result = result[:, 0]
        if result.shape != (1, 128, 256) or not np.isfinite(result).all():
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
    import torch_directml

    torch.set_num_threads(2)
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
    device = torch_directml.device()
    model.to(device)
    guard(args, "vocoder-ready")
    for window, folder in zip(window_indices(args), folders(args)):
        with np.load(folder / "decoded.npz", allow_pickle=False) as packed:
            mel = packed["decoded"].copy()
        if mel.shape != (1, 128, 256) or not np.isfinite(mel).all():
            raise ValueError(f"Invalid vocoder mel in window {window}")
        started = time.monotonic()
        with torch.no_grad():
            wave = model(torch.from_numpy(mel).permute(0, 2, 1).to(device))
            result = wave.cpu().numpy()
        if (result.shape[:2] != (1, 1) or result.shape[-1] < SAMPLES
                or result.shape[-1] > SAMPLES + 32 or not np.isfinite(result).all()):
            raise ValueError(f"Invalid vocoder output in window {window}")
        atomic_npz(folder / "vocoder.npz", waveform=result.astype(np.float32))
        print(f"stage=vocoder-window-complete window={window} "
              f"seconds={time.monotonic()-started:.2f}", flush=True)
        guard(args, f"vocoder-window-{window}")


def stage_worker(args) -> None:
    {"condition": condition_group, "diffuse": diffuse_group,
     "vae": vae_group, "mel": mel_group,
     "vocoder": vocoder_group}[args.stage](args)


def run_stage(args, stage: str, timeout: float) -> dict:
    command = [sys.executable, str(Path(__file__).resolve()),
               "--checkpoint", str(args.checkpoint), "--output-dir", str(args.output_dir),
               "--input-wav", str(args.input_wav),
               "--steps", str(args.steps), "--guidance", str(args.guidance),
               "--seed", str(args.seed), "--stage", stage]
    if args.all_windows:
        command.append("--all-windows")
    else:
        command.extend(("--first-window", str(args.first_window)))
    started = time.monotonic()
    log_path = args.output_dir / f"grouped_{stage}.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        while process.poll() is None:
            if time.monotonic() - started > timeout or free_gib() < args.min_running_free_gib:
                process.kill()
                process.wait()
                raise RuntimeError(f"{stage} exceeded time or RAM limit; see {log_path}")
            time.sleep(1)
    print(f"trial=grouped-stage-complete name={stage} exit={process.returncode} "
          f"seconds={time.monotonic()-started:.2f}", flush=True)
    if process.returncode:
        raise RuntimeError(f"{stage} failed; see {log_path}")
    return {"wall_seconds": round(time.monotonic()-started, 3),
            "log": str(log_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input-wav", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--first-window", type=Path)
    parser.add_argument("--all-windows", action="store_true")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=2.6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-running-free-gib", type=float, default=2.5)
    parser.add_argument("--stage", choices=("condition", "diffuse", "vae", "mel", "vocoder"),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform != "linux" or not args.checkpoint.is_file():
        parser.error("Linux and the local Basic checkpoint are required")
    if not args.all_windows and args.first_window is None:
        parser.error("--first-window is required unless --all-windows is used")
    if args.stage:
        stage_worker(args)
        return 0
    source = input_excerpt(args.input_wav)
    reused = [] if args.all_windows else [
        check_window(args.first_window, source, STARTS[0], args.steps, args.guidance),
        check_window(args.output_dir / "window_01", source, STARTS[1],
                     args.steps, args.guidance)]
    report_path = args.output_dir / "grouped_report.json"
    previous = (json.loads(report_path.read_text(encoding="utf-8"))
                if report_path.is_file() else {})
    if previous and (previous.get("steps") != args.steps
                     or not math.isclose(previous.get("guidance", -1), args.guidance)):
        raise ValueError("Saved group settings differ from this run")
    report = {"scope": "five sequential 1.28-second windows; shared GPU model per stage",
              "production_modified": False, "steps": args.steps,
              "guidance": args.guidance, "seed": args.seed,
              "all_windows": args.all_windows, "status": "running",
              "stages": previous.get("stages", {})}
    try:
        for index, folder in zip(window_indices(args), folders(args)):
            folder.mkdir(exist_ok=True)
            if not (folder / "prepared.npz").is_file():
                command = [sys.executable, str(Path(__file__).with_name(
                    "run_linux_bounded_audio_sr_trial.py")),
                    "--checkpoint", str(args.checkpoint),
                    "--input-wav", str(args.input_wav),
                    "--output-dir", str(folder), "--start-seconds", str(STARTS[index]/RATE),
                    "--stage", "prepare"]
                with (args.output_dir / f"grouped_prepare_{index}.log").open(
                        "w", encoding="utf-8") as log:
                    process = subprocess.run(command, stdout=log,
                                             stderr=subprocess.STDOUT, timeout=600)
                if process.returncode:
                    raise RuntimeError(f"Preparation failed in window {index}")
            with np.load(folder / "prepared.npz", allow_pickle=False) as packed:
                if not np.array_equal(packed["source"],
                                      source[STARTS[index]:STARTS[index]+SAMPLES]):
                    raise ValueError(f"Prepared source mismatch in window {index}")
        for stage, timeout in (("condition", 900), ("diffuse", 2400),
                               ("vae", 900), ("mel", 120), ("vocoder", 900)):
            if stage in report["stages"]:
                name = {"condition": "condition.npz", "diffuse": "latent.npy",
                        "vae": "vae/directml_vae_decoded.npz",
                        "mel": "decoded.npz", "vocoder": "vocoder.npz"}[stage]
                if not all((folder / name).is_file() for folder in folders(args)):
                    raise ValueError(f"Saved {stage} stage has missing outputs")
                print(f"trial=grouped-stage-reuse name={stage}", flush=True)
                continue
            print(f"trial=grouped-stage-start name={stage}", flush=True)
            report["stages"][stage] = run_stage(args, stage, timeout)
            report_path.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        for index, folder in zip(window_indices(args), folders(args)):
            settings = SimpleNamespace(output_dir=folder)
            finish(settings)
            (folder / "report.json").write_text(json.dumps({
                "status": "passed", "steps": args.steps, "guidance": args.guidance,
                "production_modified": False}, indent=2)+"\n", encoding="utf-8")
        parts = reused + [check_window(folder, source, STARTS[index],
                        args.steps, args.guidance) for index, folder in
                        zip(window_indices(args), folders(args))]
        length = round(DURATION * RATE)
        output = assemble(parts, length)
        sf.write(args.output_dir / "source_6s.wav", source[:length], RATE,
                 subtype="FLOAT")
        audio_path = args.output_dir / f"bounded_{str(args.guidance).replace('.', 'p')}_{args.steps}step_6s.wav"
        sf.write(audio_path, output, RATE,
                 subtype="FLOAT")
        report["status"] = "passed"
        report["audio"] = str(audio_path)
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
    report_path.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
