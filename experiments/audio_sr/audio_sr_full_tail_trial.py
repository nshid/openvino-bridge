"""Trial-only 1.28s or 2.56s FP32 AudioSR tail through DDIM, VAE, and vocoder.

Uses the production front-end/postprocessor formulas and saved job settings,
but writes all fixtures, checkpoints, and the comparison WAV to a new directory.
The result is for listening validation, not automatic production promotion.
"""

from __future__ import annotations
import experiment_paths

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import types

import numpy as np
import torch


FRAMES = 256
HOP = 480
OVERLAP = 4800
SHAPE = (1, 16, 32, 32)


def source_helpers():
    # The CPU AudioSR environment has TorchAudio but not OpenVINO. The selected
    # front-end/postprocess functions never call OpenVINO; satisfy import-time
    # names only, while reusing their exact source implementation.
    if "openvino" not in sys.modules:
        stub = types.ModuleType("openvino")
        stub.Core = object
        sys.modules["openvino"] = stub
    if "patch_audiosr_groupnorm" not in sys.modules:
        stub = types.ModuleType("patch_audiosr_groupnorm")
        stub.replace_groupnorm = lambda model: None
        sys.modules["patch_audiosr_groupnorm"] = stub
    import audio_sr_runner as sr
    return sr


def save_npz(path: Path, **arrays) -> None:
    with path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)


def run_phase(args: argparse.Namespace, report: dict, name: str, command: list[str],
              timeout: int) -> None:
    from audio_sr_ddpm_directml_probe import _free_ram_gib

    available = _free_ram_gib()
    if available < args.min_free_gib:
        raise MemoryError(f"Only {available:.2f} GiB RAM before {name}")
    log = args.output_dir / f"{name}.log"
    print(f"trial=phase-start name={name} free_ram_gib={available:.2f}", flush=True)
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        try:
            while True:
                try:
                    code = process.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    elapsed = time.monotonic() - started
                    if elapsed >= timeout:
                        sr = source_helpers()
                        sr._stop_vocoder_process_tree(process)
                        raise TimeoutError(f"{name} exceeded {timeout}s; see {log}")
                    print(f"trial=heartbeat name={name} elapsed_seconds={elapsed:.0f} "
                          f"free_ram_gib={_free_ram_gib():.2f}", flush=True)
        except BaseException:
            if process.poll() is None:
                source_helpers()._stop_vocoder_process_tree(process)
            raise
    if code != 0:
        raise RuntimeError(f"{name} exited {code}; see {log}")
    report["phases"][name] = {"wall_seconds": round(time.monotonic() - started, 3),
                              "log": str(log)}
    print(f"trial=phase-complete name={name} "
          f"seconds={report['phases'][name]['wall_seconds']}", flush=True)


def prepare_channel(sr, wav: torch.Tensor, model_root: Path, channel: int,
                    starts: list[int], seed: int, folder: Path) -> dict:
    start = starts[-1]
    segment = wav[channel, start:]
    original_length = int(segment.numel())
    chunk_samples = FRAMES * HOP
    if not 0 < original_length < chunk_samples:
        raise RuntimeError(f"Unexpected final segment length: {original_length}")
    segment = segment.float()
    segment = segment - segment.mean()
    segment = segment / (segment.abs().max() + 1e-8) * 0.5
    segment = torch.nn.functional.pad(segment, (0, chunk_samples - original_length))
    stft = sr._magnitude_stft(segment)
    if tuple(stft.shape) != (FRAMES, 1025):
        raise RuntimeError(f"Front-end returned wrong STFT shape: {stft.shape}")
    cutoff_bin = sr._spectral_cutoff(stft.transpose(0, 1))
    cutoff_hz = cutoff_bin / 1024.0 * 24000.0
    if cutoff_hz < 1000:
        cutoff_hz = 24000.0
    lowpass_wave = sr._lowpass_for_condition(segment, cutoff_hz)
    lowpass_mel, _ = sr._features(lowpass_wave, sr.load_mel_basis(model_root))
    if tuple(lowpass_mel.shape) != (FRAMES, 256):
        raise RuntimeError(f"Unexpected low-pass mel shape: {lowpass_mel.shape}")
    channel_seed = seed + channel * len(starts) + (len(starts) - 1)
    conditioner_path = folder / "conditioner_fixture.npz"
    save_npz(conditioner_path,
             mel=np.ascontiguousarray(lowpass_mel.numpy()[None, None], dtype=np.float32),
             noise=np.random.default_rng(channel_seed % (2**32)).standard_normal(
                 SHAPE).astype(np.float32))
    save_npz(folder / "prepared.npz",
             lowpass_mel=np.ascontiguousarray(lowpass_mel.numpy(), dtype=np.float32),
             lowpass_wave=np.ascontiguousarray(lowpass_wave.numpy(), dtype=np.float32))
    return {"start_sample": start, "actual_samples": original_length,
            "window_samples": chunk_samples, "cutoff_hz": cutoff_hz,
            "seed": channel_seed, "conditioner_fixture": str(conditioner_path)}


def prepare_ddim(sr, condition_path: Path, steps: int, guidance: float,
                 seed: int, output: Path) -> None:
    cond = np.load(condition_path, allow_pickle=False)
    if cond.shape != SHAPE or cond.dtype != np.float32 or not np.isfinite(cond).all():
        raise RuntimeError("Invalid short conditioner output")
    generator = sr._sampler_generator_after_encode(seed, SHAPE)
    times, at, ap, sigmas = sr._ddim_schedule(steps)
    save_npz(output, cond=np.ascontiguousarray(cond),
             start=torch.randn(SHAPE, generator=generator,
                               dtype=torch.float32).numpy(),
             noises=np.stack([torch.randn(SHAPE, generator=generator,
                                           dtype=torch.float32).numpy()
                              for _ in range(steps)]),
             times=times.numpy(), alpha_t=at.numpy(), alpha_prev=ap.numpy(),
             sigmas=sigmas.numpy(), guidance=np.asarray(guidance, dtype=np.float32))


def prepare_vocoder(folder: Path, decoded_path: Path) -> None:
    with np.load(decoded_path, allow_pickle=False) as packed:
        decoded = packed["decoded"].copy()
    if decoded.shape != (1, FRAMES, 256) or not np.isfinite(decoded).all():
        raise RuntimeError(f"Invalid GPU VAE output: {decoded.shape}")
    vocoder_input = folder / "vocoder-input"
    vocoder_input.mkdir()
    save_npz(vocoder_input / "decoded.npz", decoded=decoded.astype(np.float32))
    with np.load(folder / "prepared.npz", allow_pickle=False) as packed:
        lowpass_mel = packed["lowpass_mel"].copy()
    save_npz(vocoder_input / "prepared.npz", lowpass_mel=lowpass_mel)


def finish_channel(sr, folder: Path, actual_samples: int) -> np.ndarray:
    tiles = []
    for index in range(FRAMES // 128):
        with np.load(folder / "tiles" / f"vocoder_tile_{index:03d}.npz",
                     allow_pickle=False) as packed:
            tile = packed["waveform"].copy()
        if tile.shape != (1, 1, 128 * HOP) or tile.dtype != np.float32 \
                or not np.isfinite(tile).all():
            raise RuntimeError(f"Invalid GPU vocoder tile {index}: {tile.shape}")
        tiles.append(tile)
    waveform = np.concatenate(tiles, axis=-1)
    with np.load(folder / "prepared.npz", allow_pickle=False) as packed:
        lowpass_wave = packed["lowpass_wave"].copy()
    restored = sr._postprocess_vocoder(
        torch.from_numpy(waveform.copy()).reshape(-1),
        torch.from_numpy(lowpass_wave.copy())).numpy()
    if restored.shape != (FRAMES * HOP,) or not np.isfinite(restored).all():
        raise RuntimeError(f"Invalid restored waveform: {restored.shape}")
    tail = restored[:actual_samples].astype(np.float32, copy=True)
    with (folder / "tail.npy").open("wb") as stream:
        np.save(stream, tail, allow_pickle=False)
    return tail


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    delta = a.astype(np.float64) - b.astype(np.float64)
    rmse = float(np.sqrt(np.mean(delta * delta)))
    return {"rmse": rmse, "relative_rmse": rmse / max(
        float(np.sqrt(np.mean(b.astype(np.float64) ** 2))), 1e-12),
            "max_abs_difference": float(np.max(np.abs(delta))),
            "correlation": float(np.corrcoef(a.ravel(), b.ravel())[0, 1])}


def run(args: argparse.Namespace) -> None:
    if not args.confirm_gpu_risk or not args.confirm_job_stopped:
        raise RuntimeError("Close Audacity and confirm both GPU risk and stopped job")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a fresh trial directory: {args.output_dir}")
    manifest_path = args.work_dir / "run.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    input_path = Path(manifest["input"])
    baseline_path = args.work_dir.parent / "output.wav"
    model_root = Path(manifest["models"])
    checkpoint = Path(manifest["vocoder_checkpoint"])
    required = (input_path, baseline_path, checkpoint, args.gpu_python,
                args.onnx_python, args.generator_source,
                args.model_dir / "ddpm.onnx",
                args.model_dir / "vae_feature_extract.onnx",
                model_root / "mel_24000_cpu.raw")
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    if (manifest["channels"] != 2 or manifest["chunk_samples"] != 245760
            or manifest["overlap_samples"] != OVERLAP
            or manifest["ddpm_backend"] != "directml-fp32-experimental-v1"
            or manifest["steps"] != 50):
        raise RuntimeError("Saved job identity does not match this bounded trial")
    starts = [0]
    while starts[-1] + manifest["chunk_samples"] < manifest["samples"]:
        starts.append(starts[-1] + manifest["chunk_samples"] - OVERLAP)
    if len(starts) != 3 or starts[-1] != 481920:
        raise RuntimeError(f"Unexpected saved-job chunk starts: {starts}")
    plan = {"status": "planned", "production_modified": False,
            "source": str(args.work_dir), "reference_wav": str(baseline_path),
            "window_seconds": FRAMES * HOP / 48000,
            "channels": 2, "steps": manifest["steps"],
            "tail_seconds": (manifest["samples"] - starts[-1]) / 48000,
            "output_dir": str(args.output_dir)}
    if args.dry_run:
        print(json.dumps(plan, indent=2), flush=True)
        return
    sr = source_helpers()
    # The saved Audacity input is IEEE-float WAV. This CPU trial environment's
    # TorchCodec cannot open it, while SoundFile reads its float32 samples
    # without resampling or changing their values.
    import soundfile as sf
    input_samples, input_rate = sf.read(input_path, dtype="float32", always_2d=True)
    if input_rate != 48000:
        raise RuntimeError(f"Unexpected saved input sample rate: {input_rate}")
    wav = torch.from_numpy(input_samples.T.copy())
    if tuple(wav.shape) != (2, manifest["samples"]):
        raise RuntimeError(f"Unexpected input shape: {tuple(wav.shape)}")
    args.output_dir.mkdir(parents=True)
    report = dict(plan, status="running", phases={}, channel_results={})
    report_path = args.output_dir / "report.json"
    def save() -> None:
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    save()
    try:
        new_tails = []
        for channel in (0, 1):
            folder = args.output_dir / f"channel_{channel:02d}"
            folder.mkdir()
            prepared = prepare_channel(sr, wav, model_root, channel, starts,
                                       manifest["seed"], folder)
            report["channel_results"][str(channel)] = prepared
            save()
            gpu_worker = Path(__file__).with_name("audio_sr_full_tail_gpu.py")
            condition = folder / "condition.npy"
            run_phase(args, report, f"channel_{channel}_conditioner", [
                str(args.onnx_python), str(gpu_worker), "--stage", "conditioner",
                "--frames", str(FRAMES),
                "--fixture", prepared["conditioner_fixture"],
                "--model", str(args.model_dir / "vae_feature_extract.onnx"),
                "--output", str(condition), "--min-free-gib", str(args.min_free_gib),
                "--confirm-gpu-risk"], args.stage_timeout_seconds)
            save()
            fixture = folder / "ddim_fixture.npz"
            prepare_ddim(sr, condition, manifest["steps"], manifest["guidance"],
                         prepared["seed"], fixture)
            steps_dir = folder / "steps"
            run_phase(args, report, f"channel_{channel}_ddim", [
                str(args.onnx_python), str(gpu_worker), "--stage", "ddim",
                "--frames", str(FRAMES),
                "--fixture", str(fixture), "--model", str(args.model_dir / "ddpm.onnx"),
                "--step-dir", str(steps_dir), "--min-free-gib", str(args.min_free_gib),
                "--confirm-gpu-risk"], args.ddim_timeout_seconds)
            save()
            latent = steps_dir / f"step_{manifest['steps']:03d}.npy"
            with latent.open("rb") as stream:
                sample = np.load(stream, allow_pickle=False)
            if sample.shape != SHAPE or sample.dtype != np.float32 or not np.isfinite(sample).all():
                raise RuntimeError("Invalid final shortened DDIM latent")
            decoded = folder / "directml_vae_decoded.npz"
            run_phase(args, report, f"channel_{channel}_vae", [
                str(args.gpu_python), str(gpu_worker), "--stage", "vae",
                "--frames", str(FRAMES),
                "--fixture", str(latent), "--output", str(decoded),
                "--checkpoint", str(checkpoint), "--site-packages",
                str(args.audiosr_site_packages), "--min-free-gib", str(args.min_free_gib),
                "--confirm-gpu-risk"], args.stage_timeout_seconds)
            save()
            prepare_vocoder(folder, decoded)
            tiles_dir = folder / "tiles"
            tiles_dir.mkdir()
            run_phase(args, report, f"channel_{channel}_vocoder", [
                str(args.gpu_python), str(experiment_paths.runtime_file("audio_sr_hybrid_vocoder_probe.py")),
                "--checkpoint", str(checkpoint), "--work-dir", str(folder / "vocoder-input"),
                "--backend", "directml", "--generator-source", str(args.generator_source),
                "--profile-output", str(folder / "vocoder_profile.json"),
                "--frames", str(FRAMES), "--threads", "1",
                "--tile-count", "128", "--tile-context", "64",
                "--tile-starts", *(str(start) for start in range(0, FRAMES, 128)),
                "--tile-output-dir", str(tiles_dir),
                "--timeout-seconds", str(args.vocoder_timeout_seconds),
                "--min-free-gib", str(args.min_free_gib),
                "--min-running-free-gib", str(args.min_running_free_gib)],
                args.vocoder_timeout_seconds + 60)
            save()
            tail = finish_channel(sr, folder, prepared["actual_samples"])
            new_tails.append(tail)
            old_tail = np.load(args.work_dir / f"channel_{channel:02d}.chunk_00002.npy",
                               allow_pickle=False)
            report["channel_results"][str(channel)]["vs_reference_tail"] = compare(
                tail, old_tail)
            save()
        import soundfile as sf

        original, rate = sf.read(baseline_path, dtype="float32", always_2d=True)
        if rate != 48000 or original.shape != (manifest["samples"], 2):
            raise RuntimeError("Unexpected reference output WAV format")
        candidate = original.copy()
        start = starts[-1]
        alpha = torch.linspace(0, 1, OVERLAP, dtype=torch.float32).numpy()
        for channel in (0, 1):
            previous = np.load(args.work_dir / f"channel_{channel:02d}.chunk_00001.npy",
                               allow_pickle=False)
            old_tail = np.load(args.work_dir / f"channel_{channel:02d}.chunk_00002.npy",
                               allow_pickle=False)
            expected = old_tail.copy()
            expected[:OVERLAP] = (previous[-OVERLAP:] * (1 - alpha)
                                  + old_tail[:OVERLAP] * alpha)
            if np.max(np.abs(expected - original[start:, channel])) > 1e-5:
                raise RuntimeError("Saved chunk assembly does not match the reference WAV")
            replacement = new_tails[channel].copy()
            replacement[:OVERLAP] = (previous[-OVERLAP:] * (1 - alpha)
                                     + replacement[:OVERLAP] * alpha)
            candidate[start:, channel] = replacement
        output = args.output_dir / f"short_tail_{FRAMES / 100:.2f}s_stereo.wav"
        sr._write_pcm24(output, torch.from_numpy(candidate.T.copy()))
        report["candidate_wav"] = str(output)
        report["comparison"] = compare(candidate[start:], original[start:])
        report["status"] = "audio_ready_for_listening"
        save()
        print(json.dumps({"status": report["status"], "candidate_wav": str(output),
                          "reference_wav": str(baseline_path),
                          "tail_comparison": report["comparison"],
                          "report": str(report_path)}, indent=2), flush=True)
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        save()
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, choices=(128, 256), default=256)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--onnx-python", type=Path, required=True)
    parser.add_argument("--gpu-python", type=Path, required=True)
    parser.add_argument("--generator-source", type=Path, required=True)
    parser.add_argument("--audiosr-site-packages", type=Path, required=True)
    parser.add_argument("--min-free-gib", type=float, default=4.0)
    parser.add_argument("--min-running-free-gib", type=float, default=3.5)
    parser.add_argument("--stage-timeout-seconds", type=int, default=300)
    parser.add_argument("--ddim-timeout-seconds", type=int, default=900)
    parser.add_argument("--vocoder-timeout-seconds", type=int, default=600)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--confirm-job-stopped", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    global FRAMES, SHAPE
    FRAMES = args.frames
    SHAPE = (1, 16, FRAMES // 8, 32)
    if (args.min_free_gib < 3.5 or args.min_running_free_gib < 2.5
            or min(args.stage_timeout_seconds, args.ddim_timeout_seconds,
                   args.vocoder_timeout_seconds) < 60):
        parser.error("Invalid memory floor or stage timeout")
    run(args)


if __name__ == "__main__":
    main()
