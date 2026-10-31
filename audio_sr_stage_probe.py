"""Run one isolated stage of the OpenVINO AudioSR bridge and checkpoint tensors.

Each invocation performs exactly one stage. Artifacts are written atomically to
the selected work directory and can be reused by later stages.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import audio_sr_runner as sr


STAGES = ("prepare", "encode", "conditioner", "ddim", "decode", "vocoder", "postprocess")


def note(stage: str, started: float | None = None) -> None:
    if started is None:
        print(f"stage={stage}", flush=True)
    else:
        print(f"stage={stage} elapsed_seconds={time.perf_counter() - started:.3f}", flush=True)
    sr._memory_note(stage)


def save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)
    print(f"checkpoint={path}", flush=True)


def load_npz(path: Path, required: tuple[str, ...]) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Required stage checkpoint not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        missing = [key for key in required if key not in archive]
        if missing:
            raise ValueError(f"{path} missing fields: {', '.join(missing)}")
        result = {key: archive[key].copy() for key in required}
    for key, value in result.items():
        if not np.isfinite(value).all():
            raise ValueError(f"Checkpoint field {key!r} contains non-finite values")
    return result


def monitored_vocoder_infer(models: Path, device: str, threads: int,
                            value: np.ndarray, frames: int,
                            through_node: str | None,
                            profile_path: Path | None,
                            timeout_seconds: float,
                            heartbeat_seconds: float,
                            cancel_grace_seconds: float) -> np.ndarray:
    """Run one vocoder request with live heartbeats and a cancellation deadline."""
    phase = "read-model"
    phase_started = time.perf_counter()
    model_path = sr._model_paths(models)["vocoder"]
    print(f"stage=vocoder-{phase}-start path={model_path}", flush=True)
    try:
        core = sr.ov.Core()
        if profile_path is not None:
            cache_dir = profile_path.parent / "openvino_compiled_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            core.set_property({sr.ov.properties.cache_dir(): str(cache_dir)})
            print(f"stage=vocoder-cache-dir path={cache_dir}", flush=True)
        if not model_path.is_file():
            raise FileNotFoundError(f"Required AudioSR model is missing: {model_path}")
        model = core.read_model(model_path)
    except Exception as exc:
        print(f"stage=vocoder-{phase}-error type={type(exc).__name__} detail={exc}", flush=True)
        raise
    print(f"stage=vocoder-{phase}-complete elapsed_seconds={time.perf_counter() - phase_started:.3f}", flush=True)
    phase = "reshape"
    phase_started = time.perf_counter()
    try:
        if frames != 1024:
            model.reshape({model.input(0): [1, 256, frames]})
    except Exception as exc:
        print(f"stage=vocoder-{phase}-error type={type(exc).__name__} detail={exc}", flush=True)
        raise
    print(f"stage=vocoder-{phase}-complete shape={value.shape} elapsed_seconds={time.perf_counter() - phase_started:.3f}", flush=True)
    if through_node:
        phase = "select-prefix-output"
        phase_started = time.perf_counter()
        target = next(
            (node for node in model.get_ordered_ops()
             if node.get_friendly_name() == through_node),
            None,
        )
        if target is None:
            candidates = [
                node.get_friendly_name() for node in model.get_ordered_ops()
                if "resblocks.0" in node.get_friendly_name()
                and ("LeakyRelu" in node.get_friendly_name() or "Add" in node.get_friendly_name())
            ]
            raise ValueError(
                f"Vocoder node {through_node!r} not found. Early residual candidates: {candidates}"
            )
        model = sr.ov.Model(
            [target.output(0)], model.get_parameters(),
            f"vocoder_prefix_{target.get_friendly_name()}",
        )
        print(
            f"stage=vocoder-{phase}-complete node={through_node} "
            f"elapsed_seconds={time.perf_counter() - phase_started:.3f}", flush=True,
        )
    config = {}
    # Thread count and stream count are configured differently by device.
    # These settings are valid for CPU, but this GPU plugin rejects NUM_STREAMS=1.
    if device.upper().startswith("CPU"):
        config[sr.ov.properties.num_streams()] = 1
        config[sr.ov.properties.inference_num_threads()] = threads
    if profile_path is not None:
        config[sr.ov.properties.enable_profiling()] = True
    phase = "compile"
    phase_started = time.perf_counter()
    print(f"stage=vocoder-{phase}-start device={device} threads={threads} streams=1 profiling={profile_path is not None}", flush=True)
    try:
        compiled = core.compile_model(model, device, config)
    except Exception as exc:
        print(
            f"stage=vocoder-{phase}-error elapsed_seconds={time.perf_counter() - phase_started:.3f} "
            f"type={type(exc).__name__} detail={exc}", flush=True,
        )
        raise
    print(f"stage=vocoder-{phase}-complete elapsed_seconds={time.perf_counter() - phase_started:.3f}", flush=True)
    print("stage=vocoder-create-request-start", flush=True)
    request = compiled.create_infer_request()
    print("stage=vocoder-create-request-complete", flush=True)
    print(
        f"compiled vocoder: inputs={len(compiled.inputs)} outputs={len(compiled.outputs)} "
        f"profiling={profile_path is not None} shape={value.shape} "
        f"through_node={through_node or 'full-model'}", flush=True,
    )
    sr._memory_note("compiled-vocoder")
    started = time.perf_counter()
    process_cpu_started = time.process_time()
    print(f"stage=inference-start model=vocoder input_shape={value.shape} mode=async-monitored", flush=True)
    try:
        request.start_async({compiled.input(0): value})
        last_heartbeat = started
        while True:
            elapsed = time.perf_counter() - started
            remaining = timeout_seconds - elapsed
            if remaining <= 0:
                break
            wait_seconds = min(heartbeat_seconds, remaining)
            if request.wait_for(max(1, int(wait_seconds * 1000))):
                break
            now = time.perf_counter()
            if now - last_heartbeat >= heartbeat_seconds or now - started >= timeout_seconds:
                print(
                    f"heartbeat stage=vocoder-inference elapsed_seconds={now - started:.1f} "
                    f"process_cpu_seconds={time.process_time() - process_cpu_started:.1f} "
                    f"deadline_seconds={timeout_seconds:.1f}", flush=True,
                )
                sr._memory_note("vocoder-inference-heartbeat")
                last_heartbeat = now
        elapsed = time.perf_counter() - started
        if elapsed >= timeout_seconds and not request.wait_for(1):
            print(
                f"stage=vocoder-timeout elapsed_seconds={elapsed:.1f} "
                f"action=cancel grace_seconds={cancel_grace_seconds:.1f}", flush=True,
            )
            try:
                request.cancel()
            except Exception as cancel_error:
                print(f"warning=vocoder-cancel-failed detail={cancel_error!r}", flush=True)
            if not request.wait_for(max(1, int(cancel_grace_seconds * 1000))):
                print(
                    f"stage=vocoder-cancel-timeout hard_exit_code=124 "
                    f"elapsed_seconds={time.perf_counter() - started:.1f}",
                    flush=True,
                )
                # This isolated diagnostic process owns the in-flight request.
                # If the plugin ignores cancellation, terminate the probe rather
                # than let a synchronous backend keep the user's shell occupied.
                os._exit(124)
            raise TimeoutError(f"Vocoder inference exceeded {timeout_seconds:.1f}s; cancellation completed")
    except Exception as exc:
        print(
            f"stage=vocoder-inference-error elapsed_seconds={time.perf_counter() - started:.1f} "
            f"type={type(exc).__name__} detail={exc}", flush=True,
        )
        raise
    elapsed = time.perf_counter() - started
    print("stage=vocoder-output-read-start", flush=True)
    result = np.asarray(request.get_output_tensor(0).data).copy()
    print(f"stage=vocoder-output-read-complete shape={result.shape}", flush=True)
    print(
        f"timing=inference-complete model=vocoder elapsed_seconds={elapsed:.3f} "
        f"output_shape={result.shape}", flush=True,
    )

    if profile_path is not None:
        print("stage=vocoder-profile-read-start", flush=True)
        items = request.get_profiling_info()
        print(f"stage=vocoder-profile-read-complete nodes={len(items)}", flush=True)
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        fields = ("node_name", "node_type", "exec_type", "status", "real_time", "cpu_time")
        temporary = profile_path.with_name(profile_path.name + ".tmp")
        try:
            with temporary.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for item in items:
                    writer.writerow({
                        "node_name": item.node_name,
                        "node_type": item.node_type,
                        "exec_type": item.exec_type,
                        "status": str(item.status),
                        "real_time": str(item.real_time),
                        "cpu_time": str(item.cpu_time),
                    })
            os.replace(temporary, profile_path)
        except Exception as exc:
            print(f"stage=vocoder-profile-write-error type={type(exc).__name__} detail={exc}", flush=True)
            raise
        print(f"profile={profile_path} nodes={len(items)}", flush=True)
        for item in sorted(items, key=lambda info: info.real_time, reverse=True)[:15]:
            print(
                f"profile-node name={item.node_name} type={item.node_type} "
                f"exec={item.exec_type} real_time={item.real_time} cpu_time={item.cpu_time}",
                flush=True,
            )
    sr._memory_note("after-profiled-vocoder-inference")
    return result


def run_ddim_timed(model, condition: torch.Tensor, steps: int, guidance: float,
                   generator: torch.Generator) -> torch.Tensor:
    """Same sampler as the runner, with timing around each OpenVINO call."""
    times, alpha_t, alpha_prev, sigmas = sr._ddim_schedule(steps)
    sample = torch.randn((1, 16, 128, 32), generator=generator, dtype=torch.float32)
    uncond = torch.full_like(condition, -11.4981) if guidance != 1.0 else None
    for i in range(times.numel() - 1, -1, -1):
        timestep = int(times[i])
        started = time.perf_counter()
        print(f"inference-start model=ddpm branch=conditional step={times.numel() - i}/{times.numel()} t={timestep}", flush=True)
        v_cond = sr._infer_ddpm(model, sample, timestep, condition)
        print(f"timing=inference-complete model=ddpm branch=conditional elapsed_seconds={time.perf_counter() - started:.3f}", flush=True)
        if uncond is not None:
            started = time.perf_counter()
            print(f"inference-start model=ddpm branch=unconditional step={times.numel() - i}/{times.numel()} t={timestep}", flush=True)
            v_uncond = sr._infer_ddpm(model, sample, timestep, uncond)
            print(f"timing=inference-complete model=ddpm branch=unconditional elapsed_seconds={time.perf_counter() - started:.3f}", flush=True)
            v = v_uncond + guidance * (v_cond - v_uncond)
        else:
            v = v_cond
        at, ap, sigma = alpha_t[i], alpha_prev[i], sigmas[i]
        eps = at.sqrt() * v + (1 - at).sqrt() * sample
        pred_x0 = at.sqrt() * sample - (1 - at).sqrt() * v
        direction = torch.sqrt(torch.clamp(1 - ap - sigma.square(), min=0)) * eps
        noise = torch.randn(sample.shape, generator=generator, dtype=sample.dtype)
        sample = ap.sqrt() * pred_x0 + direction + sigma * noise
        print(f"DDIM {times.numel() - i}/{times.numel()} (t={timestep})", flush=True)
    return sample


def run(args) -> None:
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    models = sr.LazyModelSet(args.models, args.device, args.threads)

    def get_model(name: str):
        started = time.perf_counter()
        model = models.get(name)
        print(f"timing=model-ready name={name} elapsed_seconds={time.perf_counter() - started:.3f}", flush=True)
        return model

    def infer_one(name: str, value: np.ndarray) -> np.ndarray:
        model = get_model(name)
        started = time.perf_counter()
        print(f"stage=inference-start model={name} input_shape={value.shape}", flush=True)
        result = sr._infer_one(model, value)
        print(
            f"timing=inference-complete model={name} elapsed_seconds={time.perf_counter() - started:.3f} "
            f"output_shape={result.shape}", flush=True,
        )
        models.release(name)
        return result

    if args.stage == "prepare":
        if args.input is None:
            raise ValueError("--input is required for the prepare stage")
        started = time.perf_counter()
        note("prepare-start")
        wav = sr.load_audio(args.input)
        original_length = min(wav.numel(), sr.CHUNK_SAMPLES)
        wav = wav[:original_length].float()
        wav = wav - wav.mean()
        wav = wav / (wav.abs().max() + 1e-8) * 0.5
        if wav.numel() < sr.CHUNK_SAMPLES:
            wav = torch.nn.functional.pad(wav, (0, sr.CHUNK_SAMPLES - wav.numel()))
        mel_basis = sr.load_mel_basis(args.models)
        log_mel, stft = sr._features(wav, mel_basis)
        if tuple(log_mel.shape) != (1024, 256):
            raise RuntimeError(f"Unexpected log-mel shape: {tuple(log_mel.shape)}")
        cutoff_bin = sr._spectral_cutoff(stft.transpose(0, 1))
        cutoff_hz = cutoff_bin / 1024.0 * 24_000.0
        if cutoff_hz < 1_000:
            cutoff_hz = 24_000.0
        lowpass_wave = sr._lowpass_for_condition(wav, cutoff_hz)
        lowpass_mel, _ = sr._features(lowpass_wave, mel_basis)
        save_npz(
            work / "prepared.npz",
            log_mel=log_mel.numpy(),
            lowpass_mel=lowpass_mel.numpy(),
            lowpass_wave=lowpass_wave.numpy(),
            original_length=np.asarray([original_length], dtype=np.int64),
            cutoff_hz=np.asarray([cutoff_hz], dtype=np.float32),
        )
        print(f"samples={original_length} cutoff_hz={cutoff_hz:.1f} log_mel={tuple(log_mel.shape)}", flush=True)
        note("prepare-complete", started)

    elif args.stage == "encode":
        started = time.perf_counter()
        note("encode-start")
        data = load_npz(work / "prepared.npz", ("log_mel",))
        log_mel = data["log_mel"]
        if log_mel.shape != (1024, 256):
            raise ValueError(f"Expected log_mel shape (1024, 256); got {log_mel.shape}")
        x = log_mel[None, None].astype(np.float32, copy=False)
        h = infer_one("encoder", x)
        print(f"encoder_output={h.shape}", flush=True)
        moments = infer_one("quant_conv", h)
        if moments.ndim != 4 or moments.shape[1] % 2:
            raise RuntimeError(f"Unexpected quant_conv moments shape: {moments.shape}")
        mean, logvar = np.split(moments, 2, axis=1)
        logvar = np.clip(logvar, -30.0, 20.0)
        gen = torch.Generator(device="cpu").manual_seed(args.seed)
        mean_t = torch.from_numpy(mean.copy())
        logvar_t = torch.from_numpy(logvar.copy())
        latent = mean_t + torch.exp(0.5 * logvar_t) * torch.randn(
            mean.shape, generator=gen, dtype=torch.float32
        )
        latent = (latent * sr.LATENT_SCALE).contiguous()
        save_npz(
            work / "encoded.npz",
            latent=latent.numpy(),
            moments=moments,
            generator_state=gen.get_state().numpy(),
        )
        print(f"latent={tuple(latent.shape)}", flush=True)
        note("encode-complete", started)

    elif args.stage == "conditioner":
        started = time.perf_counter()
        note("conditioner-start")
        data = load_npz(work / "prepared.npz", ("lowpass_mel",))
        if data["lowpass_mel"].shape != (1024, 256):
            raise ValueError(f"Unexpected lowpass_mel shape: {data['lowpass_mel'].shape}")
        output = infer_one(
            "conditioner", data["lowpass_mel"][None].astype(np.float32, copy=False)
        )
        if output.shape != (1, 16, 128, 32):
            raise RuntimeError(f"Unexpected conditioner output shape: {output.shape}")
        save_npz(work / "condition.npz", condition=output)
        print(f"condition={output.shape}", flush=True)
        note("conditioner-complete", started)

    elif args.stage == "ddim":
        started = time.perf_counter()
        note(f"ddim-start steps={args.steps} guidance={args.guidance} seed={args.seed}")
        data = load_npz(work / "condition.npz", ("condition",))
        condition = torch.from_numpy(data["condition"].copy()).float()
        if tuple(condition.shape) != (1, 16, 128, 32):
            raise ValueError(f"Unexpected condition shape: {tuple(condition.shape)}")
        # The production runner reuses the generator after sampling the VAE
        # latent. Restore that exact RNG state so isolated DDIM matches it.
        encoded = load_npz(work / "encoded.npz", ("generator_state",))
        generator = torch.Generator(device="cpu")
        generator.set_state(torch.from_numpy(encoded["generator_state"].copy()).to(torch.uint8))
        ddpm = get_model("ddpm")
        samples = run_ddim_timed(ddpm, condition, args.steps, args.guidance, generator)
        models.release("ddpm")
        save_npz(work / "ddim.npz", samples=samples.numpy())
        print(f"samples={tuple(samples.shape)}", flush=True)
        note("ddim-complete", started)

    elif args.stage == "decode":
        started = time.perf_counter()
        note("decode-start")
        data = load_npz(work / "ddim.npz", ("samples",))
        samples = torch.from_numpy(data["samples"].copy()).float()
        if tuple(samples.shape) != (1, 16, 128, 32):
            raise ValueError(f"Unexpected DDIM latent shape: {tuple(samples.shape)}")
        decoder_input = (samples / sr.LATENT_SCALE).numpy().astype(np.float32, copy=False)
        latent = infer_one("post_quant_conv", decoder_input)
        decoded = infer_one("decoder", latent)
        if decoded.ndim == 4 and decoded.shape[1] == 1:
            decoded = decoded[:, 0]
        if decoded.shape != (1, 1024, 256):
            raise RuntimeError(f"Unexpected decoder output shape: {decoded.shape}")
        save_npz(work / "decoded.npz", decoded=decoded)
        print(f"decoded={decoded.shape}", flush=True)
        note("decode-complete", started)

    elif args.stage == "vocoder":
        started = time.perf_counter()
        note("vocoder-start")
        decoded_data = load_npz(work / "decoded.npz", ("decoded",))
        prep = load_npz(work / "prepared.npz", ("lowpass_mel", "lowpass_wave"))
        decoded = torch.from_numpy(decoded_data["decoded"].copy()).float()
        lowpass_mel = torch.from_numpy(prep["lowpass_mel"].copy()).float()
        if tuple(decoded.shape) != (1, 1024, 256) or tuple(lowpass_mel.shape) != (1024, 256):
            raise ValueError(f"Invalid decoded/lowpass-mel shapes: {tuple(decoded.shape)}, {tuple(lowpass_mel.shape)}")
        frames = args.vocoder_frames
        if frames not in (128, 256, 512, 1024):
            raise ValueError("--vocoder-frames must be one of 128, 256, 512, or 1024")
        # Audacity's five-second model configuration reshapes the vocoder to
        # (1, 256, 512). This probe uses the first matching feature window to
        # measure that fixed shape; it is a diagnostic, not a rendered chunk.
        decoded = decoded[:, :frames, :]
        lowpass_mel = lowpass_mel[:frames, :]
        mel_energy = torch.exp(lowpass_mel).sum(dim=0).cumsum(dim=0)
        total = float(mel_energy[-1])
        cutoff_mel = 256
        if math.isfinite(total) and total > 1e-12:
            threshold = total * 0.985
            for i in range(1, mel_energy.numel() + 1):
                if float(mel_energy[-i]) < threshold:
                    cutoff_mel = max(0, mel_energy.numel() - i)
                    break
        decoded[:, :, :cutoff_mel] = lowpass_mel[None, :, :cutoff_mel]
        vocoder_input = np.ascontiguousarray(
            decoded.permute(0, 2, 1).contiguous().numpy(), dtype=np.float32
        )
        print(f"vocoder_input={vocoder_input.shape} lowband_cutoff_mel={cutoff_mel}", flush=True)
        sr._memory_note("before-vocoder-inference")
        profile_path = (
            work / (
                f"vocoder_profile_{frames}frames_"
                f"{args.vocoder_through_node.replace('/', '_').replace(':', '_')}.csv"
                if args.vocoder_through_node else f"vocoder_profile_{frames}frames.csv"
            )
            if args.profile_vocoder else None
        )
        waveform = monitored_vocoder_infer(
            args.models, args.device, args.threads, vocoder_input, frames,
            args.vocoder_through_node, profile_path, args.vocoder_timeout_seconds,
            args.heartbeat_seconds, args.cancel_grace_seconds,
        )
        sr._memory_note("after-vocoder-inference")
        if args.vocoder_through_node:
            print(
                f"vocoder_prefix_output node={args.vocoder_through_node} "
                f"shape={waveform.shape} (not a rendered waveform)", flush=True,
            )
        else:
            save_npz(work / "vocoder.npz", waveform=waveform)
            print(f"vocoder_output={waveform.shape}", flush=True)
        note("vocoder-complete", started)

    elif args.stage == "postprocess":
        started = time.perf_counter()
        note("postprocess-start")
        vocoder_data = load_npz(work / "vocoder.npz", ("waveform",))
        prep = load_npz(work / "prepared.npz", ("lowpass_wave", "original_length"))
        waveform = torch.from_numpy(vocoder_data["waveform"].copy()).float()
        lowpass_wave = torch.from_numpy(prep["lowpass_wave"].copy()).float()
        restored = sr._postprocess_vocoder(waveform, lowpass_wave)
        length = int(prep["original_length"][0])
        output = args.output or (work / "stage_probe_output.wav")
        sr._write_pcm24(output, restored[:length])
        print(f"output={output} samples={min(length, restored.numel())}", flush=True)
        note("postprocess-complete", started)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, help="Required only for prepare")
    parser.add_argument("--output", type=Path, help="Optional WAV output path for postprocess")
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--guidance", type=float, default=3.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--vocoder-frames", type=int, choices=(128, 256, 512, 1024), default=1024,
        help="Vocoder frame count; 128/256 are short diagnostics, 512 matches Audacity's 5.12-second shape",
    )
    parser.add_argument(
        "--profile-vocoder", action="store_true",
        help="Enable OpenVINO per-node profiling for the vocoder inference",
    )
    parser.add_argument(
        "--vocoder-through-node", type=str,
        help="Diagnostic only: run the graph prefix through this exact OpenVINO node name",
    )
    parser.add_argument(
        "--vocoder-timeout-seconds", type=float, default=300,
        help="Cancel a vocoder inference that exceeds this duration (default: 300)",
    )
    parser.add_argument(
        "--heartbeat-seconds", type=float, default=15,
        help="Print inference CPU/memory progress this often (default: 15)",
    )
    parser.add_argument(
        "--cancel-grace-seconds", type=float, default=10,
        help="Wait this long for OpenVINO to honor cancellation (default: 10)",
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    if args.stage == "ddim" and not 1 <= args.steps <= 100:
        parser.error("--steps must be between 1 and 100")
    if args.vocoder_timeout_seconds <= 0 or args.heartbeat_seconds <= 0 or args.cancel_grace_seconds < 0:
        parser.error("vocoder timeout and heartbeat must be positive; cancel grace cannot be negative")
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
    run(args)


if __name__ == "__main__":
    main()
