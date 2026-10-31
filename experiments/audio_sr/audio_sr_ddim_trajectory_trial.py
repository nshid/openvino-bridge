"""Isolated 5.12-second, 50-step AudioSR CPU/DirectML trajectory comparison.

Run via run_ddim_trajectory_trial.ps1. This does not edit the Audacity effect.
Each DDIM step is an atomic checkpoint, so rerunning the same trial directory
resumes after a process failure. CPU and GPU phases run separately to measure
uncontended accuracy and speed; this is not a parallel-throughput benchmark.
"""

from __future__ import annotations
import experiment_paths

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

from audio_sr_ddpm_directml_probe import _free_ram_gib, _verify_assets


FRAMES = 512
VOCODER_INPUT_FRAMES = 1024
LATENT_SHAPE = (1, 16, 64, 32)
STEPS = 50
GUIDANCE = np.float32(3.5)
TILE_STARTS = (0, 128, 256, 384)


def _atomic_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".pending")
    with pending.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
    os.replace(pending, path)


def _atomic_npz(path: Path, **values) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".pending")
    with pending.open("wb") as stream:
        np.savez_compressed(stream, **values)
    os.replace(pending, path)


def _atomic_json(path: Path, value: dict) -> None:
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(pending, path)


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_latent(value: np.ndarray, path: Path) -> np.ndarray:
    if value.shape != LATENT_SHAPE or value.dtype != np.float32 or not np.isfinite(value).all():
        raise RuntimeError(f"Invalid latent checkpoint/output: {path} {value.shape} {value.dtype}")
    return value


def _compare(actual: np.ndarray, expected: np.ndarray) -> dict:
    a, b = actual.astype(np.float64), expected.astype(np.float64)
    delta = a - b
    rmse = float(np.sqrt(np.mean(delta * delta)))
    rms = float(np.sqrt(np.mean(b * b)))
    correlation = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    return {"relative_rmse": rmse / max(rms, 1e-12),
            "max_abs_difference": float(np.max(np.abs(delta))),
            "correlation": correlation}


def _fixture_path(args) -> Path:
    return args.work_dir / "fixture.npz"


def _prepare(args) -> None:
    import openvino as ov
    import torch
    from audio_sr_runner import (
        HOP, SAMPLE_RATE, _ddim_schedule, _features, _lowpass_for_condition,
        _spectral_cutoff, load_audio, load_mel_basis,
    )

    args.work_dir.mkdir(parents=True, exist_ok=True)
    fixture = _fixture_path(args)
    if fixture.exists():
        report = json.loads((args.work_dir / "fixture.json").read_text(encoding="utf-8"))
        if report["source_sha256"] != _hash(args.source) or report["fixture_sha256"] != _hash(fixture):
            raise RuntimeError("Existing fixture does not match source/checksum; use a fresh trial directory")
        print(f"stage=prepare-resume fixture={fixture}", flush=True)
        return
    if any(item.name != "prepare.log" for item in args.work_dir.iterdir()):
        raise RuntimeError("A new trial directory must be empty")
    source = load_audio(args.source)
    if source.ndim != 1 or source.numel() < FRAMES * HOP:
        raise RuntimeError("Need at least 5.12 seconds of mono-compatible 48 kHz audio")
    original = source[:FRAMES * HOP].clone()
    wav = original - original.mean()
    wav = wav / (wav.abs().max() + 1e-8) * 0.5
    mel_basis = load_mel_basis(args.models)
    log_mel, stft = _features(wav, mel_basis)
    if log_mel.shape != (FRAMES, 256):
        raise RuntimeError(f"Unexpected front-end mel shape: {tuple(log_mel.shape)}")
    cutoff_bin = _spectral_cutoff(stft.transpose(0, 1))
    cutoff_hz = cutoff_bin / 1024.0 * 24_000.0
    if cutoff_hz < 1_000:
        cutoff_hz = 24_000.0
    lowpass = _lowpass_for_condition(wav, cutoff_hz)
    lowpass_mel, _ = _features(lowpass, mel_basis)
    path = args.models / "vae_feature_extract.xml"
    core = ov.Core()
    model = core.read_model(str(path))
    model.reshape({model.input(0): [1, FRAMES, 256]})
    compiled = core.compile_model(model, "CPU", {
        ov.properties.inference_num_threads(): 1, ov.properties.num_streams(): 1})
    cond = np.asarray(compiled({compiled.input(0):
        np.ascontiguousarray(lowpass_mel.numpy()[None], dtype=np.float32)})[compiled.output(0)]).copy()
    _validate_latent(cond, path)
    times, at, ap, sigmas = _ddim_schedule(STEPS)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    start = torch.randn(LATENT_SHAPE, generator=generator, dtype=torch.float32).numpy()
    noises = np.stack([torch.randn(LATENT_SHAPE, generator=generator,
                                   dtype=torch.float32).numpy() for _ in range(STEPS)])
    _atomic_npz(fixture, cond=cond, start=start, noises=noises,
                times=times.numpy(), alpha_t=at.numpy(), alpha_prev=ap.numpy(),
                sigmas=sigmas.numpy(), lowpass_mel=lowpass_mel.numpy(),
                lowpass_wave=lowpass.numpy(), original=original.numpy())
    _atomic_json(args.work_dir / "fixture.json", {
        "source": str(args.source.resolve()), "source_sha256": _hash(args.source),
        "fixture_sha256": _hash(fixture), "frames": FRAMES, "steps": STEPS,
        "guidance": float(GUIDANCE), "seed": args.seed, "cutoff_hz": cutoff_hz,
        "note": "Same deterministic starting latent and per-step noise; sampler RNG stream is independent of production VAE encoding."})
    print(f"stage=prepare-complete fixture={fixture} cutoff_hz={cutoff_hz:.0f}", flush=True)


def _step(sample: np.ndarray, v_cond: np.ndarray, v_uncond: np.ndarray,
          at: np.float32, ap: np.float32, sigma: np.float32,
          noise: np.ndarray) -> np.ndarray:
    # Identical float32 sampler arithmetic in both environments. The DDPM
    # outputs are the only intended difference between these two trajectories.
    v = v_uncond + GUIDANCE * (v_cond - v_uncond)
    sqrt_at = np.sqrt(at)
    sqrt_one_at = np.sqrt(np.float32(1) - at)
    eps = sqrt_at * v + sqrt_one_at * sample
    pred_x0 = sqrt_at * sample - sqrt_one_at * v
    direction = np.sqrt(np.maximum(np.float32(1) - ap - sigma * sigma,
                                   np.float32(0))) * eps
    result = np.sqrt(ap) * pred_x0 + direction + sigma * noise
    return np.ascontiguousarray(result, dtype=np.float32)


def _trajectory(args, backend: str) -> None:
    report_path = args.work_dir / f"{backend}_trajectory.json"
    completed_path = args.work_dir / backend / "step_050.npy"
    if report_path.is_file() and completed_path.is_file():
        prior = json.loads(report_path.read_text(encoding="utf-8"))
        if backend == "gpu" and prior.get("precision", "fp16") != args.precision:
            raise RuntimeError("Existing GPU trajectory uses a different model precision")
        if backend == "gpu" and prior.get("model_dir", str(args.model_dir.resolve())) != str(args.model_dir.resolve()):
            raise RuntimeError("Existing GPU trajectory uses a different model directory")
        if prior.get("fixture_sha256", _hash(_fixture_path(args))) != _hash(_fixture_path(args)):
            raise RuntimeError("Existing trajectory uses a different fixture")
        if (prior.get("status") == "complete" and prior.get("backend") == backend
                and prior.get("final_sha256") == _hash(completed_path)
                and len(list((args.work_dir / backend).glob("step_*.npy"))) == STEPS):
            print(f"stage={backend}-already-complete report={report_path}", flush=True)
            return
    with np.load(_fixture_path(args), allow_pickle=False) as fixture:
        cond, start, noises = (fixture[name].copy() for name in ("cond", "start", "noises"))
        times, at, ap, sigmas = (fixture[name].copy() for name in
                                 ("times", "alpha_t", "alpha_prev", "sigmas"))
    _validate_latent(cond, _fixture_path(args))
    _validate_latent(start, _fixture_path(args))
    if noises.shape != (STEPS, *LATENT_SHAPE) or not np.isfinite(noises).all():
        raise RuntimeError("Invalid saved DDIM noise sequence")
    step_dir = args.work_dir / backend
    step_dir.mkdir(exist_ok=True)
    if backend == "gpu" and not report_path.is_file() and any(step_dir.glob("step_*.npy")):
        raise RuntimeError("Unidentified GPU checkpoints found without a trajectory report")
    reference_dir = args.work_dir / "cpu"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("backend") != backend:
            raise RuntimeError(f"Wrong trajectory report backend: {report_path}")
        if report.get("fixture_sha256", _hash(_fixture_path(args))) != _hash(_fixture_path(args)):
            raise RuntimeError("Existing trajectory uses a different fixture")
        if backend == "gpu" and report.get("precision", "fp16") != args.precision:
            raise RuntimeError("Existing GPU trajectory uses a different model precision")
        report["status"] = "running"
    else:
        report = {"status": "running", "backend": backend, "steps": [],
                  "note": "Independent sequential trajectory; no simultaneous CPU/GPU work."}
    report["fixture_sha256"] = _hash(_fixture_path(args))
    if backend == "gpu":
        report["precision"] = args.precision
        resolved_model = str(args.model_dir.resolve())
        if report.get("model_dir", resolved_model) != resolved_model:
            raise RuntimeError("Existing GPU trajectory uses a different model directory")
        report["model_dir"] = resolved_model
    prior_rows = {int(row["step"]) for row in report["steps"]}
    if backend == "cpu":
        import openvino as ov
        from patch_audiosr_groupnorm import replace_groupnorm
        core = ov.Core()
        model = core.read_model(str(args.models / "basic" / "ddpm.xml"))
        model.reshape({model.input("x_noisy"): list(LATENT_SHAPE),
                       model.input("t"): [1], model.input("cond"): list(LATENT_SHAPE)})
        lowered = replace_groupnorm(model)
        model.validate_nodes_and_infer_types()
        compiled = core.compile_model(model, "CPU", {
            ov.properties.inference_num_threads(): 1, ov.properties.num_streams(): 1})
        report["lowered_groupnorm_count"] = len(lowered)
        def infer(x, t, c):
            return np.asarray(compiled({"x_noisy": x, "t": t, "cond": c})[
                compiled.output(0)]).copy()
    else:
        import onnxruntime as ort
        if args.precision == "fp32":
            from audio_sr_fp32_ddpm_probe import verify as verify_fp32
            scale = np.float32(verify_fp32(args.model_dir)["scale_factor"])
        else:
            scale = np.float32(_verify_assets(args.model_dir)["scale_factor"])
        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("DirectML provider unavailable")
        options = ort.SessionOptions()
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.intra_op_num_threads = 1
        options.enable_profiling = True
        options.profile_file_prefix = str(args.work_dir / "dml_trajectory_profile")
        session = ort.InferenceSession(str(args.model_dir / "ddpm.onnx"),
                                       sess_options=options,
                                       providers=[("DmlExecutionProvider", {"device_id": "0"})])
        session.disable_fallback()
        if [item.name for item in session.get_inputs()] != ["x", "timesteps"]:
            raise RuntimeError("Unexpected DirectML model input signature")
        def infer(x, t, c):
            combined = np.ascontiguousarray(np.concatenate((x, c * scale), axis=1))
            return np.asarray(session.run(None, {"x": combined, "timesteps": t})[0]).copy()
    sample = start
    uncond = np.full_like(cond, np.float32(-11.4981))
    started = time.perf_counter()
    for index in range(STEPS):
        path = step_dir / f"step_{index + 1:03d}.npy"
        if path.is_file():
            sample = _validate_latent(np.load(path, allow_pickle=False), path)
            if index + 1 not in prior_rows:
                row = {"step": index + 1, "timestep": int(times[STEPS - index - 1]),
                       "seconds": None, "recovered_checkpoint": True}
                if backend == "gpu":
                    reference_path = reference_dir / path.name
                    row.update(_compare(sample, _validate_latent(
                        np.load(reference_path, allow_pickle=False), reference_path)))
                report["steps"].append(row)
                _atomic_json(report_path, report)
            print(f"stage={backend}-resume step={index + 1}/{STEPS}", flush=True)
            continue
        if _free_ram_gib() < args.min_free_gib:
            raise RuntimeError(f"Free RAM below {args.min_free_gib:.1f} GiB before step {index + 1}; checkpoints kept")
        i = STEPS - index - 1
        t = np.asarray([times[i]], dtype=np.int64)
        begun = time.perf_counter()
        v_cond = _validate_latent(infer(sample, t, cond), path)
        v_uncond = _validate_latent(infer(sample, t, uncond), path)
        sample = _validate_latent(_step(sample, v_cond, v_uncond,
                                        at[i], ap[i], sigmas[i], noises[index]), path)
        _atomic_npy(path, sample)
        row = {"step": index + 1, "timestep": int(t[0]),
               "seconds": round(time.perf_counter() - begun, 3)}
        if backend == "gpu":
            reference_path = reference_dir / path.name
            if not reference_path.is_file():
                raise RuntimeError(f"Missing CPU reference: {reference_path}")
            row.update(_compare(sample, _validate_latent(
                np.load(reference_path, allow_pickle=False), reference_path)))
        report["steps"].append(row)
        _atomic_json(report_path, report)
        print(f"stage={backend}-step step={index + 1}/{STEPS} t={t[0]} "
              f"seconds={row['seconds']:.2f} free_ram_gib={_free_ram_gib():.2f}", flush=True)
    report["status"] = "complete"
    report["elapsed_session_seconds"] = round(time.perf_counter() - started, 3)
    report["final_sha256"] = _hash(step_dir / "step_050.npy")
    if backend == "gpu":
        profile = Path(session.end_profiling())
        events = json.loads(profile.read_text(encoding="utf-8"))
        providers = {}
        for event in events:
            if event.get("cat") == "Node":
                name = event.get("args", {}).get("provider", "unknown")
                providers[name] = providers.get(name, 0) + 1
        report["node_provider_counts"] = providers
        report["profile"] = str(profile)
        if providers.get("DmlExecutionProvider", 0) == 0:
            report["status"] = "no_gpu_nodes"
    _atomic_json(report_path, report)
    if report["status"] != "complete":
        raise RuntimeError(f"GPU did not execute DirectML nodes; see {report_path}")
    print(f"stage={backend}-complete report={report_path}", flush=True)


def _decode(args) -> None:
    import openvino as ov
    from audio_sr_runner import LATENT_SCALE
    with np.load(_fixture_path(args), allow_pickle=False) as fixture:
        lowpass_mel = fixture["lowpass_mel"].copy()
    if lowpass_mel.shape != (FRAMES, 256):
        raise RuntimeError("Invalid lowpass mel fixture")
    core = ov.Core()
    for backend in ("cpu", "gpu"):
        vocoder_dir = args.work_dir / backend / "vocoder_input"
        decoded_path = vocoder_dir / "decoded.npz"
        prepared_path = vocoder_dir / "prepared.npz"
        if decoded_path.is_file() and prepared_path.is_file():
            print(f"stage=decode-resume backend={backend}", flush=True)
            continue
        sample_path = args.work_dir / backend / "step_050.npy"
        sample = _validate_latent(np.load(sample_path, allow_pickle=False), sample_path)
        value = np.ascontiguousarray(sample / np.float32(LATENT_SCALE))
        for name in ("post_quant_conv", "audiosr_decoder"):
            model = core.read_model(str(args.models / f"{name}.xml"))
            model.reshape({model.input(0): list(value.shape)})
            compiled = core.compile_model(model, "CPU", {
                ov.properties.inference_num_threads(): 1, ov.properties.num_streams(): 1})
            value = np.asarray(compiled({compiled.input(0): value})[compiled.output(0)]).copy()
            print(f"stage=decode backend={backend} model={name} output_shape={value.shape}", flush=True)
            del compiled, model
        if value.ndim == 4 and value.shape[1] == 1:
            value = value[:, 0]
        if value.shape != (1, FRAMES, 256) or not np.isfinite(value).all():
            raise RuntimeError(f"Invalid {backend} decoded mel: {value.shape}")
        vocoder_dir.mkdir(parents=True, exist_ok=True)
        # The tile vocoder expects 1024 frames and uses context beyond the
        # requested 512. Repeat the edge frame; only 0..512 is retained.
        decoded_padded = np.pad(value, ((0, 0), (0, VOCODER_INPUT_FRAMES - FRAMES), (0, 0)), mode="edge")
        lowpass_padded = np.pad(lowpass_mel, ((0, VOCODER_INPUT_FRAMES - FRAMES), (0, 0)), mode="edge")
        _atomic_npz(decoded_path, decoded=decoded_padded.astype(np.float32))
        _atomic_npz(prepared_path, lowpass_mel=lowpass_padded.astype(np.float32))
        print(f"stage=decode-complete backend={backend}", flush=True)


def _audio(args) -> None:
    import torch
    from audio_sr_runner import HOP, SAMPLE_RATE, _postprocess_vocoder, _write_pcm24, read_pcm_wav

    with np.load(_fixture_path(args), allow_pickle=False) as fixture:
        lowpass_wave = torch.from_numpy(fixture["lowpass_wave"].copy())
    output = {}
    for backend in ("cpu", "gpu"):
        path = args.work_dir / f"{backend}_50step_5p12s.wav"
        if path.is_file():
            audio, rate = read_pcm_wav(path)
            if rate != SAMPLE_RATE or audio.numel() != FRAMES * HOP:
                raise RuntimeError(f"Invalid existing output WAV: {path}")
            output[backend] = audio.numpy()
            print(f"stage=audio-resume backend={backend}", flush=True)
            continue
        tiles = []
        for start in TILE_STARTS:
            tile = args.work_dir / backend / "tiles" / f"vocoder_tile_{start // 128:03d}.npz"
            with np.load(tile, allow_pickle=False) as packed:
                data = packed["waveform"].copy()
            if data.shape != (1, 1, 128 * HOP) or not np.isfinite(data).all():
                raise RuntimeError(f"Invalid vocoder tile: {tile}")
            tiles.append(data.reshape(-1))
        raw = np.concatenate(tiles)
        result = _postprocess_vocoder(torch.from_numpy(raw), lowpass_wave).numpy()
        if result.shape != (FRAMES * HOP,) or not np.isfinite(result).all():
            raise RuntimeError(f"Invalid final {backend} waveform")
        _write_pcm24(path, torch.from_numpy(result), SAMPLE_RATE)
        output[backend] = result
        print(f"stage=audio-complete backend={backend} path={path}", flush=True)
    final_cpu = np.load(args.work_dir / "cpu" / "step_050.npy", allow_pickle=False)
    final_gpu = np.load(args.work_dir / "gpu" / "step_050.npy", allow_pickle=False)
    cpu_steps = sorted((args.work_dir / "cpu").glob("step_*.npy"))
    gpu_steps = sorted((args.work_dir / "gpu").glob("step_*.npy"))
    if len(cpu_steps) != STEPS or len(gpu_steps) != STEPS:
        raise RuntimeError("Incomplete trajectory checkpoints")
    report = {"status": "completed_comparison", "steps": STEPS,
              "latent_final": _compare(final_gpu, final_cpu),
              "waveform": _compare(output["gpu"], output["cpu"]),
              "cpu_audio": str(args.work_dir / "cpu_50step_5p12s.wav"),
              "gpu_audio": str(args.work_dir / "gpu_50step_5p12s.wav"),
              "caveat": "Compare by listening; waveform similarity alone is not a quality guarantee. This trial does not measure parallel CPU+GPU throughput."}
    cpu_report = json.loads((args.work_dir / "cpu_trajectory.json").read_text(encoding="utf-8"))
    gpu_report = json.loads((args.work_dir / "gpu_trajectory.json").read_text(encoding="utf-8"))
    for backend, stage_report in (("cpu", cpu_report), ("gpu", gpu_report)):
        samples = [row["seconds"] for row in stage_report["steps"] if row["seconds"] is not None]
        report[f"{backend}_timing"] = {
            "measured_steps": len(samples), "measured_step_seconds": round(sum(samples), 3),
            "median_step_seconds": round(statistics.median(samples), 3) if samples else None}
    report["max_intermediate_latent_relative_rmse"] = max(
        row["relative_rmse"] for row in gpu_report["steps"])
    report["node_provider_counts"] = gpu_report.get("node_provider_counts", {})
    cpu_median = report["cpu_timing"]["median_step_seconds"]
    gpu_median = report["gpu_timing"]["median_step_seconds"]
    report["uncontended_median_step_cpu_to_gpu_ratio"] = (
        round(cpu_median / gpu_median, 3) if cpu_median and gpu_median else None)
    _atomic_json(args.work_dir / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)


def _supervise(command: list[str], log_path: Path, timeout: float,
               min_free_gib: float) -> None:
    started = time.monotonic()
    next_heartbeat = started + 15
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   cwd=Path(__file__).parent)
        try:
            while process.poll() is None:
                elapsed = time.monotonic() - started
                if elapsed > timeout:
                    raise TimeoutError(f"Phase exceeded {timeout:.0f}s; checkpoints retained")
                free = _free_ram_gib()
                if free < min_free_gib:
                    raise RuntimeError(f"RAM below {min_free_gib:.1f} GiB; checkpoints retained")
                if time.monotonic() >= next_heartbeat:
                    print(f"trial=heartbeat elapsed_seconds={elapsed:.0f} "
                          f"free_ram_gib={free:.2f} log={log_path}", flush=True)
                    next_heartbeat = time.monotonic() + 15
                time.sleep(1)
        except BaseException:
            process.kill()
            process.wait(timeout=10)
            raise
    if process.returncode != 0:
        raise RuntimeError(f"Phase exited {process.returncode}; see {log_path}")
    print(f"trial=phase-complete seconds={time.monotonic() - started:.1f} log={log_path}", flush=True)


def _all(args) -> None:
    if not args.confirm_gpu_risk:
        raise RuntimeError("The full trial requires --confirm-gpu-risk")
    for path in (args.source, args.models / "basic" / "ddpm.xml",
                 args.model_dir / "ddpm.onnx", args.gpu_python,
                 args.vocoder_python, args.checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    _verify_assets(args.model_dir)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    script = str(Path(__file__).resolve())
    common = ["--work-dir", str(args.work_dir), "--min-free-gib", str(args.min_free_gib)]
    phases = (
        ("prepare", [sys.executable, script, "--stage", "prepare", *common,
                     "--source", str(args.source), "--models", str(args.models),
                     "--seed", str(args.seed)], 900),
        ("cpu", [sys.executable, script, "--stage", "cpu", *common,
                 "--models", str(args.models)], 2400),
        ("gpu", [str(args.gpu_python), script, "--stage", "gpu", *common,
                 "--model-dir", str(args.model_dir), "--confirm-gpu-risk"], 1800),
        ("decode", [sys.executable, script, "--stage", "decode", *common,
                    "--models", str(args.models)], 900),
    )
    for name, command, timeout in phases:
        print(f"trial=phase-start phase={name}", flush=True)
        _supervise(command, args.work_dir / f"{name}.log", timeout, args.min_free_gib)
    vocoder_script = experiment_paths.runtime_file("audio_sr_hybrid_vocoder_probe.py")
    for backend in ("cpu", "gpu"):
        input_dir = args.work_dir / backend / "vocoder_input"
        tile_dir = args.work_dir / backend / "tiles"
        completed = all((tile_dir / f"vocoder_tile_{start // 128:03d}.npz").is_file()
                        for start in TILE_STARTS)
        if completed:
            print(f"trial=phase-resume phase={backend}-vocoder all_tiles_present", flush=True)
            continue
        command = [str(args.vocoder_python), str(vocoder_script),
                   "--checkpoint", str(args.checkpoint), "--work-dir", str(input_dir),
                   "--backend", "cpu", "--frames", str(VOCODER_INPUT_FRAMES), "--tile-count", "128",
                   "--tile-starts", *(str(start) for start in TILE_STARTS),
                   "--tile-context", "64", "--tile-output-dir", str(tile_dir),
                   "--threads", "1", "--timeout-seconds", "1800",
                   "--min-free-gib", "4", "--min-running-free-gib", "1.5"]
        print(f"trial=phase-start phase={backend}-vocoder", flush=True)
        _supervise(command, args.work_dir / f"{backend}_vocoder.log", 1860, 3.0)
    print("trial=phase-start phase=audio", flush=True)
    _supervise([sys.executable, script, "--stage", "audio", *common],
               args.work_dir / "audio.log", 300, 3.0)
    print(f"trial=complete report={args.work_dir / 'report.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True,
                        choices=("all", "prepare", "cpu", "gpu", "decode", "audio"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-free-gib", type=float, default=3.5)
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    parser.add_argument("--gpu-python", type=Path)
    parser.add_argument("--vocoder-python", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.min_free_gib < 2:
        parser.error("The RAM safety floor must be at least 2 GiB")
    if args.stage == "gpu" and not args.confirm_gpu_risk:
        parser.error("GPU stage requires --confirm-gpu-risk")
    if args.stage == "prepare" and (not args.source or not args.models):
        parser.error("Prepare requires --source and --models")
    if args.stage == "all" and any(value is None for value in (
            args.source, args.models, args.model_dir, args.gpu_python,
            args.vocoder_python, args.checkpoint)):
        parser.error("Full trial requires source, both model directories, GPU/vocoder Pythons and vocoder checkpoint")
    if args.stage in ("cpu", "decode") and not args.models:
        parser.error(f"{args.stage} requires --models")
    if args.stage == "gpu" and not args.model_dir:
        parser.error("GPU stage requires --model-dir")
    if args.stage not in ("all", "prepare") and not _fixture_path(args).is_file():
        parser.error("Run prepare first")
    {"all": _all, "prepare": _prepare, "cpu": lambda a: _trajectory(a, "cpu"),
     "gpu": lambda a: _trajectory(a, "gpu"), "decode": _decode,
     "audio": _audio}[args.stage](args)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"stage=error type={type(error).__name__} detail={error}", file=sys.stderr, flush=True)
        raise
