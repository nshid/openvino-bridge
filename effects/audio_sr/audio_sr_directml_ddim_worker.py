"""Experimental, checkpointed DirectML DDIM worker for one validated chunk.

This runs only when explicitly requested by audio_sr_runner.py. A failed GPU
phase is a failed trial, not a silent CPU diffusion result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from audio_sr_ddpm_directml_probe import _free_ram_gib, _verify_assets


SUPPORTED_SHAPES = ((1, 16, 64, 32), (1, 16, 128, 32))


class ZeroLatentError(RuntimeError):
    """A complete checkpoint needs a reproducibility check before use."""


def _latent(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    value = np.load(path, allow_pickle=False)
    if (value.shape != shape or value.dtype != np.float32 or
            not np.isfinite(value).all()):
        raise RuntimeError(f"Invalid DDIM latent: {path}")
    if not np.any(value):
        raise ZeroLatentError(f"Zero DDIM latent requires verification: {path}")
    return value


def _atomic_npy(path: Path, value: np.ndarray) -> None:
    pending = path.with_name(path.name + ".pending")
    with pending.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
    os.replace(pending, path)


def _zero_review(path: Path, step: int, status: str) -> None:
    review = path.with_suffix(".zero-review.json")
    pending = review.with_suffix(review.suffix + ".pending")
    pending.write_text(json.dumps({"step": step, "status": status}, indent=2) + "\n",
                       encoding="utf-8")
    os.replace(pending, review)


def _quarantine_steps(step_dir: Path, from_step: int) -> Path:
    """Keep suspect checkpoints for inspection without resuming their descendants."""
    quarantine = step_dir / f"zero-review-from-{from_step:03d}-{time.time_ns()}"
    quarantine.mkdir()
    for path in sorted(step_dir.glob("step_*.npy")):
        if int(path.stem.split("_")[-1]) >= from_step:
            os.replace(path, quarantine / path.name)
    return quarantine


def _open_session(args, profile_enabled: bool = True, fixed_frames: int | None = None):
    import onnxruntime as ort

    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("ONNX Runtime DirectML provider is unavailable")
    if args.precision == "fp32":
        from audio_sr_fp32_ddpm_probe import verify as verify_fp32
        from audio_sr_fp32_ddpm_probe import FP32_GRAPH_ASSETS
        scale = np.float32(verify_fp32(args.model_dir)["scale_factor"])
        model_sha256 = FP32_GRAPH_ASSETS["ddpm.onnx.data"][1]
    else:
        verified = _verify_assets(args.model_dir)
        scale = np.float32(verified["scale_factor"])
        model_sha256 = verified["assets"]["ddpm.onnx.data"]["sha256"]
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 1
    options.enable_profiling = profile_enabled
    if fixed_frames is not None:
        if args.precision != "fp32" or fixed_frames != 64:
            raise ValueError("Fixed DDIM session is validated only for FP32 5.12-second windows")
        options.add_free_dimension_override_by_name("batch", 1)
        options.add_free_dimension_override_by_name("t", fixed_frames)
    if profile_enabled:
        options.profile_file_prefix = str(args.step_dir / "directml_profile")
    args.step_dir.mkdir(parents=True, exist_ok=True)
    session = ort.InferenceSession(str(args.model_dir / "ddpm.onnx"),
                                   sess_options=options,
                                   providers=[("DmlExecutionProvider", {"device_id": "0"})])
    session.disable_fallback()
    if [item.name for item in session.get_inputs()] != ["x", "timesteps"]:
        raise RuntimeError("Unexpected DirectML DDPM inputs")
    if fixed_frames is not None:
        shapes = {item.name: item.shape for item in session.get_inputs()}
        if shapes != {"x": [1, 32, fixed_frames, 32], "timesteps": [1]}:
            raise RuntimeError(f"Fixed DDIM dimensions did not resolve as expected: {shapes}")
    print(f"stage=directml-ddim-model-ready precision={args.precision} "
          f"providers={session.get_providers()}", flush=True)
    return session, scale, model_sha256


def run(args: argparse.Namespace, session_bundle=None,
        finish_profile: bool = True) -> None:
    if not args.confirm_gpu_risk:
        raise RuntimeError("DirectML trial requires --confirm-gpu-risk")
    from audio_sr_hybrid_vocoder_probe import _free_gib
    if _free_gib() < args.min_free_gib:
        raise MemoryError("RAM below DirectML DDIM model-load floor")
    session, scale, model_sha256 = session_bundle or _open_session(args)
    if args.wait_for_fixture:
        deadline = time.monotonic() + args.input_wait_seconds
        print(f"stage=directml-ddim-waiting-for-fixture path={args.fixture}", flush=True)
        while not args.fixture.is_file():
            if _free_gib() < args.min_free_gib:
                raise MemoryError("RAM below DirectML DDIM preload floor")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"DDIM fixture not created: {args.fixture}")
            time.sleep(0.25)
    with np.load(args.fixture, allow_pickle=False) as packed:
        cond = packed["cond"].copy()
        start = packed["start"].copy()
        noises = packed["noises"].copy()
        times = packed["times"].copy()
        at = packed["alpha_t"].copy()
        ap = packed["alpha_prev"].copy()
        sigmas = packed["sigmas"].copy()
        guidance = np.float32(packed["guidance"].item())
    steps = len(times)
    shape = tuple(cond.shape)
    supported_shapes = ((1, 16, 16, 32), (1, 16, 32, 32)) if getattr(args, "allow_short_tail", False) and args.precision == "fp32" else SUPPORTED_SHAPES
    if (shape not in supported_shapes or start.shape != shape
            or noises.shape != (steps, *shape) or not 1 <= steps <= 100
            or any(value.shape != (steps,) for value in (at, ap, sigmas))
            or not np.isfinite(cond).all() or not np.isfinite(start).all()
            or not np.isfinite(noises).all()):
        raise RuntimeError("Invalid full-chunk DDIM fixture")
    args.step_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with args.fixture.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    identity = {"precision": args.precision, "model_dir": str(args.model_dir.resolve()),
                "model_sha256": model_sha256, "fixture_sha256": digest.hexdigest(),
                "shape": list(shape), "steps": steps}
    identity_path = args.step_dir / "identity.json"
    if identity_path.is_file():
        if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise RuntimeError("DDIM checkpoint identity differs from model or fixture")
    else:
        if args.precision == "fp32" and any(args.step_dir.glob("step_*.npy")):
            raise RuntimeError("Unidentified FP32 DDIM checkpoints cannot be resumed")
        pending = identity_path.with_suffix(".json.pending")
        pending.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
        os.replace(pending, identity_path)
    completed = sorted(args.step_dir.glob("step_*.npy"))
    if len(completed) == steps:
        all_valid = True
        for index, path in enumerate(completed, start=1):
            if path.name != f"step_{index:03d}.npy":
                raise RuntimeError(f"Unexpected DDIM checkpoint: {path}")
            try:
                _latent(path, shape)
            except ZeroLatentError:
                all_valid = False
                break
        if all_valid:
            print(f"stage=directml-ddim-already-complete steps={steps}", flush=True)
            return
    print(f"stage=directml-ddim-ready shape={shape} steps={steps} providers={session.get_providers()}", flush=True)
    sample = start
    uncond = np.full_like(cond, np.float32(-11.4981))
    started = time.monotonic()
    timing_rows = [] if getattr(args, "timing_report", None) else None
    gpu_min_headroom = None
    gpu_peak_usage = None
    for index in range(steps):
        path = args.step_dir / f"step_{index + 1:03d}.npy"
        saved_zero = False
        if path.is_file():
            try:
                sample = _latent(path, shape)
                print(f"stage=directml-ddim-resume step={index + 1}/{steps}", flush=True)
                continue
            except ZeroLatentError:
                saved_zero = True
                _zero_review(path, index + 1, "saved_zero_retrying")
                quarantine = _quarantine_steps(args.step_dir, index + 1)
                print(f"stage=directml-ddim-zero-checkpoint step={index + 1}/{steps} "
                      f"action=recompute-from-prior quarantined={quarantine}", flush=True)
        free = _free_ram_gib()
        if free < args.min_free_gib:
            raise RuntimeError(f"RAM below {args.min_free_gib:.1f} GiB before step {index + 1}")
        if timing_rows is not None:
            from audio_sr_gpu_memory import query_video_memory
            gpu = query_video_memory(0)
            headroom = gpu["local_budget_bytes"] - gpu["local_process_usage_bytes"]
            gpu_min_headroom = (headroom if gpu_min_headroom is None
                                else min(gpu_min_headroom, headroom))
            usage = gpu["local_process_usage_bytes"]
            gpu_peak_usage = usage if gpu_peak_usage is None else max(gpu_peak_usage, usage)
            if headroom < getattr(args, "gpu_reserve_mib", 128) * 1024**2:
                raise MemoryError(f"Trial GPU budget headroom below reserve at step {index + 1}")
        i = steps - index - 1
        t = np.asarray([times[i]], dtype=np.int64)
        begun = time.monotonic()
        for attempt in range(2):
            combined = np.ascontiguousarray(np.concatenate((sample, cond * scale), axis=1))
            prepare_seconds = time.monotonic() - begun
            infer_started = time.monotonic()
            v_cond = np.asarray(session.run(None, {"x": combined, "timesteps": t})[0]).copy()
            conditional_seconds = time.monotonic() - infer_started
            infer_started = time.monotonic()
            combined = np.ascontiguousarray(np.concatenate((sample, uncond * scale), axis=1))
            v_uncond = np.asarray(session.run(None, {"x": combined, "timesteps": t})[0]).copy()
            unconditional_seconds = time.monotonic() - infer_started
            math_started = time.monotonic()
            if any(value.shape != shape or not np.isfinite(value).all()
                   for value in (v_cond, v_uncond)):
                raise RuntimeError(f"Invalid GPU DDPM output at step {index + 1}")
            v = v_uncond + guidance * (v_cond - v_uncond)
            sqrt_at = np.sqrt(at[i])
            sqrt_one_at = np.sqrt(np.float32(1) - at[i])
            eps = sqrt_at * v + sqrt_one_at * sample
            pred_x0 = sqrt_at * sample - sqrt_one_at * v
            direction = np.sqrt(np.maximum(np.float32(1) - ap[i] - sigmas[i] ** 2,
                                           np.float32(0))) * eps
            candidate = np.ascontiguousarray(
                np.sqrt(ap[i]) * pred_x0 + direction + sigmas[i] * noises[index],
                dtype=np.float32)
            if candidate.shape != shape or not np.isfinite(candidate).all():
                raise RuntimeError(f"Invalid sampled latent at step {index + 1}")
            if np.any(candidate):
                sample = candidate
                if saved_zero or attempt:
                    _zero_review(path, index + 1, "recomputed_nonzero")
                break
            if attempt == 0:
                _zero_review(path, index + 1, "computed_zero_retrying")
                if not saved_zero:
                    _quarantine_steps(args.step_dir, index + 1)
                print(f"stage=directml-ddim-zero-result step={index + 1}/{steps} "
                      "action=retry-same-input", flush=True)
            else:
                _zero_review(path, index + 1, "recomputed_zero_requires_review")
                raise ZeroLatentError(
                    f"DDIM step {index + 1} reproducibly returned an all-zero latent; "
                    f"review {path.with_suffix('.zero-review.json')}")
        math_seconds = time.monotonic() - math_started
        save_started = time.monotonic()
        _atomic_npy(path, sample)
        checkpoint_seconds = time.monotonic() - save_started
        if timing_rows is not None:
            timing_rows.append({"step": index + 1,
                                "prepare_seconds": prepare_seconds,
                                "conditional_run_seconds": conditional_seconds,
                                "unconditional_run_seconds": unconditional_seconds,
                                "cpu_update_seconds": math_seconds,
                                "checkpoint_seconds": checkpoint_seconds,
                                "total_seconds": time.monotonic() - begun})
        print(f"stage=directml-ddim-step step={index + 1}/{steps} "
              f"seconds={time.monotonic() - begun:.2f} free_ram_gib={_free_ram_gib():.2f}",
              flush=True)
    providers: dict[str, int] = {}
    if finish_profile:
        profile = Path(session.end_profiling())
        events = json.loads(profile.read_text(encoding="utf-8"))
        for event in events:
            if event.get("cat") == "Node":
                provider = event.get("args", {}).get("provider", "unknown")
                providers[provider] = providers.get(provider, 0) + 1
        if providers.get("DmlExecutionProvider", 0) == 0:
            raise RuntimeError("No DDPM nodes ran on DirectML")
    print(f"stage=directml-ddim-complete seconds={time.monotonic() - started:.1f} "
          f"provider_counts={json.dumps(providers, sort_keys=True)}", flush=True)
    if timing_rows is not None:
        report = {"status": "profiled", "precision": args.precision,
                  "shape": list(shape), "steps": steps,
                  "gpu_peak_local_usage_bytes": gpu_peak_usage,
                  "gpu_min_local_headroom_bytes": gpu_min_headroom,
                  "total_seconds": round(time.monotonic() - started, 4),
                  "components_seconds": {key: round(sum(row[key] for row in timing_rows), 4)
                                         for key in ("prepare_seconds", "conditional_run_seconds",
                                                     "unconditional_run_seconds", "cpu_update_seconds",
                                                     "checkpoint_seconds")},
                  "per_step": timing_rows}
        args.timing_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--step-dir", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--min-free-gib", type=float, default=3.5)
    parser.add_argument("--wait-for-fixture", action="store_true")
    parser.add_argument("--input-wait-seconds", type=float, default=10800)
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    parser.add_argument("--allow-short-tail", action="store_true")
    parser.add_argument("--timing-report", type=Path,
                        help="Isolated-trial per-step timing report; no production flag uses this")
    parser.add_argument("--gpu-reserve-mib", type=int, default=128)
    args = parser.parse_args()
    if args.min_free_gib < 2 or args.input_wait_seconds <= 0:
        parser.error("RAM floor must be at least 2 GiB")
    run(args)


if __name__ == "__main__":
    main()
