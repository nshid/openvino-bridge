"""Isolated FP32 DirectML test of one batched CFG call per DDIM step.

The current worker calls DDPM twice per step. This trial tests whether the
existing, pinned ONNX graph supports batch=2 without exporting a new model.
It uses one completed DDIM fixture and writes only to a fresh trial directory.
"""

from __future__ import annotations
import experiment_paths

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def comparison(a: np.ndarray, b: np.ndarray) -> dict:
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid DDIM trajectory output")
    delta = a.astype(np.float64) - b.astype(np.float64)
    rmse = math.sqrt(float(np.mean(delta * delta)))
    scale = math.sqrt(float(np.mean(a.astype(np.float64) ** 2)))
    return {"exact": bool(np.array_equal(a, b)), "rmse": rmse,
            "relative_rmse": rmse / max(scale, 1e-12),
            "max_abs_difference": float(np.max(np.abs(delta)))}


def load_fixture(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as packed:
        values = {name: packed[name].copy() for name in packed.files}
    cond, start, noises = (values[name] for name in ("cond", "start", "noises"))
    steps = len(values["times"])
    if (start.shape != (1, 16, 64, 32) or cond.shape != start.shape
            or noises.shape != (steps, *start.shape) or steps != 50
            or any(values[name].shape != (steps,) for name in
                   ("alpha_t", "alpha_prev", "sigmas"))
            or not all(np.isfinite(values[name]).all() for name in
                       ("cond", "start", "noises", "alpha_t", "alpha_prev", "sigmas"))):
        raise ValueError("Expected a finite, saved 50-step 5.12-second DDIM fixture")
    return values


def predict(session, sample: np.ndarray, cond: np.ndarray,
            uncond: np.ndarray, scale: np.float32, t: np.ndarray,
            batched: bool) -> tuple[np.ndarray, np.ndarray]:
    conditional = np.ascontiguousarray(np.concatenate((sample, cond * scale), axis=1))
    unconditional = np.ascontiguousarray(np.concatenate((sample, uncond * scale), axis=1))
    if batched:
        combined = np.concatenate((conditional, unconditional), axis=0)
        times = np.repeat(t, 2)
        outputs = np.asarray(session.run(None, {"x": combined, "timesteps": times})[0]).copy()
        if outputs.shape != (2, *sample.shape[1:]):
            raise RuntimeError(f"Unexpected batched DDPM output: {outputs.shape}")
        return outputs[0:1].copy(), outputs[1:2].copy()
    v_cond = np.asarray(session.run(None, {"x": conditional, "timesteps": t})[0]).copy()
    v_uncond = np.asarray(session.run(None, {"x": unconditional, "timesteps": t})[0]).copy()
    if v_cond.shape != sample.shape or v_uncond.shape != sample.shape:
        raise RuntimeError("Unexpected baseline DDPM output shape")
    return v_cond, v_uncond


def step(session, fixture: dict, sample: np.ndarray, scale: np.float32,
         index: int, batched: bool) -> np.ndarray:
    steps = len(fixture["times"])
    i = steps - index - 1
    t = np.asarray([fixture["times"][i]], dtype=np.int64)
    cond = fixture["cond"]
    uncond = np.full_like(cond, np.float32(-11.4981))
    v_cond, v_uncond = predict(session, sample, cond, uncond, scale, t, batched)
    if not np.isfinite(v_cond).all() or not np.isfinite(v_uncond).all():
        raise RuntimeError("Non-finite DDPM prediction")
    guidance = np.float32(fixture["guidance"].item())
    at = fixture["alpha_t"]
    ap = fixture["alpha_prev"]
    sigmas = fixture["sigmas"]
    v = v_uncond + guidance * (v_cond - v_uncond)
    sqrt_at = np.sqrt(at[i])
    sqrt_one_at = np.sqrt(np.float32(1) - at[i])
    eps = sqrt_at * v + sqrt_one_at * sample
    pred_x0 = sqrt_at * sample - sqrt_one_at * v
    direction = np.sqrt(np.maximum(np.float32(1) - ap[i] - sigmas[i] ** 2,
                                   np.float32(0))) * eps
    result = np.ascontiguousarray(
        np.sqrt(ap[i]) * pred_x0 + direction + sigmas[i] * fixture["noises"][index],
        dtype=np.float32)
    if result.shape != sample.shape or not np.isfinite(result).all():
        raise RuntimeError("Invalid updated latent")
    return result


def run_worker(args: argparse.Namespace) -> dict:
    from audio_sr_directml_ddim_worker import _open_session, _atomic_npy
    from audio_sr_fp32_ddpm_probe import verify
    from audio_sr_gpu_memory import query_video_memory
    from audio_sr_hybrid_vocoder_probe import _free_gib

    if _free_gib() < args.min_free_gib:
        raise MemoryError("Insufficient free RAM before GPU model load")
    fixture = load_fixture(args.fixture)
    verified = verify(args.model_dir)
    expected_scale = np.float32(verified["scale_factor"])
    before = query_video_memory()
    options = argparse.Namespace(model_dir=args.model_dir, precision="fp32",
                                 step_dir=args.output_dir / "session")
    load_started = time.perf_counter()
    session, scale, _model_hash = _open_session(options, profile_enabled=False)
    load_seconds = time.perf_counter() - load_started
    if scale != expected_scale:
        raise RuntimeError("Model scale differs from pinned manifest")
    after_load = query_video_memory()
    if (after_load["adapter_name"] != before["adapter_name"]
            or after_load["local_process_usage_bytes"]
            - before["local_process_usage_bytes"] < 64 * 1024**2):
        raise RuntimeError("No DirectML GPU model-load evidence")
    inputs = {item.name: item.shape for item in session.get_inputs()}
    report = {"status": "running", "production_modified": False,
              "model_load_seconds": round(load_seconds, 3),
              "model_inputs": inputs, "gpu_before": before,
              "gpu_after_load": after_load}
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if inputs.get("x", [1])[0] == 1 or inputs.get("timesteps", [1])[0] == 1:
        report["status"] = "unsupported_static_batch"
        report["note"] = "The pinned graph has batch=1 inputs; a separately validated batch-2 graph is needed."
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    reserve = args.gpu_reserve_mib * 1024**2
    def guard() -> dict:
        sample = query_video_memory()
        if (sample["local_budget_bytes"] - sample["local_process_usage_bytes"] < reserve
                or _free_gib() < args.min_free_gib):
            raise MemoryError("GPU or system RAM fell below trial reserve")
        return sample

    start = fixture["start"].copy()
    t = np.asarray([fixture["times"][-1]], dtype=np.int64)
    try:
        v_cond, v_uncond = predict(
            session, start, fixture["cond"], np.full_like(fixture["cond"], np.float32(-11.4981)),
            scale, t, batched=False)
        guard()
        b_cond, b_uncond = predict(
            session, start, fixture["cond"], np.full_like(fixture["cond"], np.float32(-11.4981)),
            scale, t, batched=True)
        after_probe = guard()
    except Exception as exc:
        report["status"] = "batch_call_failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    report["first_call"] = {"conditional": comparison(v_cond, b_cond),
                            "unconditional": comparison(v_uncond, b_uncond)}
    report["gpu_after_batch_probe"] = after_probe
    print("trial=batch-two-call-shape-passed", flush=True)

    samples = {"baseline_two_calls": start.copy(), "batched_one_call": start.copy()}
    durations = {name: [] for name in samples}
    gpu_peaks = {name: 0 for name in samples}
    for name in samples:
        (args.output_dir / name).mkdir()
    for index in range(50):
        if _free_gib() < args.min_free_gib:
            raise MemoryError("System RAM below trial floor")
        # Alternate order to reduce warming/thermal bias between methods.
        order = ("baseline_two_calls", "batched_one_call") if index % 2 == 0 else (
            "batched_one_call", "baseline_two_calls")
        for name in order:
            began = time.perf_counter()
            samples[name] = step(session, fixture, samples[name], scale, index,
                                 name == "batched_one_call")
            _atomic_npy(args.output_dir / name / f"step_{index + 1:03d}.npy", samples[name])
            gpu = guard()
            durations[name].append(time.perf_counter() - began)
            gpu_peaks[name] = max(gpu_peaks[name], gpu["local_process_usage_bytes"])
        if (index + 1) % 10 == 0:
            print(f"trial=progress both_modes steps={index + 1}/50", flush=True)
    for name in samples:
        report[name] = {"timed_seconds": round(sum(durations[name]), 3),
                        "peak_sampled_local_usage_bytes": gpu_peaks[name],
                        "final_latent": str(args.output_dir / name / "step_050.npy")}
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    baseline = np.load(report["baseline_two_calls"]["final_latent"], allow_pickle=False)
    candidate = np.load(report["batched_one_call"]["final_latent"], allow_pickle=False)
    report["candidate_vs_baseline"] = comparison(baseline, candidate)
    reference_path = args.fixture.parent / "steps" / "step_050.npy"
    if reference_path.is_file():
        reference = np.load(reference_path, allow_pickle=False)
        report["baseline_vs_saved_job"] = comparison(reference, baseline)
        report["candidate_vs_saved_job"] = comparison(reference, candidate)
    report["speedup"] = round(report["baseline_two_calls"]["timed_seconds"] /
                               report["batched_one_call"]["timed_seconds"], 3)
    report["status"] = "measured"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_parent(args: argparse.Namespace) -> dict:
    from audio_sr_hybrid_vocoder_probe import _free_gib

    if args.output_dir.exists():
        raise FileExistsError(f"Use a fresh output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    command = [sys.executable, str(Path(__file__).resolve()), "--worker",
               "--model-dir", str(args.model_dir), "--fixture", str(args.fixture),
               "--output-dir", str(args.output_dir),
               "--min-free-gib", str(args.min_free_gib),
               "--gpu-reserve-mib", str(args.gpu_reserve_mib)]
    log = args.output_dir / "worker.log"
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        while process.poll() is None:
            if time.monotonic() - started > args.timeout_seconds:
                process.kill()
                process.wait(timeout=15)
                raise TimeoutError(f"Batched guidance trial timed out; see {log}")
            if _free_gib() < args.min_running_free_gib:
                process.kill()
                process.wait(timeout=15)
                raise MemoryError(f"System RAM below running floor; see {log}")
            time.sleep(1)
    if process.returncode:
        raise RuntimeError(f"GPU trial exited {process.returncode}; see {log}")
    return json.loads((args.output_dir / "report.json").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-free-gib", type=float, default=4.0)
    parser.add_argument("--min-running-free-gib", type=float, default=3.0)
    parser.add_argument("--gpu-reserve-mib", type=int, default=256)
    parser.add_argument("--timeout-seconds", type=int, default=900)
    parser.add_argument("--confirm-job-stopped", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    if (not args.fixture.is_file() or args.min_free_gib < 3
            or args.gpu_reserve_mib < 128):
        parser.error("Missing fixture or unsafe memory floor")
    if not args.worker and not (args.confirm_job_stopped and args.confirm_gpu_risk):
        parser.error("GPU trial requires --confirm-job-stopped --confirm-gpu-risk")
    result = run_worker(args) if args.worker else run_parent(args)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
