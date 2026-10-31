"""Compare repeated, sequential fp16 DirectML DDPM calls with OpenVINO CPU.

This is an isolated compatibility/throughput trial, not an Audacity backend.
The CPU reference and GPU phases run in separate Python environments. The GPU
phase keeps one model/session loaded and makes one call at a time; even so, an
old display driver can still reset or hang the machine.
"""

from __future__ import annotations
import experiment_paths

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from audio_sr_ddpm_directml_probe import LATENT_SHAPE, _free_ram_gib, _sha256, _verify_assets


TIMESTEPS = (981, 751, 501, 251, 101, 21)
REL_RMSE_LIMIT = 0.02
MAX_ABS_LIMIT = 0.25


def _case(index: int):
    import numpy as np

    pair = index // 2
    random = np.random.default_rng(7319 + pair)
    x = random.standard_normal(LATENT_SHAPE).astype(np.float32)
    cond = random.standard_normal(LATENT_SHAPE).astype(np.float32)
    branch = "conditional" if index % 2 == 0 else "unconditional"
    if branch == "unconditional":
        cond.fill(-11.4981)
    timestep = TIMESTEPS[pair % len(TIMESTEPS)]
    return x, cond, np.asarray([timestep], dtype=np.int64), branch


def _summary(times: list[float]) -> dict:
    if not times or any(not math.isfinite(x) or x <= 0 for x in times):
        raise ValueError("Timing samples must be positive and finite")
    warm_median = statistics.median(times[1:]) if len(times) > 1 else None
    return {"first_seconds": round(times[0], 3),
            "warm_median_seconds": round(warm_median, 3) if warm_median is not None else None,
            "warm_mad_seconds": round(statistics.median(
                abs(x - warm_median) for x in times[1:]), 3) if warm_median is not None else None,
            "samples_seconds": [round(x, 3) for x in times]}


def _compare(actual, expected) -> dict:
    import numpy as np

    if actual.shape != LATENT_SHAPE or expected.shape != LATENT_SHAPE:
        raise ValueError(f"Unexpected output shapes: {actual.shape}, {expected.shape}")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Non-finite DDPM output")
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    rms = float(np.sqrt(np.mean(expected.astype(np.float64) ** 2)))
    rel_rmse = float(np.sqrt(np.mean(delta ** 2))) / max(rms, 1e-12)
    max_abs = float(np.max(np.abs(delta)))
    return {"relative_rmse": rel_rmse, "max_abs_difference": max_abs,
            "passed": rel_rmse < REL_RMSE_LIMIT and max_abs < MAX_ABS_LIMIT}


def _reference(args: argparse.Namespace) -> dict:
    import numpy as np
    import openvino as ov
    from patch_audiosr_groupnorm import replace_groupnorm

    if not args.openvino_model.is_file():
        raise FileNotFoundError(args.openvino_model)
    if args.work_dir.exists() and any(args.work_dir.iterdir()):
        raise ValueError("Reference work directory must be fresh and empty")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    core = ov.Core()
    model = core.read_model(str(args.openvino_model))
    model.reshape({model.input("x_noisy"): list(LATENT_SHAPE),
                   model.input("t"): [1],
                   model.input("cond"): list(LATENT_SHAPE)})
    lowered = replace_groupnorm(model)
    model.validate_nodes_and_infer_types()
    print(f"stage=reference-compile lowered_groupnorm={len(lowered)}", flush=True)
    started = time.perf_counter()
    compiled = core.compile_model(model, "CPU", {
        ov.properties.inference_num_threads(): 1,
        ov.properties.num_streams(): 1})
    compile_seconds = time.perf_counter() - started
    outputs, times, cases = [], [], []
    for index in range(args.calls):
        if _free_ram_gib() < args.min_running_free_gib:
            raise RuntimeError("Free RAM fell below reference safety floor")
        x, cond, t, branch = _case(index)
        started = time.perf_counter()
        output = np.asarray(compiled({"x_noisy": x, "t": t, "cond": cond})[
            compiled.output(0)]).copy()
        seconds = time.perf_counter() - started
        if output.shape != LATENT_SHAPE or not np.isfinite(output).all():
            raise RuntimeError(f"Invalid OpenVINO reference output at call {index + 1}")
        outputs.append(output)
        times.append(seconds)
        cases.append({"call": index + 1, "timestep": int(t[0]), "branch": branch,
                      "cpu_seconds": round(seconds, 3)})
        print(f"stage=reference-call call={index + 1}/{args.calls} "
              f"timestep={t[0]} branch={branch} seconds={seconds:.2f}", flush=True)
    output_path = args.work_dir / "reference.npy"
    np.save(output_path, np.stack(outputs), allow_pickle=False)
    report = {"status": "reference_ready", "calls": args.calls,
              "model": str(args.openvino_model.resolve()),
              "compile_seconds": round(compile_seconds, 3),
              "timing": _summary(times), "cases": cases,
              "reference_sha256": _sha256(output_path)}
    (args.work_dir / "reference.json").write_text(json.dumps(report, indent=2) + "\n",
                                                    encoding="utf-8")
    return report


def _gpu_child(args: argparse.Namespace) -> int:
    import numpy as np
    import onnxruntime as ort

    if not args.confirm_gpu_risk:
        raise RuntimeError("GPU phase requires --confirm-gpu-risk")
    scale = _verify_assets(args.model_dir)["scale_factor"]
    meta = json.loads((args.work_dir / "reference.json").read_text(encoding="utf-8"))
    if meta.get("status") != "reference_ready" or meta.get("calls") != args.calls:
        raise RuntimeError("Reference report does not match requested call count")
    reference = np.load(args.work_dir / "reference.npy", allow_pickle=False)
    if reference.shape != (args.calls, *LATENT_SHAPE):
        raise RuntimeError(f"Invalid reference array shape: {reference.shape}")
    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("DirectML execution provider is not installed")
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 1
    options.enable_profiling = True
    options.profile_file_prefix = str(args.work_dir / "dml_repeated_profile")
    print("stage=gpu-session-create", flush=True)
    started = time.perf_counter()
    session = ort.InferenceSession(str(args.model_dir / "ddpm.onnx"),
                                   sess_options=options,
                                   providers=[("DmlExecutionProvider", {"device_id": "0"})])
    session.disable_fallback()
    session_seconds = time.perf_counter() - started
    if [item.name for item in session.get_inputs()] != ["x", "timesteps"]:
        raise RuntimeError("Unexpected ONNX input signature")
    report = {"status": "running", "calls": args.calls, "model_dir": str(args.model_dir),
              "session_seconds": round(session_seconds, 3), "cases": [],
              "note": "Independent denoiser calls; not a full DDIM trajectory or Audacity test."}
    times = []
    report_path = args.work_dir / "gpu_report.json"
    for index in range(args.calls):
        x, cond, t, branch = _case(index)
        combined = np.concatenate((x, cond * np.float32(scale)), axis=1)
        started = time.perf_counter()
        output = session.run(None, {"x": combined, "timesteps": t})[0]
        seconds = time.perf_counter() - started
        comparison = _compare(output, reference[index])
        times.append(seconds)
        report["cases"].append({"call": index + 1, "timestep": int(t[0]),
                                "branch": branch, "gpu_seconds": round(seconds, 3),
                                **comparison})
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"stage=gpu-call call={index + 1}/{args.calls} timestep={t[0]} "
              f"branch={branch} seconds={seconds:.2f} "
              f"relative_rmse={comparison['relative_rmse']:.5f} "
              f"passed={comparison['passed']}", flush=True)
        if not comparison["passed"]:
            report["status"] = "output_mismatch"
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            return 1
    profile_path = Path(session.end_profiling())
    events = json.loads(profile_path.read_text(encoding="utf-8"))
    providers = {}
    for event in events:
        if event.get("cat") == "Node":
            provider = event.get("args", {}).get("provider", "unknown")
            providers[provider] = providers.get(provider, 0) + 1
    report["node_provider_counts"] = providers
    report["profile"] = str(profile_path)
    report["gpu_timing"] = _summary(times)
    report["cpu_timing"] = meta["timing"]
    report["warm_cpu_to_gpu_ratio"] = round(
        meta["timing"]["warm_median_seconds"] / report["gpu_timing"]["warm_median_seconds"], 3)
    report["max_relative_rmse"] = max(case["relative_rmse"] for case in report["cases"])
    report["max_abs_difference"] = max(case["max_abs_difference"] for case in report["cases"])
    report["status"] = "passed" if providers.get("DmlExecutionProvider", 0) > 0 else "no_gpu_nodes"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "cases"},
                     indent=2), flush=True)
    return 0 if report["status"] == "passed" else 1


def _gpu_parent(args: argparse.Namespace) -> dict:
    if not args.confirm_gpu_risk:
        raise RuntimeError("GPU phase requires --confirm-gpu-risk")
    _verify_assets(args.model_dir)
    reference_path = args.work_dir / "reference.npy"
    meta_path = args.work_dir / "reference.json"
    if not reference_path.is_file() or not meta_path.is_file():
        raise RuntimeError("Run the reference phase before GPU")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("calls") != args.calls or _sha256(reference_path) != meta.get("reference_sha256"):
        raise RuntimeError("Reference count or checksum changed")
    if _free_ram_gib() < args.min_start_free_gib:
        raise RuntimeError(f"Need {args.min_start_free_gib:.1f} GiB free RAM before GPU")
    log_path = args.work_dir / "gpu_probe.log"
    command = [sys.executable, str(Path(__file__).resolve()),
               "--stage", "gpu-child", "--calls", str(args.calls),
               "--work-dir", str(args.work_dir), "--model-dir", str(args.model_dir),
               "--confirm-gpu-risk"]
    started = time.monotonic()
    next_heartbeat = started + 15
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   cwd=Path(__file__).parent)
        try:
            while process.poll() is None:
                elapsed = time.monotonic() - started
                if elapsed > args.timeout_seconds:
                    raise TimeoutError(f"GPU test exceeded {args.timeout_seconds:.0f} seconds")
                free = _free_ram_gib()
                if free < args.min_running_free_gib:
                    raise RuntimeError(f"Free RAM fell below {args.min_running_free_gib:.1f} GiB")
                if time.monotonic() >= next_heartbeat:
                    print(f"probe=heartbeat stage=gpu elapsed_seconds={elapsed:.0f} "
                          f"free_ram_gib={free:.2f} log={log_path}", flush=True)
                    next_heartbeat = time.monotonic() + 15
                time.sleep(1)
        finally:
            if process.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                                   capture_output=True, timeout=15, check=False)
                else:
                    process.kill()
                process.wait(timeout=15)
    report_path = args.work_dir / "gpu_report.json"
    if process.returncode != 0 or not report_path.is_file():
        raise RuntimeError(f"GPU child exited {process.returncode}; see {log_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "passed":
        raise RuntimeError(f"GPU validation did not pass; see {report_path}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("reference", "gpu", "gpu-child"), required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--openvino-model", type=Path)
    parser.add_argument("--calls", type=int, default=12)
    parser.add_argument("--timeout-seconds", type=float, default=600)
    parser.add_argument("--min-start-free-gib", type=float, default=7)
    parser.add_argument("--min-running-free-gib", type=float, default=3.5)
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    if args.calls < 4 or args.calls > 20 or args.calls % 2:
        parser.error("--calls must be even and between 4 and 20")
    if args.stage != "reference" and args.model_dir is None:
        parser.error("GPU phases require --model-dir")
    if args.stage == "reference" and args.openvino_model is None:
        parser.error("Reference phase requires --openvino-model")
    if not all(math.isfinite(v) and v > 0 for v in
               (args.timeout_seconds, args.min_start_free_gib, args.min_running_free_gib)):
        parser.error("Timeout and RAM guards must be positive and finite")
    try:
        if args.stage == "reference":
            report = _reference(args)
        elif args.stage == "gpu":
            report = _gpu_parent(args)
        else:
            return _gpu_child(args)
        print(json.dumps({key: value for key, value in report.items() if key != "cases"},
                         indent=2), flush=True)
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, TimeoutError) as error:
        print(f"probe=failed stage={args.stage} type={type(error).__name__} "
              f"detail={error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
