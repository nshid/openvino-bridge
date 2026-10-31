"""Isolated, sequential DirectML session-reuse and precision trials.

Reads saved AudioSR fixtures, but writes only to a fresh trial directory.
No Audacity extension, production checkpoint, or model is changed.
"""

from __future__ import annotations
import experiment_paths

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def free_ram_gib() -> float:
    from audio_sr_ddpm_directml_probe import _free_ram_gib
    return _free_ram_gib()


def gpu_memory() -> dict | None:
    from audio_sr_gpu_memory import query_video_memory
    try:
        return query_video_memory()
    except (OSError, ValueError):
        return None


def gpu_worker(args: argparse.Namespace) -> None:
    import onnxruntime as ort

    if not args.confirm_gpu_risk:
        raise RuntimeError("GPU trial needs --confirm-gpu-risk")
    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("DirectML execution provider is unavailable")
    if free_ram_gib() < args.min_free_gib:
        raise MemoryError("Insufficient free RAM before GPU model load")
    if args.kind == "conditioner":
        from audio_sr_directml_conditioner_worker import MODEL_SHA256
        if digest(args.model) != MODEL_SHA256:
            raise RuntimeError("Conditioner graph failed pinned SHA-256")
        expected_names = ["mel", "noise"]
        expected_output = (1, 16, 64, 32)
        inputs = []
        for path in args.fixtures:
            with np.load(path, allow_pickle=False) as packed:
                mel = packed["mel"].copy()
                noise = packed["noise"].copy()
            if (mel.shape != (1, 1, 512, 256) or noise.shape != expected_output
                    or mel.dtype != np.float32 or noise.dtype != np.float32
                    or not np.isfinite(mel).all() or not np.isfinite(noise).all()):
                raise RuntimeError(f"Invalid conditioner fixture: {path}")
            inputs.append({"mel": mel, "noise": noise})
        model_identity = MODEL_SHA256
    else:
        if args.precision == "fp32":
            from audio_sr_fp32_ddpm_probe import FP32_GRAPH_ASSETS, verify
            scale = np.float32(verify(args.model.parent)["scale_factor"])
            model_identity = FP32_GRAPH_ASSETS["ddpm.onnx.data"][1]
        else:
            from audio_sr_ddpm_directml_probe import _verify_assets
            validated = _verify_assets(args.model.parent)
            scale = np.float32(validated["scale_factor"])
            model_identity = validated["assets"]["ddpm.onnx.data"]["sha256"]
        expected_names = ["x", "timesteps"]
        expected_output = (1, 16, 64, 32)
        inputs = []
        for path in args.fixtures:
            with np.load(path, allow_pickle=False) as packed:
                cond = packed["cond"].copy()
                start = packed["start"].copy()
                times = packed["times"].copy()
            if (cond.shape != expected_output or start.shape != expected_output
                    or cond.dtype != np.float32 or start.dtype != np.float32
                    or len(times) < 1 or not np.isfinite(cond).all()
                    or not np.isfinite(start).all()):
                raise RuntimeError(f"Invalid DDPM fixture: {path}")
            inputs.append({"x": np.ascontiguousarray(np.concatenate(
                (start, cond * scale), axis=1)),
                "timesteps": np.asarray([times[-1]], dtype=np.int64)})

    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 1
    options.enable_profiling = True
    options.profile_file_prefix = str(args.output_dir / args.label)
    before = gpu_memory()
    begun = time.perf_counter()
    session = ort.InferenceSession(str(args.model), sess_options=options,
                                   providers=[("DmlExecutionProvider", {"device_id": "0"})])
    session.disable_fallback()
    load_seconds = time.perf_counter() - begun
    actual_names = [item.name for item in session.get_inputs()]
    if set(actual_names) != set(expected_names):
        raise RuntimeError(f"Unexpected model inputs: {actual_names}")
    input_shapes = {item.name: item.shape for item in session.get_inputs()}
    after_load = gpu_memory()
    if after_load is not None:
        local_headroom = (after_load["local_budget_bytes"]
                          - after_load["local_process_usage_bytes"])
        if local_headroom < 256 * 1024**2:
            raise MemoryError("GPU model leaves less than 256 MiB local budget")
    results = []
    for index, feed in enumerate(inputs):
        if free_ram_gib() < args.min_free_gib:
            raise MemoryError("RAM floor reached before inference")
        begun = time.perf_counter()
        output = np.asarray(session.run(None, feed)[0], dtype=np.float32).copy()
        infer_seconds = time.perf_counter() - begun
        if output.shape != expected_output or not np.isfinite(output).all():
            raise RuntimeError(f"Invalid model output shape or values: {output.shape}")
        output_path = args.output_dir / f"{args.label}_{index:02d}.npy"
        with output_path.open("wb") as stream:
            np.save(stream, output, allow_pickle=False)
        results.append({"fixture": str(args.fixtures[index]),
                        "fixture_sha256": digest(args.fixtures[index]),
                        "output": str(output_path), "output_sha256": digest(output_path),
                        "infer_seconds": round(infer_seconds, 4),
                        "gpu_after_infer": gpu_memory()})
        print(f"trial=call-complete label={args.label} index={index + 1}/{len(inputs)} "
              f"seconds={infer_seconds:.2f}", flush=True)
    profile = Path(session.end_profiling())
    events = json.loads(profile.read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    for event in events:
        if event.get("cat") == "Node":
            provider = event.get("args", {}).get("provider", "unknown")
            counts[provider] = counts.get(provider, 0) + 1
    if counts.get("DmlExecutionProvider", 0) == 0:
        raise RuntimeError(f"No nodes ran on DirectML: {counts}")
    report = {"status": "passed", "kind": args.kind, "precision": args.precision,
              "model": str(args.model), "model_identity": model_identity,
              "load_seconds": round(load_seconds, 4),
              "input_shapes": input_shapes, "gpu_before": before,
              "gpu_after_load": after_load, "calls": results,
              "node_provider_counts": counts, "profile": str(profile)}
    (args.output_dir / f"{args.label}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")


def compare(first: Path, second: Path) -> dict:
    a = np.load(first, allow_pickle=False).astype(np.float64)
    b = np.load(second, allow_pickle=False).astype(np.float64)
    if a.shape != b.shape:
        raise RuntimeError(f"Output shapes differ: {a.shape} vs {b.shape}")
    delta = a - b
    rmse = math.sqrt(float(np.mean(delta * delta)))
    return {"rmse": rmse, "relative_rmse": rmse / max(
        math.sqrt(float(np.mean(a * a))), 1e-12),
            "max_abs_difference": float(np.max(np.abs(delta)))}


def run_phase(args: argparse.Namespace, kind: str, label: str,
              model: Path, fixtures: list[Path], precision: str = "fp32") -> dict:
    command = [str(args.gpu_python), str(Path(__file__).resolve()), "--worker",
               "--kind", kind, "--label", label, "--model", str(model),
               "--precision", precision, "--output-dir", str(args.output_dir),
               "--min-free-gib", str(args.min_free_gib), "--confirm-gpu-risk"]
    for fixture in fixtures:
        command.extend(("--fixtures", str(fixture)))
    log = args.output_dir / f"{label}.log"
    print(f"trial=phase-start name={label} calls={len(fixtures)}", flush=True)
    begun = time.perf_counter()
    with log.open("w", encoding="utf-8") as stream:
        try:
            process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                     timeout=args.phase_timeout_seconds, check=False)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"Phase {label} exceeded {args.phase_timeout_seconds}s; see {log}") from exc
    if process.returncode:
        raise RuntimeError(f"Phase {label} exited {process.returncode}; see {log}")
    report = json.loads((args.output_dir / f"{label}.json").read_text(encoding="utf-8"))
    report["phase_wall_seconds"] = round(time.perf_counter() - begun, 3)
    print(f"trial=phase-complete name={label} wall_seconds={report['phase_wall_seconds']}",
          flush=True)
    return report


def parent(args: argparse.Namespace) -> None:
    if not args.confirm_gpu_risk or not args.confirm_job_stopped:
        raise RuntimeError("Close Audacity and use both confirmation flags")
    if args.output_dir.exists():
        raise RuntimeError(f"Trial directory already exists: {args.output_dir}")
    work = args.work_dir
    conditioner = []
    diffusion = []
    references = []
    for index in (0, 1):
        prefix = work / f"channel_00.chunk_{index:05d}.after_ddim"
        conditioner.append(Path(str(prefix) + ".conditioner") / "fixture.npz")
        references.append(Path(str(prefix) + ".conditioner") / "condition.npy")
        diffusion.append(Path(str(prefix) + ".directml") / "fixture.npz")
    model_paths = {"conditioner": args.conditioner_model,
                   "fp16": args.fp16_model_dir / "ddpm.onnx",
                   "fp32": args.fp32_model_dir / "ddpm.onnx"}
    for path in [*conditioner, *diffusion, *references, *model_paths.values(),
                 args.gpu_python]:
        if not path.is_file():
            raise RuntimeError(f"Required input missing: {path}")
    plan = {"status": "planned", "production_modified": False,
            "work_dir": str(work), "output_dir": str(args.output_dir),
            "conditioner_fixtures": [str(path) for path in conditioner],
            "diffusion_fixtures": [str(path) for path in diffusion],
            "models": {key: str(value) for key, value in model_paths.items()},
            "phase_timeout_seconds": args.phase_timeout_seconds,
            "note": "Sequential one-call model reuse; no concurrent GPU models or production changes."}
    if args.dry_run:
        print(json.dumps(plan, indent=2), flush=True)
        return
    if free_ram_gib() < args.min_free_gib:
        raise MemoryError("Insufficient free RAM to begin trial")
    args.output_dir.mkdir(parents=True)
    report = dict(plan)
    report["status"] = "running"
    report["phases"] = {}
    path = args.output_dir / "report.json"
    def save() -> None:
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    save()
    try:
        for kind, model, fixtures in (("conditioner", model_paths["conditioner"], conditioner),
                                      ("ddpm", model_paths["fp32"], diffusion)):
            for index, fixture in enumerate(fixtures):
                label = f"{kind}_fresh_{index}"
                report["phases"][label] = run_phase(args, kind, label, model, [fixture])
                save()
            label = f"{kind}_reused"
            report["phases"][label] = run_phase(args, kind, label, model, fixtures)
            save()
            report[f"{kind}_reuse_comparisons"] = [compare(
                args.output_dir / f"{kind}_fresh_{index}_00.npy",
                args.output_dir / f"{kind}_reused_{index:02d}.npy")
                for index in (0, 1)]
            report[f"{kind}_reuse_numerically_close"] = all(
                item["relative_rmse"] < 0.002 and item["max_abs_difference"] < 0.05
                for item in report[f"{kind}_reuse_comparisons"])
            if kind == "conditioner":
                report["conditioner_vs_production"] = [compare(
                    references[index], args.output_dir / f"{kind}_reused_{index:02d}.npy")
                    for index in (0, 1)]
            fresh_total = sum(report["phases"][f"{kind}_fresh_{i}"]["phase_wall_seconds"]
                              for i in (0, 1))
            reused_total = report["phases"][label]["phase_wall_seconds"]
            report[f"{kind}_reuse_timing"] = {
                "fresh_wall_seconds": round(fresh_total, 3),
                "reused_wall_seconds": round(reused_total, 3),
                "fresh_over_reused": round(fresh_total / reused_total, 3),
                "fresh_model_load_seconds": round(sum(
                    report["phases"][f"{kind}_fresh_{i}"]["load_seconds"]
                    for i in (0, 1)), 3),
                "reused_model_load_seconds": report["phases"][label]["load_seconds"],
                "fresh_inference_seconds": round(sum(
                    report["phases"][f"{kind}_fresh_{i}"]["calls"][0]["infer_seconds"]
                    for i in (0, 1)), 3),
                "reused_inference_seconds": round(sum(
                    call["infer_seconds"] for call in report["phases"][label]["calls"]), 3),
                "wall_time_includes_process_start_and_model_hashing": True}
            save()
        # Same first saved input on both precisions; repeated calls measure warm performance.
        for precision in ("fp16", "fp32"):
            label = f"ddpm_{precision}_repeat"
            report["phases"][label] = run_phase(
                args, "ddpm", label, model_paths[precision], [diffusion[0]] * 3,
                precision)
            save()
        report["precision_one_call_comparison"] = compare(
            args.output_dir / "ddpm_fp16_repeat_00.npy",
            args.output_dir / "ddpm_fp32_repeat_00.npy")
        report["precision_timings"] = {
            precision: {
                "model_load_seconds": report["phases"][f"ddpm_{precision}_repeat"]["load_seconds"],
                "first_call_seconds": report["phases"][f"ddpm_{precision}_repeat"]["calls"][0]["infer_seconds"],
                "warm_call_mean_seconds": round(sum(
                    call["infer_seconds"] for call in
                    report["phases"][f"ddpm_{precision}_repeat"]["calls"][1:]) / 2, 4),
            } for precision in ("fp16", "fp32")
        }
        report["tail_window_check"] = {
            "last_chunk_seconds": args.tail_seconds,
            "fp32_model_input_shape": report["phases"]["ddpm_reused"]["input_shapes"]["x"],
            "status": "shape-inspection-only; shorter-window inference requires a separate validated graph",
        }
        report["status"] = "measured"
        save()
        print(json.dumps({"status": report["status"],
                          "conditioner_reuse": report["conditioner_reuse_timing"],
                          "ddpm_reuse": report["ddpm_reuse_timing"],
                          "precision_timings": report["precision_timings"],
                          "precision_one_call_comparison": report["precision_one_call_comparison"],
                          "report": str(path)}, indent=2), flush=True)
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        save()
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--kind", choices=("conditioner", "ddpm"))
    parser.add_argument("--label")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp32")
    parser.add_argument("--fixtures", action="append", type=Path, default=[])
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-python", type=Path)
    parser.add_argument("--conditioner-model", type=Path)
    parser.add_argument("--fp16-model-dir", type=Path)
    parser.add_argument("--fp32-model-dir", type=Path)
    parser.add_argument("--tail-seconds", type=float, default=0.24)
    parser.add_argument("--phase-timeout-seconds", type=int, default=300)
    parser.add_argument("--min-free-gib", type=float, default=4.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    parser.add_argument("--confirm-job-stopped", action="store_true")
    args = parser.parse_args()
    if args.min_free_gib < 3.5 or args.phase_timeout_seconds < 60:
        parser.error("RAM floor must be >=3.5 GiB and phase timeout >=60s")
    if args.worker:
        if not args.kind or not args.model or not args.label or not args.fixtures:
            parser.error("Worker requires kind, model, label, and fixtures")
        gpu_worker(args)
    else:
        if not all((args.work_dir, args.gpu_python, args.conditioner_model,
                    args.fp16_model_dir, args.fp32_model_dir)):
            parser.error("Parent requires work, GPU Python, conditioner, FP16, FP32 paths")
        parent(args)


if __name__ == "__main__":
    main()
