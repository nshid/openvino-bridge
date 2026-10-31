"""Read-only AudioSR tail fixture probe for shorter DirectML tensor shapes.

This is a feasibility test, not a complete shortened-window AudioSR result.
Each GPU stage runs in its own bounded process and writes only to trial output.
"""

from __future__ import annotations
import experiment_paths

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gpu_memory() -> dict | None:
    from audio_sr_gpu_memory import query_video_memory
    try:
        return query_video_memory()
    except (OSError, RuntimeError, ValueError):
        return None


def worker(args: argparse.Namespace) -> None:
    import onnxruntime as ort
    from audio_sr_ddpm_directml_probe import _free_ram_gib

    if not args.confirm_gpu_risk:
        raise RuntimeError("GPU shape probe requires --confirm-gpu-risk")
    if _free_ram_gib() < args.min_free_gib:
        raise MemoryError("Insufficient free RAM before GPU shape probe")
    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("DirectML execution provider unavailable")
    if args.stage == "conditioner":
        from audio_sr_directml_conditioner_worker import MODEL_SHA256
        if sha256(args.model) != MODEL_SHA256:
            raise RuntimeError("Conditioner model SHA-256 mismatch")
        with np.load(args.fixture, allow_pickle=False) as packed:
            mel = packed["mel"].copy()
            noise = packed["noise"].copy()
        if (mel.shape != (1, 1, 512, 256) or noise.shape != (1, 16, 64, 32)
                or mel.dtype != np.float32 or noise.dtype != np.float32):
            raise RuntimeError("Unexpected full-window conditioner fixture")
        feed = {"mel": np.ascontiguousarray(mel[:, :, :args.frames, :]),
                "noise": np.ascontiguousarray(noise[:, :, :args.frames // 8, :])}
        expected = (1, 16, args.frames // 8, 32)
        model_identity = MODEL_SHA256
    else:
        from audio_sr_fp32_ddpm_probe import FP32_GRAPH_ASSETS, verify
        manifest = verify(args.model.parent)
        scale = np.float32(manifest["scale_factor"])
        model_identity = FP32_GRAPH_ASSETS["ddpm.onnx.data"][1]
        with np.load(args.fixture, allow_pickle=False) as packed:
            start = packed["start"].copy()
            times = packed["times"].copy()
        cond = np.load(args.condition, allow_pickle=False)
        expected = (1, 16, args.frames // 8, 32)
        if (start.shape != (1, 16, 64, 32) or cond.shape != expected
                or start.dtype != np.float32 or cond.dtype != np.float32
                or not len(times)):
            raise RuntimeError("Unexpected tail DDPM fixture or shorter conditioner output")
        feed = {"x": np.ascontiguousarray(np.concatenate(
            (start[:, :, :args.frames // 8, :], cond * scale), axis=1)),
            "timesteps": np.asarray([times[-1]], dtype=np.int64)}
    if any(not np.isfinite(value).all() for value in feed.values()):
        raise RuntimeError("Non-finite shape-probe input")
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 1
    options.enable_profiling = True
    options.profile_file_prefix = str(args.output.with_suffix(""))
    began = time.perf_counter()
    session = ort.InferenceSession(str(args.model), sess_options=options,
                                   providers=[("DmlExecutionProvider", {"device_id": "0"})])
    session.disable_fallback()
    load_seconds = time.perf_counter() - began
    after_load = gpu_memory()
    if after_load is not None and (after_load["local_budget_bytes"]
                                   - after_load["local_process_usage_bytes"] < 256 * 1024**2):
        raise MemoryError("Less than 256 MiB local GPU budget after model load")
    inputs = {item.name: item.shape for item in session.get_inputs()}
    if set(inputs) != set(feed):
        raise RuntimeError(f"Model input names differ from fixture: {inputs}")
    began = time.perf_counter()
    result = np.asarray(session.run(None, feed)[0]).astype(np.float32, copy=True)
    inference_seconds = time.perf_counter() - began
    if result.shape != expected or not np.isfinite(result).all():
        raise RuntimeError(f"Unexpected output: {result.shape}")
    profile = Path(session.end_profiling())
    counts: dict[str, int] = {}
    for event in json.loads(profile.read_text(encoding="utf-8")):
        if event.get("cat") == "Node":
            provider = event.get("args", {}).get("provider", "unknown")
            counts[provider] = counts.get(provider, 0) + 1
    if not counts.get("DmlExecutionProvider"):
        raise RuntimeError(f"No nodes executed on DirectML: {counts}")
    with args.output.open("wb") as stream:
        np.save(stream, result, allow_pickle=False)
    report = {"status": "shape_call_passed", "stage": args.stage,
              "frames": args.frames, "output_shape": list(result.shape),
              "model_sha256": model_identity, "fixture_sha256": sha256(args.fixture),
              "output_sha256": sha256(args.output),
              "model_load_seconds": round(load_seconds, 4),
              "inference_seconds": round(inference_seconds, 4),
              "input_shapes": inputs, "node_provider_counts": counts,
              "gpu_after_load": after_load, "gpu_after_infer": gpu_memory(),
              "profile": str(profile)}
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")


def parent(args: argparse.Namespace) -> None:
    if not args.confirm_gpu_risk or not args.confirm_job_stopped:
        raise RuntimeError("Close Audacity and use both confirmation flags")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a fresh trial directory: {args.output_dir}")
    tail = args.work_dir / "channel_00.chunk_00002.after_ddim"
    conditioner_fixture = Path(str(tail) + ".conditioner") / "fixture.npz"
    ddpm_fixture = Path(str(tail) + ".directml") / "fixture.npz"
    full_condition = Path(str(tail) + ".conditioner") / "condition.npy"
    paths = (conditioner_fixture, ddpm_fixture, full_condition,
             args.conditioner_model, args.fp32_model_dir / "ddpm.onnx", args.gpu_python)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    plan = {"status": "planned", "production_modified": False,
            "source": str(tail), "output_dir": str(args.output_dir),
            "frames_to_probe": [256, 128],
            "scope": "Short-shape conditioner and one DDPM call only; not decoded audio quality"}
    if args.dry_run:
        print(json.dumps(plan, indent=2), flush=True)
        return
    args.output_dir.mkdir(parents=True)
    report = dict(plan, status="running", shapes={})
    report_path = args.output_dir / "report.json"
    def save() -> None:
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    save()
    for frames in (256, 128):
        shape_report = {}
        report["shapes"][str(frames)] = shape_report
        for stage, fixture, model in (
            ("conditioner", conditioner_fixture, args.conditioner_model),
            ("ddpm", ddpm_fixture, args.fp32_model_dir / "ddpm.onnx"),
        ):
            name = f"{frames}_{stage}"
            output = args.output_dir / f"{name}.npy"
            command = [str(args.gpu_python), str(Path(__file__).resolve()),
                       "--worker", "--stage", stage, "--frames", str(frames),
                       "--fixture", str(fixture), "--model", str(model),
                       "--output", str(output), "--min-free-gib", str(args.min_free_gib),
                       "--confirm-gpu-risk"]
            if stage == "ddpm":
                command.extend(("--condition", str(args.output_dir / f"{frames}_conditioner.npy")))
            log = args.output_dir / f"{name}.log"
            print(f"probe=stage-start frames={frames} stage={stage}", flush=True)
            with log.open("w", encoding="utf-8") as stream:
                try:
                    process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                             timeout=args.timeout_seconds, check=False)
                    error = None if process.returncode == 0 else f"exit-{process.returncode}"
                except subprocess.TimeoutExpired:
                    error = "timeout"
            if error:
                shape_report[stage] = {"status": "failed", "reason": error, "log": str(log)}
                print(f"probe=stage-failed frames={frames} stage={stage} reason={error} log={log}",
                      flush=True)
                save()
                break
            shape_report[stage] = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
            print(f"probe=stage-passed frames={frames} stage={stage} "
                  f"seconds={shape_report[stage]['inference_seconds']}", flush=True)
            save()
        if shape_report.get("conditioner", {}).get("status") == "shape_call_passed":
            # Context-dependent outputs need not match the padded-window reference.
            candidate = np.load(args.output_dir / f"{frames}_conditioner.npy", allow_pickle=False)
            full = np.load(full_condition, allow_pickle=False)
            reference = full[:, :, :frames // 8, :]
            delta = candidate.astype(np.float64) - reference.astype(np.float64)
            rmse = float(np.sqrt(np.mean(delta * delta)))
            shape_report["vs_padded_conditioner_crop"] = {
                "relative_rmse": rmse / max(float(np.sqrt(np.mean(
                    reference.astype(np.float64) ** 2))), 1e-12),
                "not_an_equivalence_test": True}
            save()
    report["status"] = "shape_probe_complete"
    report["next_gate"] = "Full shortened DDIM, GPU VAE, vocoder and final WAV/overlap validation"
    save()
    print(json.dumps({"status": report["status"], "shapes": {
        key: {stage: value.get("status") for stage, value in stages.items()
              if stage in ("conditioner", "ddpm")}
        for key, stages in report["shapes"].items()}, "report": str(report_path)},
        indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--stage", choices=("conditioner", "ddpm"))
    parser.add_argument("--frames", type=int)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--condition", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--conditioner-model", type=Path)
    parser.add_argument("--fp32-model-dir", type=Path)
    parser.add_argument("--gpu-python", type=Path)
    parser.add_argument("--timeout-seconds", type=int, default=180)
    parser.add_argument("--min-free-gib", type=float, default=4.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    parser.add_argument("--confirm-job-stopped", action="store_true")
    args = parser.parse_args()
    if args.min_free_gib < 3.5 or args.timeout_seconds < 30:
        parser.error("RAM floor must be >=3.5 GiB and timeout >=30 seconds")
    if args.worker:
        if args.frames not in (128, 256) or not args.stage or not args.fixture or not args.model or not args.output:
            parser.error("Worker requires stage, 128/256 frames, fixture, model, output")
        if args.stage == "ddpm" and not args.condition:
            parser.error("DDPM worker requires conditioner output")
        worker(args)
    else:
        if not all((args.work_dir, args.output_dir, args.conditioner_model,
                    args.fp32_model_dir, args.gpu_python)):
            parser.error("Parent requires work directory, models, GPU Python and output directory")
        parent(args)


if __name__ == "__main__":
    main()
