"""Isolated ONNX conditioner CPU/DirectML test with identical explicit noise."""

from __future__ import annotations
import experiment_paths

import argparse
import json
import os
from pathlib import Path
import shutil
import time
import urllib.request

import numpy as np

from audio_sr_ddim_trajectory_trial import _atomic_json, _atomic_npy, _compare, _hash
from audio_sr_ddpm_directml_probe import _free_ram_gib


GRAPH_SHA256 = "f84279cfa0ed31a025b3a3bf9e0fb725d87a91a88d12c30d3b2e05b6ec604949"
GRAPH_URL = ("https://github.com/santiquiroz/port-audiosr-onnx/"
             "releases/download/models-v1.0/vae_feature_extract.onnx")
MEL_SHAPE = (1, 1, 512, 256)
NOISE_SHAPE = (1, 16, 64, 32)


def prepare(args) -> dict:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.model_dir / "vae_feature_extract.onnx"
    if not model_path.is_file() or _hash(model_path) != GRAPH_SHA256:
        if shutil.disk_usage(args.model_dir).free < 1024**3:
            raise RuntimeError("Need at least 1 GiB free disk before downloading the conditioner graph")
        pending = model_path.with_name(model_path.name + ".part")
        request = urllib.request.Request(GRAPH_URL, headers={"User-Agent": "OpenVINO-Bridge-conditioner-trial/1"})
        print(f"asset=download url={GRAPH_URL}", flush=True)
        with urllib.request.urlopen(request, timeout=90) as response, pending.open("wb") as target:
            shutil.copyfileobj(response, target, 1024 * 1024)
        if _hash(pending) != GRAPH_SHA256:
            raise RuntimeError("Downloaded conditioner graph failed pinned SHA-256")
        os.replace(pending, model_path)
    with np.load(args.fixture_dir / "fixture.npz", allow_pickle=False) as fixture:
        mel = fixture["lowpass_mel"].copy()
    if mel.shape != (512, 256) or not np.isfinite(mel).all():
        raise RuntimeError("Invalid saved lowpass mel")
    fixture_path = args.output_dir / "conditioner_fixture.npz"
    rng = np.random.default_rng(932_189)
    noise = rng.standard_normal(NOISE_SHAPE).astype(np.float32)
    from audio_sr_ddim_trajectory_trial import _atomic_npz
    if fixture_path.is_file():
        with np.load(fixture_path, allow_pickle=False) as prior:
            if not np.array_equal(prior["mel"], mel[None, None]) or not np.array_equal(prior["noise"], noise):
                raise RuntimeError("Existing conditioner fixture differs")
    else:
        _atomic_npz(fixture_path, mel=np.ascontiguousarray(mel[None, None]), noise=noise)
    return {"status": "prepared", "production_modified": False,
            "graph_sha256": GRAPH_SHA256, "fixture_sha256": _hash(fixture_path),
            "model": str(model_path), "fixture": str(fixture_path)}


def infer(args, provider: str) -> dict:
    import onnxruntime as ort

    from audio_sr_gpu_memory import query_video_memory

    model_path = args.model_dir / "vae_feature_extract.onnx"
    if _hash(model_path) != GRAPH_SHA256:
        raise RuntimeError("Conditioner model checksum mismatch")
    if provider == "DmlExecutionProvider" and not args.confirm_gpu_risk:
        raise RuntimeError("GPU conditioner requires --confirm-gpu-risk")
    if _free_ram_gib() < args.min_free_gib:
        raise RuntimeError("Insufficient free system RAM for conditioner test")
    with np.load(args.output_dir / "conditioner_fixture.npz", allow_pickle=False) as fixture:
        mel, noise = fixture["mel"].copy(), fixture["noise"].copy()
    if mel.shape != MEL_SHAPE or noise.shape != NOISE_SHAPE:
        raise RuntimeError("Invalid explicit-noise conditioner fixture")
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 1
    options.enable_profiling = True
    options.profile_file_prefix = str(args.output_dir / provider.lower())
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"{provider} is unavailable: {ort.get_available_providers()}")
    providers = ([("DmlExecutionProvider", {"device_id": "0"})]
                 if provider == "DmlExecutionProvider" else [provider])
    before = query_video_memory() if provider == "DmlExecutionProvider" else None
    started = time.perf_counter()
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
    session.disable_fallback()
    load_seconds = time.perf_counter() - started
    inputs = session.get_inputs()
    names = [item.name for item in inputs]
    # The published graph exposes two tensors, but batch/frame dimensions can
    # be symbolic. Use the named inputs and verify their resulting outputs.
    feeds = {}
    for item in inputs:
        name = item.name.lower()
        channels = item.shape[1] if len(item.shape) == 4 else None
        if "mel" in name or channels == 1:
            feeds[item.name] = mel
        elif "noise" in name or channels == 16:
            feeds[item.name] = noise
    if len(feeds) != 2 or len(inputs) != 2:
        raise RuntimeError(f"Unexpected conditioner inputs: {[(i.name, i.shape) for i in inputs]}")
    after_load = query_video_memory() if before else None
    if after_load and (after_load["local_budget_bytes"] - after_load["local_process_usage_bytes"] < 256*1024**2
                       and after_load["nonlocal_budget_bytes"] - after_load["nonlocal_process_usage_bytes"] < 1024**3):
        raise MemoryError("Conditioner graph leaves too little GPU memory budget")
    begun = time.perf_counter()
    output = np.asarray(session.run(None, feeds)[0]).copy()
    seconds = time.perf_counter() - begun
    if output.shape != NOISE_SHAPE or not np.isfinite(output).all():
        raise RuntimeError(f"Invalid conditioner output: {output.shape}")
    after_infer = query_video_memory() if before else None
    profile = session.end_profiling()
    events = json.loads(Path(profile).read_text(encoding="utf-8"))
    counts = {}
    for event in events:
        if event.get("cat") == "Node":
            key = event.get("args", {}).get("provider", "unknown")
            counts[key] = counts.get(key, 0) + 1
    if counts.get(provider, 0) == 0:
        raise RuntimeError(f"No nodes ran on {provider}: {counts}")
    label = "gpu" if provider == "DmlExecutionProvider" else "cpu"
    path = args.output_dir / f"conditioner_{label}.npy"
    _atomic_npy(path, output.astype(np.float32))
    result = {"status": "passed", "production_modified": False,
              "provider": provider, "model_sha256": GRAPH_SHA256,
              "fixture_sha256": _hash(args.output_dir / "conditioner_fixture.npz"),
              "input_names": names, "model_load_seconds": round(load_seconds, 3),
              "inference_seconds": round(seconds, 3), "node_provider_counts": counts,
              "gpu_memory_before": before, "gpu_memory_after_load": after_load,
              "gpu_memory_after_infer": after_infer, "profile": profile,
              "output": str(path)}
    _atomic_json(args.output_dir / f"conditioner_{label}.json", result)
    return result


def compare(args) -> dict:
    cpu_report = json.loads((args.output_dir / "conditioner_cpu.json").read_text(encoding="utf-8"))
    gpu_report = json.loads((args.output_dir / "conditioner_gpu.json").read_text(encoding="utf-8"))
    if (cpu_report.get("status") != "passed" or gpu_report.get("status") != "passed"
            or cpu_report["fixture_sha256"] != gpu_report["fixture_sha256"]):
        raise RuntimeError("CPU and GPU conditioner runs do not share a verified fixture")
    cpu = np.load(args.output_dir / "conditioner_cpu.npy", allow_pickle=False)
    gpu = np.load(args.output_dir / "conditioner_gpu.npy", allow_pickle=False)
    if cpu.shape != NOISE_SHAPE or gpu.shape != NOISE_SHAPE or not np.isfinite(cpu).all() or not np.isfinite(gpu).all():
        raise RuntimeError("Invalid saved conditioner output")
    result = {"status": "passed", "production_modified": False,
              "cpu_vs_gpu": _compare(gpu, cpu),
              "cpu_model_load_seconds": cpu_report["model_load_seconds"],
              "gpu_model_load_seconds": gpu_report["model_load_seconds"],
              "cpu_inference_seconds": cpu_report["inference_seconds"],
              "gpu_inference_seconds": gpu_report["inference_seconds"],
              "gpu_node_provider_counts": gpu_report["node_provider_counts"],
              "note": "CPU and GPU received exactly the same explicit noise and mel. The previously saved OpenVINO conditioner output used hidden RandomUniform noise, so it cannot serve as an exact numerical reference for these outputs. No production effect was changed."}
    _atomic_json(args.output_dir / "conditioner_comparison.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "cpu", "gpu", "compare"), required=True)
    parser.add_argument("--fixture-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-free-gib", type=float, default=3.5)
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {"prepare": prepare, "cpu": lambda a: infer(a, "CPUExecutionProvider"),
              "gpu": lambda a: infer(a, "DmlExecutionProvider"),
              "compare": compare}[args.stage](args)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
