"""Opt-in FP32 AudioSR DDPM compatibility test, separate from Audacity.

Stages: prepare downloads the published FP32 DDPM graph and checks its release
manifest; cpu compares one call with the saved OpenVINO fixture; gpu probes the
same call on DirectML in a monitored child. No production config is changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

import numpy as np

from audio_sr_ddpm_directml_probe import _free_ram_gib


API = "https://api.github.com/repos/santiquiroz/port-audiosr-onnx/releases/tags/models-v1.0"
FILES = ("manifest.json", "ddpm.onnx", "ddpm.onnx.data")
# The FP32 release manifest predates its own hash table. These are its source
# graph hashes recorded by the independently verified FP16 release manifest.
FP32_GRAPH_ASSETS = {
    "ddpm.onnx": (5_134_941, "e628b9af14425806ef3b5899dda910bbe414a46d12e46989a290acdfde60a81a"),
    "ddpm.onnx.data": (1_032_781_824, "290cee7bc4123c0c59244dc2d2d437e034d0f5dd085a26e2b2739b739fa90971"),
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def release_assets() -> dict:
    request = urllib.request.Request(API, headers={"User-Agent": "OpenVINO-Bridge-FP32-trial/1"})
    with urllib.request.urlopen(request, timeout=30) as response:
        release = json.load(response)
    assets = {item["name"]: item for item in release["assets"] if item["name"] in FILES}
    if set(assets) != set(FILES):
        raise RuntimeError(f"FP32 release is missing DDPM assets: {set(FILES) - set(assets)}")
    if release["tag_name"] != "models-v1.0":
        raise RuntimeError("Unexpected model release tag")
    return assets


def prepare(folder: Path) -> dict:
    assets = release_assets()
    folder.mkdir(parents=True, exist_ok=True)
    needed = sum(item["size"] for name, item in assets.items()
                 if not (folder / name).is_file() or (folder / name).stat().st_size != item["size"])
    if shutil.disk_usage(folder).free < needed + 512 * 1024 * 1024:
        raise RuntimeError("Insufficient disk space for FP32 graph and 512 MiB reserve")
    for name in FILES:
        item = assets[name]
        path = folder / name
        expected = (item.get("digest") or "").removeprefix("sha256:")
        if path.is_file() and path.stat().st_size == item["size"]:
            if not expected or digest(path) == expected:
                print(f"asset=present name={name}", flush=True)
                continue
        pending = folder / (name + ".part")
        print(f"asset=download name={name} size_bytes={item['size']}", flush=True)
        request = urllib.request.Request(item["browser_download_url"],
                                         headers={"User-Agent": "OpenVINO-Bridge-FP32-trial/1"})
        with urllib.request.urlopen(request, timeout=90) as source, pending.open("wb") as target:
            shutil.copyfileobj(source, target, 1024 * 1024)
        if pending.stat().st_size != item["size"] or (expected and digest(pending) != expected):
            raise RuntimeError(f"FP32 release asset failed size/hash check: {name}")
        pending.replace(path)
    manifest = verify(folder)
    return {"status": "prepared", "model_dir": str(folder),
            "precision": "fp32",
            "assets": {name: {"bytes": assets[name]["size"],
                              "sha256": digest(folder / name)} for name in FILES}}


def verify(folder: Path) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("model") != "haoheliu/audiosr_basic":
        raise RuntimeError("FP32 model identity mismatch")
    if (manifest.get("precision") or "fp32") not in ("fp32", "float32"):
        raise RuntimeError("This is not the FP32 release")
    if not set(FP32_GRAPH_ASSETS).issubset(set(manifest.get("required_files", []))):
        raise RuntimeError("FP32 release manifest does not list the expected DDPM graph")
    for name, (size, expected) in FP32_GRAPH_ASSETS.items():
        path = folder / name
        if not path.is_file() or path.stat().st_size != size or digest(path) != expected:
            raise RuntimeError(f"FP32 asset failed pinned source SHA-256: {name}")
    return manifest


def one_call(args: argparse.Namespace, provider: str) -> dict:
    import onnxruntime as ort
    from audio_sr_gpu_memory import query_video_memory

    manifest = verify(args.model_dir)
    with np.load(args.fixture_dir / "fixture.npz", allow_pickle=False) as fixture:
        x, cond, t = (fixture[name].copy() for name in ("x", "cond", "t"))
    reference = np.load(args.fixture_dir / "reference.npy", allow_pickle=False)
    if x.shape != (1, 16, 64, 32) or cond.shape != x.shape or t.shape != (1,):
        raise RuntimeError("Unexpected saved DDPM fixture shape")
    if _free_ram_gib() < args.min_free_ram_gib:
        raise RuntimeError("Free system RAM below probe floor")
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 1
    options.enable_profiling = True
    options.profile_file_prefix = str(args.output_dir / (provider.lower() + "_profile"))
    providers = [provider]
    if provider == "DmlExecutionProvider":
        if not args.confirm_gpu_risk or not args.confirm_job_stopped:
            raise RuntimeError("GPU probe requires --confirm-gpu-risk and --confirm-job-stopped")
        providers = [(provider, {"device_id": "0"})]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    before = query_video_memory() if provider == "DmlExecutionProvider" else None
    started = time.perf_counter()
    session = ort.InferenceSession(str(args.model_dir / "ddpm.onnx"),
                                   sess_options=options, providers=providers)
    session.disable_fallback()
    load_seconds = time.perf_counter() - started
    after_load = query_video_memory() if before else None
    local_headroom = (after_load["local_budget_bytes"] - after_load["local_process_usage_bytes"]
                      if after_load else None)
    shared_headroom = (after_load["nonlocal_budget_bytes"] - after_load["nonlocal_process_usage_bytes"]
                       if after_load else None)
    if (after_load and local_headroom < 256 * 1024**2
            and shared_headroom < 1024**3):
        raise MemoryError("FP32 model leaves too little local and shared GPU budget")
    memory_mode = ("shared-memory-likely" if after_load and local_headroom < 256 * 1024**2
                   else "local-budget-available" if after_load else None)
    combined = np.ascontiguousarray(np.concatenate(
        (x, cond * np.float32(manifest["scale_factor"])), axis=1))
    started = time.perf_counter()
    output = np.asarray(session.run(None, {"x": combined, "timesteps": t})[0]).copy()
    infer_seconds = time.perf_counter() - started
    after_infer = query_video_memory() if before else None
    profile_path = session.end_profiling()
    events = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    counts = {}
    for event in events:
        if event.get("cat") == "Node":
            key = event.get("args", {}).get("provider", "unknown")
            counts[key] = counts.get(key, 0) + 1
    if counts.get(provider, 0) == 0 or output.shape != reference.shape or not np.isfinite(output).all():
        raise RuntimeError(f"Invalid {provider} DDPM result or provider fallback: {counts}")
    delta = output.astype(np.float64) - reference.astype(np.float64)
    rmse = float(np.sqrt(np.mean(delta**2)))
    result = {"status": "passed", "provider": provider, "production_modified": False,
              "model_load_seconds": round(load_seconds, 3),
              "inference_seconds": round(infer_seconds, 3),
              "relative_rmse_vs_openvino_cpu": rmse / max(
                  float(np.sqrt(np.mean(reference.astype(np.float64)**2))), 1e-12),
              "max_abs_difference": float(np.max(np.abs(delta))),
              "node_provider_counts": counts, "gpu_memory_before": before,
              "gpu_memory_after_load": after_load, "gpu_memory_after_infer": after_infer,
              "memory_mode": memory_mode,
              "profile": profile_path}
    if before and (args.output_dir / "cpu.npy").is_file():
        cpu_output = np.load(args.output_dir / "cpu.npy", allow_pickle=False)
        if cpu_output.shape != output.shape or not np.isfinite(cpu_output).all():
            raise RuntimeError("Saved FP32 CPU output is invalid")
        cpu_delta = output.astype(np.float64) - cpu_output.astype(np.float64)
        cpu_rmse = float(np.sqrt(np.mean(cpu_delta**2)))
        result["gpu_vs_fp32_cpu"] = {
            "relative_rmse": cpu_rmse / max(
                float(np.sqrt(np.mean(cpu_output.astype(np.float64)**2))), 1e-12),
            "max_abs_difference": float(np.max(np.abs(cpu_delta))),
        }
    np.save(args.output_dir / ("gpu.npy" if before else "cpu.npy"), output,
            allow_pickle=False)
    (args.output_dir / ("gpu_report.json" if before else "cpu_report.json")).write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def gpu_parent(args: argparse.Namespace) -> dict:
    if not args.confirm_gpu_risk or not args.confirm_job_stopped:
        raise RuntimeError("GPU probe requires --confirm-gpu-risk and --confirm-job-stopped")
    log = args.output_dir / "gpu.log"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(Path(__file__).resolve()), "--stage", "gpu-child",
               "--model-dir", str(args.model_dir), "--fixture-dir", str(args.fixture_dir),
               "--output-dir", str(args.output_dir), "--min-free-ram-gib",
               str(args.min_free_ram_gib), "--confirm-gpu-risk", "--confirm-job-stopped"]
    start = time.monotonic()
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                if time.monotonic() - start > args.timeout_seconds:
                    raise TimeoutError("FP32 GPU probe timed out")
                if _free_ram_gib() < args.min_running_ram_gib:
                    raise MemoryError("FP32 GPU probe exhausted system RAM reserve")
                time.sleep(1)
        finally:
            if process.poll() is None:
                subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                               capture_output=True, timeout=15, check=False)
                process.wait(timeout=15)
    if process.returncode:
        raise RuntimeError(f"FP32 GPU worker exited {process.returncode}; see {log}")
    return json.loads((args.output_dir / "gpu_report.json").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("prepare", "cpu", "gpu", "gpu-child"))
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--fixture-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--timeout-seconds", type=float, default=240)
    parser.add_argument("--min-free-ram-gib", type=float, default=6.0)
    parser.add_argument("--min-running-ram-gib", type=float, default=3.5)
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    parser.add_argument("--confirm-job-stopped", action="store_true")
    args = parser.parse_args()
    if args.stage != "prepare" and (args.fixture_dir is None or args.output_dir is None):
        parser.error("Inference stages require --fixture-dir and --output-dir")
    if args.stage == "prepare":
        result = prepare(args.model_dir)
    elif args.stage == "cpu":
        result = one_call(args, "CPUExecutionProvider")
    elif args.stage == "gpu":
        result = gpu_parent(args)
    else:
        result = one_call(args, "DmlExecutionProvider")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
