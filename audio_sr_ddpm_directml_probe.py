"""Opt-in, single-inference RX550 compatibility probe for the AudioSR DDPM.

Stages run separately so the OpenVINO reference uses the bridge Python and
the DirectML probe uses a clean onnxruntime-directml Python. No Audacity or
production checkpoint is modified. The GPU stage can still reset a driver;
only run it while no other GPU inference or Audacity job is active.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request


RELEASE = "models-fp16-v1.0"
BASE_URL = ("https://github.com/santiquiroz/port-audiosr-onnx/"
            f"releases/download/{RELEASE}/")
ASSETS = {
    "ddpm.onnx": (4_929_584, "065f25be2b01a1657ed3172d58bbb47eb5944dd6344d0323c5f9a7aa5a509552"),
    "ddpm.onnx.data": (516_164_096, "8252eed02bbb37da929bdd2bd62d6f56c90627339154676f20b83604eed62619"),
    "manifest.json": (4_344, "b638644e4d819ad5393fa82af4880781b1da511f30c8c84f441b69581dfa229c"),
}
LATENT_SHAPE = (1, 16, 64, 32)
TIMESTEP = 501


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_assets(folder: Path) -> dict:
    result = {}
    for name, (size, digest) in ASSETS.items():
        path = folder / name
        if not path.is_file() or path.stat().st_size != size or _sha256(path) != digest:
            raise RuntimeError(f"Missing or mismatched release asset: {path}")
        result[name] = {"size": size, "sha256": digest}
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("model") != "haoheliu/audiosr_basic" or manifest.get("precision") != "fp16":
        raise RuntimeError("Unexpected model identity or precision in release manifest")
    for name, (_, digest) in ASSETS.items():
        if name != "manifest.json" and manifest.get("sha256", {}).get(name) != digest:
            raise RuntimeError(f"Manifest digest disagrees for {name}")
    scale = float(manifest["scale_factor"])
    if not math.isfinite(scale) or not 0 < scale < 1:
        raise RuntimeError("Invalid conditioning scale_factor")
    return {"assets": result, "scale_factor": scale}


def short_window_validated(model_dir: Path, openvino_model: Path) -> tuple[bool, str]:
    """Require the exact FP16 graph and a matching 5.12s CPU/DML probe."""
    try:
        _verify_assets(model_dir)
        folder = model_dir.parent
        reference = json.loads((folder / "reference.json").read_text(encoding="utf-8"))
        gpu = json.loads((folder / "gpu_report.json").read_text(encoding="utf-8"))
        if (reference.get("status") != "reference_ready"
                or reference.get("shape") != list(LATENT_SHAPE)
                or Path(reference.get("model", "")).resolve() != openvino_model.resolve()):
            return False, "cpu-reference-mismatch"
        relative_rmse = float(gpu.get("relative_rmse_vs_openvino_cpu", 1))
        max_abs = float(gpu.get("max_abs_difference", 1))
        if (gpu.get("status") != "passed"
                or not math.isfinite(relative_rmse) or relative_rmse >= 0.02
                or not math.isfinite(max_abs) or max_abs >= 0.25
                or int(gpu.get("node_provider_counts", {}).get("DmlExecutionProvider", 0)) <= 0):
            return False, "gpu-probe-not-passed"
        return True, "validated-5.12-graph"
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, OverflowError) as exc:
        return False, f"validation-unavailable:{type(exc).__name__}"


def _prepare(folder: Path) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    missing = sum(size for name, (size, digest) in ASSETS.items()
                  if not (folder / name).is_file()
                  or (folder / name).stat().st_size != size)
    if shutil.disk_usage(folder).free < missing + 512 * 1024 * 1024:
        raise RuntimeError("Need at least 512 MiB free disk space beyond missing model assets")
    for name, (size, digest) in ASSETS.items():
        path = folder / name
        if path.is_file() and path.stat().st_size == size and _sha256(path) == digest:
            print(f"asset=verified name={name}", flush=True)
            continue
        temp = folder / (name + ".part")
        print(f"asset=download-start name={name} bytes={size}", flush=True)
        try:
            request = urllib.request.Request(BASE_URL + name,
                                             headers={"User-Agent": "OpenVINO-Bridge-DDPM-probe/1"})
            with urllib.request.urlopen(request, timeout=60) as source, temp.open("wb") as target:
                shutil.copyfileobj(source, target, 1024 * 1024)
            if temp.stat().st_size != size or _sha256(temp) != digest:
                raise RuntimeError(f"Downloaded asset failed size/SHA-256 check: {name}")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        print(f"asset=verified name={name}", flush=True)
    return _verify_assets(folder)


def _fixture():
    import numpy as np

    random = np.random.default_rng(7319)
    x = random.standard_normal(LATENT_SHAPE).astype(np.float32)
    cond = random.standard_normal(LATENT_SHAPE).astype(np.float32)
    return x, cond, np.asarray([TIMESTEP], dtype=np.int64)


def _reference(args: argparse.Namespace) -> dict:
    import numpy as np
    import openvino as ov
    from patch_audiosr_groupnorm import replace_groupnorm

    if not args.openvino_model.is_file():
        raise FileNotFoundError(args.openvino_model)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    x, cond, t = _fixture()
    model = ov.Core().read_model(str(args.openvino_model))
    model.reshape({model.input("x_noisy"): list(LATENT_SHAPE),
                   model.input("t"): [1],
                   model.input("cond"): list(LATENT_SHAPE)})
    lowered = replace_groupnorm(model)
    model.validate_nodes_and_infer_types()
    print(f"stage=cpu-compile lowered_groupnorm={len(lowered)}", flush=True)
    core = ov.Core()
    compiled = core.compile_model(
        model, "CPU", {ov.properties.inference_num_threads(): 1,
                       ov.properties.num_streams(): 1})
    started = time.perf_counter()
    output = np.asarray(compiled({"x_noisy": x, "t": t, "cond": cond})[
        compiled.output(0)]).copy()
    seconds = time.perf_counter() - started
    if output.shape != LATENT_SHAPE or not np.isfinite(output).all():
        raise RuntimeError(f"Invalid OpenVINO reference output: {output.shape}")
    np.savez_compressed(args.work_dir / "fixture.npz", x=x, cond=cond, t=t)
    np.save(args.work_dir / "reference.npy", output, allow_pickle=False)
    report = {"status": "reference_ready", "model": str(args.openvino_model),
              "shape": list(output.shape), "timestep": TIMESTEP,
              "inference_seconds": round(seconds, 3),
              "reference_sha256": _sha256(args.work_dir / "reference.npy")}
    (args.work_dir / "reference.json").write_text(json.dumps(report, indent=2) + "\n",
                                                   encoding="utf-8")
    return report


def _free_ram_gib() -> float:
    if os.name == "nt":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
                        ("total_physical", ctypes.c_ulonglong),
                        ("available_physical", ctypes.c_ulonglong),
                        ("total_page", ctypes.c_ulonglong),
                        ("available_page", ctypes.c_ulonglong),
                        ("total_virtual", ctypes.c_ulonglong),
                        ("available_virtual", ctypes.c_ulonglong),
                        ("available_extended_virtual", ctypes.c_ulonglong)]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("Could not read available physical RAM")
        return status.available_physical / (1024 ** 3)
    raise RuntimeError("This DirectML trial is Windows-only")


def _gpu_child(args: argparse.Namespace) -> int:
    import numpy as np
    import onnxruntime as ort

    if not args.confirm_gpu_risk:
        raise RuntimeError("GPU stage requires --confirm-gpu-risk")
    _verify_assets(args.model_dir)
    fixture_path = args.work_dir / "fixture.npz"
    with np.load(fixture_path, allow_pickle=False) as fixture:
        x, cond, t = (fixture[name].copy() for name in ("x", "cond", "t"))
    reference = np.load(args.work_dir / "reference.npy", allow_pickle=False)
    if x.shape != LATENT_SHAPE or cond.shape != LATENT_SHAPE or t.shape != (1,):
        raise RuntimeError("Invalid reference fixture shape")
    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("onnxruntime-directml provider is unavailable")
    scale = _verify_assets(args.model_dir)["scale_factor"]
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 1
    options.enable_profiling = True
    options.profile_file_prefix = str(args.work_dir / "dml_profile")
    print("stage=dml-session-create", flush=True)
    session = ort.InferenceSession(str(args.model_dir / "ddpm.onnx"),
                                   sess_options=options,
                                   providers=[("DmlExecutionProvider", {"device_id": "0"})])
    session.disable_fallback()
    names = [input_.name for input_ in session.get_inputs()]
    if names != ["x", "timesteps"]:
        raise RuntimeError(f"Unexpected ONNX inputs: {names}")
    combined = np.concatenate((x, cond * np.float32(scale)), axis=1)
    if combined.shape != (1, 32, 64, 32):
        raise RuntimeError("Unexpected DDPM concatenated input shape")
    print("stage=dml-inference-start", flush=True)
    started = time.perf_counter()
    output = session.run(None, {"x": combined, "timesteps": t})[0]
    seconds = time.perf_counter() - started
    profile_path = Path(session.end_profiling())
    events = json.loads(profile_path.read_text(encoding="utf-8"))
    providers = {}
    for event in events:
        if event.get("cat") == "Node":
            provider = event.get("args", {}).get("provider", "unknown")
            providers[provider] = providers.get(provider, 0) + 1
    if providers.get("DmlExecutionProvider", 0) == 0:
        raise RuntimeError(f"No profiled DirectML node executed; provider counts={providers}")
    if output.shape != reference.shape or not np.isfinite(output).all():
        raise RuntimeError(f"Invalid DirectML output: {output.shape}")
    delta = output.astype(np.float64) - reference.astype(np.float64)
    reference_rms = float(np.sqrt(np.mean(reference.astype(np.float64) ** 2)))
    rmse = float(np.sqrt(np.mean(delta ** 2)))
    relative_rmse = rmse / max(reference_rms, 1e-12)
    max_abs = float(np.max(np.abs(delta)))
    report = {"status": "measured", "gpu_inference_seconds": round(seconds, 3),
              "relative_rmse_vs_openvino_cpu": relative_rmse,
              "max_abs_difference": max_abs,
              "node_provider_counts": providers, "profile": str(profile_path),
              "note": "A single successful call does not prove long-job GPU stability."}
    reference_report = json.loads((args.work_dir / "reference.json").read_text(encoding="utf-8"))
    report["rough_cpu_to_gpu_inference_ratio"] = round(
        reference_report["inference_seconds"] / max(seconds, 1e-9), 3)
    # Be conservative: different exporters and fp16 math may disagree more than
    # same-graph CPU/DML runs. Report raw metrics even if this provisional gate fails.
    report["status"] = "passed" if relative_rmse < 0.02 and max_abs < 0.25 else "output_mismatch"
    (args.work_dir / "gpu_report.json").write_text(json.dumps(report, indent=2) + "\n",
                                                    encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["status"] == "passed" else 1


def _gpu_parent(args: argparse.Namespace) -> dict:
    if not args.confirm_gpu_risk:
        raise RuntimeError("GPU stage requires --confirm-gpu-risk")
    _verify_assets(args.model_dir)
    if not (args.work_dir / "reference.json").is_file():
        raise RuntimeError("Run --stage reference first")
    reference_report = json.loads((args.work_dir / "reference.json").read_text(encoding="utf-8"))
    if _sha256(args.work_dir / "reference.npy") != reference_report["reference_sha256"]:
        raise RuntimeError("Reference file changed after its CPU validation")
    if _free_ram_gib() < args.min_start_free_gib:
        raise RuntimeError(f"Need {args.min_start_free_gib:.1f} GiB free RAM before GPU probe")
    log_path = args.work_dir / "gpu_probe.log"
    command = [sys.executable, str(Path(__file__).resolve()), "--stage", "gpu-child",
               "--work-dir", str(args.work_dir), "--model-dir", str(args.model_dir),
               "--confirm-gpu-risk"]
    started = time.monotonic()
    next_heartbeat = started + 15.0
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   cwd=Path(__file__).parent)
        try:
            while process.poll() is None:
                elapsed = time.monotonic() - started
                if elapsed > args.timeout_seconds:
                    raise TimeoutError(f"Single DirectML probe exceeded {args.timeout_seconds:.0f} s")
                if _free_ram_gib() < args.min_running_free_gib:
                    raise RuntimeError(f"Free RAM fell below {args.min_running_free_gib:.1f} GiB")
                if time.monotonic() >= next_heartbeat:
                    print(f"probe=heartbeat elapsed_seconds={elapsed:.0f} "
                          f"free_ram_gib={_free_ram_gib():.2f} log={log_path}", flush=True)
                    next_heartbeat = time.monotonic() + 15.0
                time.sleep(1)
        finally:
            if process.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                                   capture_output=True, timeout=15, check=False)
                else:
                    process.kill()
                process.wait(timeout=15)
    if process.returncode != 0 or not (args.work_dir / "gpu_report.json").is_file():
        raise RuntimeError(f"DirectML child exited {process.returncode}; see {log_path}")
    return json.loads((args.work_dir / "gpu_report.json").read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "reference", "gpu", "gpu-child"),
                        required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--openvino-model", type=Path)
    parser.add_argument("--timeout-seconds", type=float, default=240)
    parser.add_argument("--min-start-free-gib", type=float, default=7)
    parser.add_argument("--min-running-free-gib", type=float, default=3.5)
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    args.model_dir = args.model_dir or args.work_dir / "model-fp16"
    if args.stage == "reference" and args.openvino_model is None:
        parser.error("--stage reference requires --openvino-model")
    if not all(math.isfinite(v) and v > 0 for v in
               (args.timeout_seconds, args.min_start_free_gib, args.min_running_free_gib)):
        parser.error("Timeout and RAM guards must be finite and positive")
    try:
        if args.stage == "prepare":
            result = _prepare(args.model_dir)
        elif args.stage == "reference":
            result = _reference(args)
        elif args.stage == "gpu":
            result = _gpu_parent(args)
        else:
            return _gpu_child(args)
        print(json.dumps(result, indent=2), flush=True)
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, TimeoutError) as error:
        print(f"probe=failed stage={args.stage} type={type(error).__name__} "
              f"detail={error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
