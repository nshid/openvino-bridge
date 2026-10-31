"""One isolated AudioSR ONNX conditioner call with explicit, checkpointed noise."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from audio_sr_ddpm_directml_probe import _free_ram_gib


MODEL_SHA256 = "f84279cfa0ed31a025b3a3bf9e0fb725d87a91a88d12c30d3b2e05b6ec604949"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(pending, path)


def _open_session(args, profile_enabled: bool = True):
    import onnxruntime as ort
    from audio_sr_gpu_memory import query_video_memory

    provider = "DmlExecutionProvider" if args.provider == "gpu" else "CPUExecutionProvider"
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"{provider} unavailable: {ort.get_available_providers()}")
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 1
    options.enable_profiling = profile_enabled
    if profile_enabled:
        options.profile_file_prefix = str(args.output.parent / f"conditioner_{args.provider}")
    providers = ([(provider, {"device_id": "0"})] if args.provider == "gpu" else [provider])
    started = time.perf_counter()
    session = ort.InferenceSession(str(args.model), sess_options=options, providers=providers)
    session.disable_fallback()
    names = [item.name for item in session.get_inputs()]
    if set(names) != {"mel", "noise"}:
        raise RuntimeError(f"Unexpected conditioner input names: {names}")
    load_seconds = time.perf_counter() - started
    gpu_after_load = query_video_memory() if args.provider == "gpu" else None
    if gpu_after_load and (gpu_after_load["local_budget_bytes"] - gpu_after_load["local_process_usage_bytes"] < 256 * 1024**2
                           and gpu_after_load["nonlocal_budget_bytes"] - gpu_after_load["nonlocal_process_usage_bytes"] < 1024**3):
        raise MemoryError("Conditioner model leaves too little GPU memory budget")
    print(f"stage=conditioner-model-ready provider={provider} seconds={load_seconds:.2f}", flush=True)
    return session, provider, load_seconds, gpu_after_load


def run(args, session_bundle=None, finish_profile: bool = True,
        model_verified: bool = False) -> None:
    from audio_sr_gpu_memory import query_video_memory

    if args.provider == "gpu" and not args.confirm_gpu_risk:
        raise RuntimeError("DirectML conditioner requires --confirm-gpu-risk")
    if _free_ram_gib() < args.min_free_gib:
        raise MemoryError("RAM below conditioner model-load floor")
    if not model_verified and _sha256(args.model) != MODEL_SHA256:
        raise RuntimeError("ONNX conditioner model failed pinned SHA-256")
    with np.load(args.fixture, allow_pickle=False) as fixture:
        mel, noise = fixture["mel"].copy(), fixture["noise"].copy()
    frames = mel.shape[2] if mel.ndim == 4 else 0
    shape = (1, 16, frames // 8, 32)
    supported_frames = (128, 256) if getattr(args, "allow_short_tail", False) and args.provider == "gpu" else (512, 1024)
    if (frames not in supported_frames or mel.shape != (1, 1, frames, 256)
            or noise.shape != shape or mel.dtype != np.float32
            or noise.dtype != np.float32 or not np.isfinite(mel).all()
            or not np.isfinite(noise).all()):
        raise RuntimeError("Invalid explicit-noise conditioner fixture")
    fixture_sha256 = _sha256(args.fixture)
    report_path = args.output.with_suffix(".json")
    if args.output.is_file() and report_path.is_file():
        prior = json.loads(report_path.read_text(encoding="utf-8"))
        if (prior.get("status") == "complete" and prior.get("fixture_sha256") == fixture_sha256
                and prior.get("model_sha256") == MODEL_SHA256
                and prior.get("output_sha256") == _sha256(args.output)):
            saved = np.load(args.output, allow_pickle=False)
            if saved.shape == shape and saved.dtype == np.float32 and np.isfinite(saved).all():
                print(f"stage=conditioner-resume backend={prior.get('provider')}", flush=True)
                return
        raise RuntimeError("Existing conditioner output does not match fixture/model")
    session, provider, load_seconds, gpu_after_load = session_bundle or _open_session(args)
    started = time.perf_counter()
    output = np.asarray(session.run(None, {"mel": mel, "noise": noise})[0]).copy()
    inference_seconds = time.perf_counter() - started
    gpu_after_infer = query_video_memory() if args.provider == "gpu" else None
    if output.shape != shape or not np.isfinite(output).all():
        raise RuntimeError(f"Invalid conditioner output: {output.shape}")
    profile = None
    counts: dict[str, int] = {}
    if finish_profile:
        profile = Path(session.end_profiling())
        events = json.loads(profile.read_text(encoding="utf-8"))
        for event in events:
            if event.get("cat") == "Node":
                name = event.get("args", {}).get("provider", "unknown")
                counts[name] = counts.get(name, 0) + 1
        if counts.get(provider, 0) == 0:
            raise RuntimeError(f"No conditioner nodes executed on {provider}: {counts}")
    pending = args.output.with_name(args.output.name + ".pending")
    with pending.open("wb") as stream:
        np.save(stream, output.astype(np.float32), allow_pickle=False)
    os.replace(pending, args.output)
    _atomic_json(report_path, {"status": "complete", "provider": provider,
                               "fixture_sha256": fixture_sha256,
                               "model_sha256": MODEL_SHA256,
                               "output_sha256": _sha256(args.output),
                               "model_load_seconds": round(load_seconds, 3),
                               "inference_seconds": round(inference_seconds, 3),
                               "gpu_after_load": gpu_after_load,
                               "gpu_after_infer": gpu_after_infer,
                               "node_provider_counts": counts, "profile": str(profile) if profile else "batch-pending"})
    print(f"stage=conditioner-inference-complete provider={provider} "
          f"seconds={inference_seconds:.2f} nodes={counts}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--provider", choices=("gpu", "cpu"), required=True)
    parser.add_argument("--min-free-gib", type=float, default=3.5)
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    parser.add_argument("--allow-short-tail", action="store_true")
    args = parser.parse_args()
    if args.min_free_gib < 2:
        parser.error("RAM floor must be at least 2 GiB")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
