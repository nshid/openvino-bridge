"""Isolated GPU stages for the 1.28/2.56-second AudioSR tail trial only."""

from __future__ import annotations
import experiment_paths

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


SHAPE = (1, 16, 32, 32)


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def conditioner(args: argparse.Namespace) -> None:
    import onnxruntime as ort
    from audio_sr_ddpm_directml_probe import _free_ram_gib
    from audio_sr_directml_conditioner_worker import MODEL_SHA256

    if _free_ram_gib() < args.min_free_gib:
        raise MemoryError("Free RAM below conditioner trial floor")
    if _digest(args.model) != MODEL_SHA256:
        raise RuntimeError("Conditioner model SHA-256 mismatch")
    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("DirectML is unavailable")
    with np.load(args.fixture, allow_pickle=False) as packed:
        mel = packed["mel"].copy()
        noise = packed["noise"].copy()
    if (mel.shape != (1, 1, args.frames, 256) or noise.shape != SHAPE
            or mel.dtype != np.float32 or noise.dtype != np.float32
            or not np.isfinite(mel).all() or not np.isfinite(noise).all()):
        raise RuntimeError("Invalid freshly prepared 2.56-second conditioner fixture")
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 1
    options.enable_profiling = True
    options.profile_file_prefix = str(args.output.with_suffix(""))
    started = time.perf_counter()
    session = ort.InferenceSession(str(args.model), sess_options=options,
                                   providers=[("DmlExecutionProvider", {"device_id": "0"})])
    session.disable_fallback()
    load_seconds = time.perf_counter() - started
    from audio_sr_gpu_memory import query_video_memory
    memory = query_video_memory()
    if memory["local_budget_bytes"] - memory["local_process_usage_bytes"] < 256 * 1024**2:
        raise MemoryError("Insufficient GPU local budget after conditioner load")
    if {item.name for item in session.get_inputs()} != {"mel", "noise"}:
        raise RuntimeError("Unexpected conditioner inputs")
    started = time.perf_counter()
    output = np.asarray(session.run(None, {"mel": mel, "noise": noise})[0],
                        dtype=np.float32).copy()
    infer_seconds = time.perf_counter() - started
    if output.shape != SHAPE or not np.isfinite(output).all():
        raise RuntimeError(f"Invalid conditioner result {output.shape}")
    profile = Path(session.end_profiling())
    counts: dict[str, int] = {}
    for event in json.loads(profile.read_text(encoding="utf-8")):
        if event.get("cat") == "Node":
            provider = event.get("args", {}).get("provider", "unknown")
            counts[provider] = counts.get(provider, 0) + 1
    if not counts.get("DmlExecutionProvider"):
        raise RuntimeError(f"No conditioner nodes ran on DirectML: {counts}")
    with args.output.open("wb") as stream:
        np.save(stream, output, allow_pickle=False)
    report = {"status": "passed", "model_sha256": MODEL_SHA256,
              "fixture_sha256": _digest(args.fixture), "output_sha256": _digest(args.output),
              "model_load_seconds": round(load_seconds, 3),
              "inference_seconds": round(infer_seconds, 3),
              "node_provider_counts": counts, "gpu_after_infer": query_video_memory(),
              "profile": str(profile)}
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")


def ddim(args: argparse.Namespace) -> None:
    # Map the production worker's arithmetic/checkpoint logic to a trial-only
    # validated shape. No production worker source or checkpoint is modified.
    import audio_sr_directml_ddim_worker as original

    original.SUPPORTED_SHAPES = (*original.SUPPORTED_SHAPES, SHAPE)
    original.run(argparse.Namespace(
        fixture=args.fixture, step_dir=args.step_dir,
        model_dir=args.model.parent, precision="fp32",
        min_free_gib=args.min_free_gib, wait_for_fixture=False,
        input_wait_seconds=1, confirm_gpu_risk=True))


def vae(args: argparse.Namespace) -> None:
    # The existing VAE trial uses the same checkpoint and calculations but its
    # input guard is limited to 5.12/10.24s. Extend that guard in this process.
    import audio_sr_gpu_vae_trial as original

    def short_latent(path: Path, allow_short_tail: bool = False) -> np.ndarray:
        latent = np.load(path, allow_pickle=False)
        if latent.shape != SHAPE or latent.dtype != np.float32 or not np.isfinite(latent).all():
            raise RuntimeError(f"Invalid trial-only short VAE latent: {latent.shape}")
        return latent

    original._load_latent = short_latent
    args.output_dir = args.output.parent
    args.latent_input = args.fixture
    args.checkpoint = args.checkpoint
    args.audiosr_site_packages = args.site_packages
    args.backend = "directml"
    args.adapter_index = 0
    original._worker(args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("conditioner", "ddim", "vae"), required=True)
    parser.add_argument("--frames", type=int, choices=(128, 256), default=256)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--step-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--site-packages", type=Path)
    parser.add_argument("--min-free-gib", type=float, default=4.0)
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    global SHAPE
    SHAPE = (1, 16, args.frames // 8, 32)
    if not args.confirm_gpu_risk or args.min_free_gib < 3.5:
        parser.error("GPU risk confirmation and >=3.5 GiB RAM floor required")
    if args.stage == "conditioner":
        if not args.model or not args.output:
            parser.error("Conditioner needs model and output")
        conditioner(args)
    elif args.stage == "ddim":
        if not args.model or not args.step_dir:
            parser.error("DDIM needs model and step directory")
        ddim(args)
    else:
        if not args.output or not args.checkpoint or not args.site_packages:
            parser.error("VAE needs output, checkpoint, and AudioSR site-packages")
        vae(args)


if __name__ == "__main__":
    main()
