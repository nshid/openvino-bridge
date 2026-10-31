"""Isolated two-window DirectML VAE decoder reuse benchmark.

The cold phases and reuse phase use identical inference code. Inputs and
references are saved production checkpoints, but all output is trial-only.
GPU calls are sequential, never concurrent with the vocoder.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import types

from audio_sr_gpu_vae_trial import DDCONFIG, LATENT_SCALE, _load_latent, memory_snapshot
from audio_sr_parallel_tile_trial import _stop_tree, _validate_paths


def _load_model(args):
    import torch
    import torch_directml

    package_root = args.audiosr_site_packages / "audiosr"
    sys.path.append(str(args.audiosr_site_packages))
    namespaces = {
        "audiosr": package_root,
        "audiosr.latent_diffusion": package_root / "latent_diffusion",
        "audiosr.latent_diffusion.modules": package_root / "latent_diffusion" / "modules",
        "audiosr.latent_diffusion.modules.diffusionmodules": (
            package_root / "latent_diffusion" / "modules" / "diffusionmodules"),
    }
    for name, location in namespaces.items():
        namespace = types.ModuleType(name)
        namespace.__path__ = [str(location)]
        sys.modules[name] = namespace
    from audiosr.latent_diffusion.modules.diffusionmodules.model import Decoder

    started = time.monotonic()
    device = torch_directml.device(args.adapter_index)
    model = Decoder(**DDCONFIG).eval()
    post_quant = torch.nn.Conv2d(16, 16, 1).eval()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True,
                            weights_only=True)
    state = checkpoint["state_dict"]
    prefix = "first_stage_model."
    decoder_state = {key[len(prefix + "decoder."):]: value
                     for key, value in state.items()
                     if key.startswith(prefix + "decoder.")}
    post_state = {key[len(prefix + "post_quant_conv."):]: value
                  for key, value in state.items()
                  if key.startswith(prefix + "post_quant_conv.")}
    if not decoder_state or not post_state:
        raise ValueError("Checkpoint lacks VAE decoder weights")
    model.load_state_dict(decoder_state, strict=True)
    post_quant.load_state_dict(post_state, strict=True)
    del checkpoint, state, decoder_state, post_state
    model.to(device)
    post_quant.to(device)
    print(f"trial=model-ready seconds={time.monotonic() - started:.2f} "
          f"free_ram_gib={memory_snapshot()['available_physical_gib']:.2f}", flush=True)
    return torch, model, post_quant, device


def _gpu_guard(index: int, reserve_mib: int):
    from audio_sr_gpu_memory import query_video_memory

    sample = query_video_memory(index)
    usage = sample["local_process_usage_bytes"]
    budget = sample["local_budget_bytes"]
    if budget <= 0 or usage + reserve_mib * 1024**2 >= budget:
        raise MemoryError(f"GPU local budget guard: usage={usage} budget={budget}")
    return {"local_usage_bytes": usage, "local_budget_bytes": budget}


def _decode(args, torch, model, post_quant, device, source: Path, output: Path):
    import numpy as np

    free = memory_snapshot()["available_physical_gib"]
    if free < args.min_running_free_gib:
        raise MemoryError("System RAM below running floor")
    latent = _load_latent(source, getattr(args, "allow_short_tail", False))
    before = _gpu_guard(args.adapter_index, args.gpu_reserve_mib)
    started = time.monotonic()
    with torch.no_grad():
        value = torch.from_numpy(latent / LATENT_SCALE).to(device)
        result = model(post_quant(value)).to("cpu").numpy()
    elapsed = time.monotonic() - started
    if result.ndim == 4 and result.shape[1] == 1:
        result = result[:, 0]
    expected = (1, latent.shape[2] * 8, 256)
    if result.shape != expected or not np.isfinite(result).all():
        raise ValueError(f"Invalid decoded mel shape/value: {result.shape}")
    after = _gpu_guard(args.adapter_index, args.gpu_reserve_mib)
    with output.open("wb") as stream:
        np.savez_compressed(stream, decoded=result.astype(np.float32, copy=False))
    print(f"trial=decode-complete source={source.parent.parent.name} "
          f"seconds={elapsed:.2f} local_usage_bytes={after['local_usage_bytes']} "
          f"local_budget_bytes={after['local_budget_bytes']}", flush=True)
    return {"seconds": round(elapsed, 3), "shape": list(result.shape),
            "gpu_before": before, "gpu_after": after}


def _worker(args):
    started = time.monotonic()
    if memory_snapshot()["available_physical_gib"] < args.min_start_free_gib:
        raise MemoryError("System RAM below start floor")
    torch, model, post_quant, device = _load_model(args)
    outputs = []
    for index, source in enumerate(args.latent_inputs):
        outputs.append(_decode(args, torch, model, post_quant, device, source,
                               args.output_dir / f"decoded_{index:02d}.npz"))
    (args.output_dir / "worker.json").write_text(
        json.dumps({"wall_seconds": round(time.monotonic() - started, 3),
                    "outputs": outputs}, indent=2) + "\n", encoding="utf-8")


def _compare(candidate: Path, reference: Path):
    import numpy as np

    with np.load(candidate, allow_pickle=False) as data:
        actual = data["decoded"].copy()
    with np.load(reference, allow_pickle=False) as data:
        expected = data["decoded"].copy()
    if (actual.shape != expected.shape or actual.dtype != np.float32
            or expected.dtype != np.float32
            or not np.isfinite(actual).all() or not np.isfinite(expected).all()):
        raise ValueError("Decoded reference or candidate is invalid")
    diff = actual.astype(np.float64) - expected.astype(np.float64)
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    reference_rms = float(np.sqrt(np.mean(expected.astype(np.float64) ** 2)))
    return {"rmse": rmse, "relative_rmse": rmse / max(reference_rms, 1e-12),
            "max_abs_difference": float(np.max(np.abs(diff)))}


def _phase(args, label: str, sources: list[Path], references: list[Path]):
    output = args.output_dir / label
    output.mkdir()
    log_path = args.output_dir / f"{label}.log"
    command = [str(args.gpu_python), str(Path(__file__).resolve()), "--worker",
               "--latent-inputs", *(str(path) for path in sources),
               "--references", *(str(path) for path in references),
               "--output-dir", str(output), "--gpu-python", str(args.gpu_python),
               "--checkpoint", str(args.checkpoint),
               "--audiosr-site-packages", str(args.audiosr_site_packages),
               "--adapter-index", str(args.adapter_index),
               "--min-start-free-gib", str(args.min_start_free_gib),
               "--min-running-free-gib", str(args.min_running_free_gib),
               "--gpu-reserve-mib", str(args.gpu_reserve_mib),
               "--confirm-job-stopped", "--confirm-gpu-risk"]
    started = time.monotonic()
    minimum_free = memory_snapshot()["available_physical_gib"]
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   cwd=Path(__file__).parent)
        try:
            while process.poll() is None:
                minimum_free = min(minimum_free,
                                   memory_snapshot()["available_physical_gib"])
                if minimum_free < args.min_running_free_gib:
                    raise MemoryError("System RAM below running floor")
                if time.monotonic() - started > args.timeout_seconds:
                    raise TimeoutError(f"{label} timed out")
                time.sleep(0.5)
            if process.returncode:
                raise RuntimeError(f"{label} exited {process.returncode}; see {log_path}")
        finally:
            _stop_tree(process)
    worker = json.loads((output / "worker.json").read_text(encoding="utf-8"))
    comparisons = []
    for index, reference in enumerate(references):
        metrics = _compare(output / f"decoded_{index:02d}.npz", reference)
        comparisons.append(metrics)
        if (metrics["relative_rmse"] > 0.001
                or metrics["max_abs_difference"] > 0.01):
            raise ValueError(f"VAE output differs from saved reference {index}")
    return {"wall_seconds": round(time.monotonic() - started, 3),
            "minimum_free_ram_gib": round(minimum_free, 3),
            "worker": worker, "comparisons": comparisons, "log": str(log_path)}


def run(args):
    if not args.confirm_job_stopped or not args.confirm_gpu_risk:
        raise ValueError("Confirm the Audacity job is stopped and accept GPU risk")
    if (len(args.latent_inputs) != 2 or args.references is None
            or len(args.references) != 2
            or args.latent_inputs[0].resolve() == args.latent_inputs[1].resolve()):
        raise ValueError("Choose two different saved windows and two references")
    if (args.adapter_index != 0 or args.timeout_seconds <= 0
            or not 0 < args.min_running_free_gib < args.min_start_free_gib
            or not 64 <= args.gpu_reserve_mib <= 512
            or any(not math.isfinite(value) for value in
                   (args.timeout_seconds, args.min_running_free_gib,
                    args.min_start_free_gib))):
        raise ValueError("Invalid timeout, memory floors, GPU reserve, or adapter")
    for source, reference in zip(args.latent_inputs, args.references):
        if not source.is_file() or not reference.is_file():
            raise FileNotFoundError(f"Missing latent or reference: {source}, {reference}")
        _validate_paths(reference.parent, args.output_dir)
    for path in (args.gpu_python, args.checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not (args.audiosr_site_packages / "audiosr" / "latent_diffusion").is_dir():
        raise FileNotFoundError(args.audiosr_site_packages)
    args.output_dir.mkdir(parents=True)
    report = {"status": "started", "production_modified": False,
              "model_copies": {"fresh": 2, "reused": 1},
              "latents": [str(path) for path in args.latent_inputs],
              "note": "Sequential VAE reuse only; vocoder is not running."}
    try:
        for label, sources, references in (
                ("fresh_0", args.latent_inputs[:1], args.references[:1]),
                ("fresh_1", args.latent_inputs[1:], args.references[1:]),
                ("reused", args.latent_inputs, args.references)):
            print(f"trial=phase-start name={label} windows={len(sources)}", flush=True)
            report[label] = _phase(args, label, sources, references)
            print(f"trial=phase-complete name={label} "
                  f"seconds={report[label]['wall_seconds']:.2f}", flush=True)
        fresh = report["fresh_0"]["wall_seconds"] + report["fresh_1"]["wall_seconds"]
        reused = report["reused"]["wall_seconds"]
        report["fresh_total_seconds"] = round(fresh, 3)
        report["reused_seconds"] = round(reused, 3)
        report["speedup"] = round(fresh / reused, 3)
        report["seconds_saved"] = round(fresh - reused, 3)
        report["status"] = "passed"
    except (OSError, ValueError, RuntimeError, TimeoutError, MemoryError) as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n",
                                                  encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["status"] == "passed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--references", nargs="+", type=Path,
                        help="Saved decoded references (required for the supervised trial)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-python", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--audiosr-site-packages", type=Path, required=True)
    parser.add_argument("--adapter-index", type=int, default=0)
    parser.add_argument("--timeout-seconds", type=float, default=240)
    parser.add_argument("--min-start-free-gib", type=float, default=5.0)
    parser.add_argument("--min-running-free-gib", type=float, default=3.5)
    parser.add_argument("--gpu-reserve-mib", type=int, default=128)
    parser.add_argument("--allow-short-tail", action="store_true",
                        help="Isolated 1.28-second VAE reuse gate")
    parser.add_argument("--confirm-job-stopped", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.worker:
            _worker(args)
            return 0
        return run(args)
    except (OSError, ValueError, RuntimeError, TimeoutError, MemoryError) as exc:
        print(f"trial=error type={type(exc).__name__} detail={exc}",
              file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
