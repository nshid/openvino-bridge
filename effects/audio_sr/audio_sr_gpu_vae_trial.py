"""Isolated DirectML VAE-decoder trial; never writes production checkpoints.

This maps the existing runner's post_quant_conv + decoder stage to a separate
PyTorch/DirectML process. The production caller admits only validated shapes
and retains an OpenVINO CPU fallback for normal model windows.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

LATENT_SCALE = 0.3342401385307312
DDCONFIG = {
    "double_z": True, "mel_bins": 256, "z_channels": 16,
    "resolution": 256, "downsample_time": False, "in_channels": 1,
    "out_ch": 1, "ch": 128, "ch_mult": [1, 2, 4, 8],
    "num_res_blocks": 2, "attn_resolutions": [], "dropout": 0.1,
}


class MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def memory_snapshot() -> dict[str, float]:
    if sys.platform == "linux":
        with open("/proc/meminfo", encoding="ascii") as source:
            values = {parts[0].rstrip(":"): int(parts[1])
                      for line in source if (parts := line.split()) and len(parts) >= 2}
        if "MemAvailable" not in values:
            raise OSError("MemAvailable is missing from /proc/meminfo")
        return {
            "available_physical_gib": round(values["MemAvailable"] / 1024**2, 3),
            "available_commit_gib": round((values["MemAvailable"] + values.get("SwapFree", 0)) / 1024**2, 3),
        }
    if sys.platform != "win32":
        return {}
    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    gib = 1024 ** 3
    return {
        "available_physical_gib": round(status.ullAvailPhys / gib, 3),
        "available_commit_gib": round(status.ullAvailPageFile / gib, 3),
    }


def _load_latent(path: Path, allow_short_tail: bool = False) -> np.ndarray:
    import numpy as np

    if path.suffix.lower() == ".npy":
        latent = np.load(path, allow_pickle=False)
    else:
        with np.load(path, allow_pickle=False) as data:
            latent = data["samples"].copy()
    if (latent.dtype != np.float32 or latent.ndim != 4
            or latent.shape[0] != 1 or latent.shape[1] != 16
            or tuple(latent.shape[2:]) not in (((16, 32), (32, 32)) if allow_short_tail else ((64, 32), (128, 32)))
            or not np.isfinite(latent).all()):
        raise ValueError(f"Unexpected DDIM latent: {latent.shape} {latent.dtype}")
    return latent


def _worker(args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    # Import only the model-definition modules. AudioSR's package __init__
    # imports its full pipeline (including torchaudio), which the lightweight
    # DirectML environment does not need for this isolated decoder trial.
    package_root = args.audiosr_site_packages / "audiosr"
    # Missing pure-Python dependencies such as einops may be resolved from the
    # CPU environment, while installed GPU torch/numpy remain first on sys.path.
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

    latent = _load_latent(args.latent_input, getattr(args, "allow_short_tail", False))
    before = memory_snapshot()
    if before and before["available_physical_gib"] < args.min_free_gib:
        raise MemoryError(f"RAM below {args.min_free_gib} GiB before VAE load")
    started = time.monotonic()
    if args.backend == "directml":
        import torch_directml
        device = torch_directml.device(args.adapter_index)
    else:
        torch.set_num_threads(1)
        device = torch.device("cpu")
    model = Decoder(**DDCONFIG).eval()
    post_quant = torch.nn.Conv2d(16, 16, 1).eval()

    # mmap avoids materializing the entire multi-GB checkpoint in host RAM.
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
        raise ValueError("AudioSR checkpoint lacks first-stage VAE decoder weights")
    model.load_state_dict(decoder_state, strict=True)
    post_quant.load_state_dict(post_state, strict=True)
    del state, checkpoint, decoder_state, post_state
    model.to(device)
    post_quant.to(device)
    after_load = memory_snapshot()
    if after_load and after_load["available_physical_gib"] < args.min_free_gib:
        raise MemoryError(f"RAM below {args.min_free_gib} GiB after GPU VAE load")
    print(f"stage=gpu-vae-loaded seconds={time.monotonic() - started:.2f} "
          f"memory={after_load}", flush=True)
    if args.backend == "directml":
        try:
            from audio_sr_gpu_memory import query_video_memory

            gpu_memory = query_video_memory(args.adapter_index)
            ready = {"host_memory": after_load, "gpu_memory": gpu_memory,
                     "checkpoint_size": args.checkpoint.stat().st_size}
            ready_path = args.output_dir / "gpu_vae_ready.json"
            pending = ready_path.with_suffix(".json.pending")
            pending.write_text(json.dumps(ready), encoding="utf-8")
            os.replace(pending, ready_path)
            print(f"stage=gpu-vae-memory-ready gpu_local_usage_bytes="
                  f"{gpu_memory['local_process_usage_bytes']} "
                  f"gpu_local_budget_bytes={gpu_memory['local_budget_bytes']}", flush=True)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"stage=gpu-vae-memory-unavailable reason={exc}", flush=True)

    # torch-directml 2.4 cannot update version counters on inference tensors
    # inside Conv2d. no_grad still disables autograd without creating those
    # special tensors; keep the same context on CPU for comparable results.
    with torch.no_grad():
        value = torch.from_numpy(latent / LATENT_SCALE).to(device)
        result = model(post_quant(value)).to("cpu").numpy()
    if result.ndim == 4 and result.shape[1] == 1:
        result = result[:, 0]
    expected = (1, latent.shape[2] * 8, 256)
    if result.shape != expected or not np.isfinite(result).all():
        raise ValueError(f"Unexpected GPU VAE output: {result.shape}, expected {expected}")
    if args.output.exists():
        raise FileExistsError(args.output)
    temporary = args.output.with_name(args.output.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, decoded=result.astype(np.float32, copy=False))
    os.replace(temporary, args.output)
    print(f"stage=gpu-vae-complete seconds={time.monotonic() - started:.2f} "
          f"output={args.output} memory={memory_snapshot()}", flush=True)


def _compare(candidate: Path, reference: Path) -> dict[str, float]:
    import numpy as np

    with np.load(candidate, allow_pickle=False) as data:
        actual = data["decoded"].copy()
    with np.load(reference, allow_pickle=False) as data:
        expected = data["decoded"].copy()
    # The earlier 5.12-second trial padded its decoded mel to 1024 vocoder
    # frames. Only the first 512 frames belong to the VAE comparison.
    if expected.ndim == 3 and actual.ndim == 3 and expected.shape[1] > actual.shape[1]:
        expected = expected[:, :actual.shape[1], :]
    if actual.shape != expected.shape or not np.isfinite(expected).all():
        raise ValueError("CPU and GPU decoder outputs are incompatible")
    difference = actual.astype(np.float64) - expected.astype(np.float64)
    rmse = float(np.sqrt(np.mean(difference ** 2)))
    maximum = float(np.max(np.abs(difference)))
    return {"rmse": rmse, "max_abs_difference": maximum,
            "relative_rmse": rmse / max(1e-12, float(np.sqrt(np.mean(expected.astype(np.float64) ** 2))))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-input", type=Path, required=True,
                        help="Existing *.after_ddim.npz or final DDIM latent .npy")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Existing audiosr_basic pytorch_model.bin")
    parser.add_argument("--audiosr-site-packages", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path,
                        help="Existing CPU/OpenVINO decoded.npz for numeric validation")
    parser.add_argument("--backend", choices=("cpu", "directml"), default="directml")
    parser.add_argument("--adapter-index", type=int, default=0)
    parser.add_argument("--timeout-seconds", type=float, default=600)
    parser.add_argument("--min-free-gib", type=float, default=4.0)
    parser.add_argument("--confirm-job-stopped", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--allow-short-tail", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (not args.worker and not args.confirm_job_stopped) or (
            args.backend == "directml" and not args.confirm_gpu_risk):
        parser.error("Run only after the Audacity job stops; DirectML also needs --confirm-gpu-risk")
    for source in (args.latent_input, args.checkpoint, args.audiosr_site_packages):
        if not source.exists():
            parser.error(f"Missing source: {source}")
    if not args.worker and (args.reference is None or not args.reference.is_file()):
        parser.error(f"Missing reference: {args.reference}")
    if args.timeout_seconds <= 0 or args.min_free_gib < 0:
        parser.error("Timeout must be positive and minimum free RAM nonnegative")
    if not args.worker and args.output_dir.resolve().is_relative_to(args.latent_input.resolve().parent):
        parser.error("Use a separate trial output directory, outside the source checkpoint directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.output = args.output_dir / f"{args.backend}_vae_decoded.npz"
    if args.worker:
        _worker(args)
        return 0
    if args.output.exists():
        parser.error(f"Trial output already exists: {args.output}")
    command = [sys.executable, str(Path(__file__).resolve()), "--worker",
               "--latent-input", str(args.latent_input),
               "--checkpoint", str(args.checkpoint),
               "--audiosr-site-packages", str(args.audiosr_site_packages),
               "--output-dir", str(args.output_dir),
               "--reference", str(args.reference),
               "--backend", args.backend,
               "--adapter-index", str(args.adapter_index),
               "--min-free-gib", str(args.min_free_gib),
               "--confirm-job-stopped"]
    if args.confirm_gpu_risk:
        command.append("--confirm-gpu-risk")
    if args.allow_short_tail:
        command.append("--allow-short-tail")
    report = {"production_modified": False, "status": "started",
              "memory_before": memory_snapshot(), "command": command}
    started = time.monotonic()
    log_path = args.output_dir / f"{args.backend}_vae.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            report["exit_code"] = process.wait(timeout=args.timeout_seconds)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            report["exit_code"] = process.returncode
            report["status"] = "timeout"
    report["wall_seconds"] = round(time.monotonic() - started, 2)
    report["memory_after"] = memory_snapshot()
    report["log"] = str(log_path)
    if report["status"] != "timeout":
        report["status"] = "passed" if report["exit_code"] == 0 and args.output.is_file() else "failed"
    if report["status"] == "passed":
        try:
            report["comparison"] = _compare(args.output, args.reference)
            report["numerically_close"] = report["comparison"]["relative_rmse"] < 0.01
            if not report["numerically_close"]:
                report["status"] = "failed_comparison"
        except Exception as exc:
            report["status"] = "failed_comparison"
            report["comparison_error"] = f"{type(exc).__name__}: {exc}"
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" and report["numerically_close"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
