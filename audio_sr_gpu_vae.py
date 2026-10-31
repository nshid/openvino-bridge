"""Optional, isolated DirectML VAE decode with an OpenVINO CPU fallback.

The caller retains the original latent and writes the normal decoded checkpoint
only after this function returns a validated array. The worker uses the same
post_quant_conv and Decoder mapping validated by audio_sr_gpu_vae_trial.py.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time

import numpy as np

from audio_sr_gpu_vae_trial import memory_snapshot


@dataclass(frozen=True)
class GPUVaeSettings:
    python: Path
    checkpoint: Path
    audiosr_site_packages: Path
    timeout_seconds: float = 600.0
    min_free_gib: float = 4.0


def try_decode(latent: np.ndarray, work_dir: Path,
               settings: GPUVaeSettings,
               on_model_ready=None, short_tail: bool = False) -> np.ndarray | None:
    """Return validated [1, frames, 256] mel, or None for CPU fallback."""
    expected = (1, int(latent.shape[2]) * 8, 256) if latent.ndim == 4 else None
    if (latent.dtype != np.float32 or latent.ndim != 4
            or latent.shape[0] != 1 or latent.shape[1] != 16
            or tuple(latent.shape[2:]) not in (((16, 32), (32, 32)) if short_tail else ((64, 32), (128, 32)))
            or not np.isfinite(latent).all()):
        raise ValueError(f"Invalid GPU VAE latent: {latent.shape} {latent.dtype}")
    if not settings.python.is_file() or not settings.checkpoint.is_file():
        print("stage=gpu-vae-skipped reason=missing-runtime-or-checkpoint fallback=cpu", flush=True)
        return None
    if not settings.audiosr_site_packages.is_dir():
        print("stage=gpu-vae-skipped reason=missing-audiosr-package fallback=cpu", flush=True)
        return None
    try:
        available = memory_snapshot().get("available_physical_gib", float("inf"))
    except OSError as exc:
        print(f"stage=gpu-vae-skipped reason=memory-telemetry-error detail={exc} "
              "fallback=cpu", flush=True)
        return None
    if available < settings.min_free_gib:
        print(f"stage=gpu-vae-skipped reason=ram-floor free_gib={available:.2f} "
              f"floor_gib={settings.min_free_gib:.2f} fallback=cpu", flush=True)
        return None
    work_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="gpu-vae-", dir=work_dir) as scratch:
            trial_dir = Path(scratch)
            latent_path = trial_dir / "latent.npy"
            np.save(latent_path, latent, allow_pickle=False)
            command = [str(settings.python),
                       str(Path(__file__).with_name("audio_sr_gpu_vae_trial.py")),
                       "--worker", "--backend", "directml",
                       "--latent-input", str(latent_path),
                       "--checkpoint", str(settings.checkpoint),
                       "--audiosr-site-packages", str(settings.audiosr_site_packages),
                       "--output-dir", str(trial_dir),
                       "--min-free-gib", str(settings.min_free_gib),
                       "--confirm-gpu-risk"]
            if short_tail:
                command.append("--allow-short-tail")
            print(f"stage=gpu-vae-start frames={expected[1]} "
                  f"timeout_seconds={settings.timeout_seconds:.0f}", flush=True)
            stop_monitor = threading.Event()
            monitor = None
            if on_model_ready is not None:
                def watch_ready() -> None:
                    ready_path = trial_dir / "gpu_vae_ready.json"
                    while not stop_monitor.wait(0.2):
                        if not ready_path.is_file():
                            continue
                        try:
                            with ready_path.open("r", encoding="utf-8") as stream:
                                on_model_ready(json.load(stream))
                        except Exception as exc:
                            print(f"stage=gpu-preload-deferred reason=callback-error "
                                  f"detail={exc}", flush=True)
                        return
                monitor = threading.Thread(target=watch_ready, daemon=True)
                monitor.start()
            try:
                completed = subprocess.run(
                    command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, errors="replace", timeout=settings.timeout_seconds,
                    check=False,
                )
            finally:
                stop_monitor.set()
                if monitor is not None:
                    monitor.join(timeout=5)
            if completed.returncode:
                raise RuntimeError(
                    f"worker_exit={completed.returncode} "
                    f"log_tail={completed.stdout[-2000:]}")
            output = trial_dir / "directml_vae_decoded.npz"
            with np.load(output, allow_pickle=False) as data:
                decoded = data["decoded"].copy()
            if decoded.dtype != np.float32 or decoded.shape != expected \
                    or not np.isfinite(decoded).all():
                raise ValueError(f"invalid-worker-output shape={decoded.shape} "
                                 f"dtype={decoded.dtype}")
            for line in completed.stdout.splitlines():
                if line.startswith("stage="):
                    print(f"gpu-vae-worker {line}", flush=True)
            print(f"stage=gpu-vae-complete frames={expected[1]} "
                  f"seconds={time.monotonic() - started:.2f} "
                  f"free_ram_gib={memory_snapshot().get('available_physical_gib', -1):.2f}",
                  flush=True)
            return decoded
    except Exception as exc:
        # The existing OpenVINO post-quant + decoder path remains authoritative
        # when DirectML fails, times out, or produces malformed output.
        print(f"stage=gpu-vae-failed reason={type(exc).__name__}: {exc} "
              "fallback=openvino-cpu", flush=True)
        return None
