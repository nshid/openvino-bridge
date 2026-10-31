"""Small, metadata-only history of completed Audacity AudioSR jobs.

No audio, paths, seeds, or checkpoints are stored. Recording is best-effort:
an ETA bookkeeping failure must never turn a successful render into a failure.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time


HISTORY_NAME = "audiosr_eta_history.json"
MAX_JOBS = 32
DEGRADED_MARKERS = (
    b"stage=ddim-directml-failed", b"stage=ddim-directml-skipped",
    b"stage=conditioner-gpu-failed", b"stage=vocoder-gpu-launch-failed",
    b"stage=vocoder-cpu-fallback", b"stage=grouped-gpu-tail-failed",
    b"stage=stage-reuse-failed", b"stage=tail128-failed",
    b"bridge=ddpm-gpu-unavailable", b"bridge=conditioner-gpu-unavailable",
    b"bridge=vocoder-gpu-unavailable", b"bridge=gpu-vae-unavailable",
)


def _degraded_job(work_dir: Path) -> bool:
    # Native captures the runner's stdout beside output.wav. A slow CPU
    # fallback should not calibrate the normal GPU path's initial ETA.
    for path in work_dir.parent.glob("process-*.log"):
        try:
            with path.open("rb") as stream:
                for line in stream:
                    if any(marker in line for marker in DEGRADED_MARKERS):
                        return True
        except OSError:
            continue
    return False


def record_success(history_path: Path, work_dir: Path, elapsed_seconds: float,
                   grouped_windows: int = 0, physical_cores: int | None = None) -> dict:
    if not math.isfinite(elapsed_seconds) or elapsed_seconds <= 0:
        raise ValueError("A positive completed-job duration is required")
    manifest = json.loads((work_dir / "run.json").read_text(encoding="utf-8"))
    samples = int(manifest["samples"])
    rate = int(manifest["sample_rate"])
    channels = int(manifest["channels"])
    chunk_samples = int(manifest["chunk_samples"])
    overlap = int(manifest["overlap_samples"])
    if min(samples, rate, channels, chunk_samples) <= 0 or not 0 <= overlap < chunk_samples:
        raise ValueError("Invalid completed-job window metadata")
    windows_per_channel = 1 + max(0, math.ceil((samples - chunk_samples) /
                                               (chunk_samples - overlap)))
    backend = str(manifest.get("ddpm_backend", ""))
    precision = "fp32" if "fp32" in backend else "fp16" if "fp16" in backend else "cpu"
    row = {
        "duration_seconds": round(samples / rate, 4),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "channels": channels,
        "steps": int(manifest["steps"]),
        "precision": precision,
        "windows": windows_per_channel * channels,
        "window_seconds": round(chunk_samples / rate, 4),
        "grouped_windows": (grouped_windows if manifest.get("grouped_gpu_tail_policy")
                            not in (None, "off") else 0),
        "cpu_threads": int(manifest["threads"]),
        "physical_cores": physical_cores,
        "logical_cores": os.cpu_count(),
        "degraded": _degraded_job(work_dir),
        "completed_epoch": int(time.time()),
    }
    try:
        existing = json.loads(history_path.read_text(encoding="utf-8"))
        jobs = existing.get("jobs", []) if existing.get("schema") == 1 else []
        if not isinstance(jobs, list):
            jobs = []
    except (OSError, ValueError, TypeError):
        jobs = []
    history = {"schema": 1, "jobs": (jobs + [row])[-MAX_JOBS:]}
    temporary = history_path.with_name(f"{history_path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(history, separators=(",", ":")) + "\n",
                             encoding="utf-8")
        os.replace(temporary, history_path)
    finally:
        temporary.unlink(missing_ok=True)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed ETA history from a completed job")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--elapsed-seconds", type=float, required=True)
    parser.add_argument("--grouped-windows", type=int, default=0)
    options = parser.parse_args()
    print(json.dumps(record_success(options.history, options.work_dir,
                                    options.elapsed_seconds, options.grouped_windows), indent=2))
