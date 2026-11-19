"""Bounded Linux/WSL DirectML stage wrapper for AudioSR.

This module deliberately does not call ``latent_diffusion.to(device)``.  It
loads checkpoint prefixes on CPU, moves one stage to DirectML, and releases it
before the next stage is loaded.  The production runner can use these helpers
for bounded windows without changing the Windows OpenVINO path.
"""

from __future__ import annotations

import gc
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class StageSpec:
    name: str
    prefix: str
    builder: Callable[[], Any]


def host_free_gib() -> float:
    """Return available host RAM; fail closed when procfs is unavailable."""
    try:
        with open("/proc/meminfo", encoding="ascii") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024**2
    except (OSError, ValueError):
        pass
    raise RuntimeError("Linux DirectML requires /proc/meminfo")


def checkpoint_weights(checkpoint: Path, prefix: str) -> dict[str, Any]:
    """Load only one AudioSR state-dict prefix into CPU memory."""
    import torch

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    packed = torch.load(checkpoint, map_location="cpu", mmap=True,
                        weights_only=True)
    state = packed.get("state_dict", packed)
    weights = {key[len(prefix):]: value for key, value in state.items()
               if key.startswith(prefix)}
    if not weights:
        raise ValueError(f"Checkpoint lacks stage weights for {prefix}")
    return weights


def load_stage(spec: StageSpec, checkpoint: Path, device: Any,
               min_free_gib: float = 1.0) -> Any:
    """Build one stage, load only its weights, and move it to DirectML."""
    import torch

    if host_free_gib() < min_free_gib:
        raise MemoryError(f"Host RAM below {min_free_gib:.2f} GiB before {spec.name}")
    stage = spec.builder().eval()
    stage.load_state_dict(checkpoint_weights(checkpoint, spec.prefix), strict=True)
    gc.collect()
    try:
        stage = stage.to(device)
    except RuntimeError as error:
        del stage
        gc.collect()
        raise RuntimeError(
            f"DirectML could not fit bounded AudioSR stage {spec.name}; "
            "the full upstream model was not transferred: " + str(error)
        ) from error
    return stage


def release_stage(stage: Any) -> None:
    """Release a bounded GPU stage before loading another stage."""
    del stage
    gc.collect()


@contextmanager
def bounded_stage(spec: StageSpec, checkpoint: Path, device: Any,
                  min_free_gib: float = 1.0):
    """Yield one DirectML stage and guarantee release on success or failure."""
    stage = load_stage(spec, checkpoint, device, min_free_gib=min_free_gib)
    try:
        yield stage
    finally:
        release_stage(stage)


def run_bounded_stage(spec: StageSpec, checkpoint: Path, device: Any,
                      operation: Callable[[Any], Any],
                      min_free_gib: float = 1.0) -> Any:
    """Run one operation while its stage is resident, then release it."""
    with bounded_stage(spec, checkpoint, device, min_free_gib=min_free_gib) as stage:
        return operation(stage)
