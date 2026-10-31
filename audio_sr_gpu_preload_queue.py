"""Priority-ordered, measured-memory admission for overlapping GPU preloads.

Only a previously completed vocoder tile provides a usable resource profile.
Unknown or inconsistent telemetry defers work; it never authorizes an overlap.
DXGI values are per-process budgets/usage, so margins are intentionally large.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import json
from pathlib import Path
from typing import Callable

GIB = 1024 ** 3


@dataclass(order=True)
class QueuedPreload:
    priority: int
    sequence: int
    name: str = field(compare=False)
    start: Callable[[], object] = field(compare=False)


def overlap_admission(vae_ready: dict, vocoder_profile: dict,
                      checkpoint_size: int) -> tuple[bool, str]:
    """Conservatively admit a concurrent model preload or explain deferral."""
    try:
        gpu = vae_ready["gpu_memory"]
        host = vae_ready["host_memory"]
        if vocoder_profile["schema"] != 1 or not vocoder_profile["after_tile"]:
            return False, "vocoder-profile-not-complete"
        if (vocoder_profile["checkpoint_size"] != checkpoint_size
                or vae_ready["checkpoint_size"] != checkpoint_size):
            return False, "checkpoint-mismatch"
        if gpu["adapter_name"].strip().casefold() != vocoder_profile["adapter_name"].strip().casefold():
            return False, "adapter-mismatch"
        if gpu["scope"] != "process_budget_and_usage_not_global_free_vram":
            return False, "unknown-gpu-telemetry-scope"
        budget = min(int(gpu["local_budget_bytes"]),
                     int(vocoder_profile["local_budget_bytes"]))
        vae_usage = int(gpu["local_process_usage_bytes"])
        vocoder_sample = int(vocoder_profile["local_process_max_sampled_bytes"])
        # The queued worker waits for decoded.npz before running any tile.
        # During VAE inference, only its model-load footprint overlaps.
        vocoder_ready = int(vocoder_profile.get("local_model_ready_bytes", 0))
        ram_draw = float(vocoder_profile["host_ram_draw_gib"])
        ram_free = float(host["available_physical_gib"])
        commit_free = float(host["available_commit_gib"])
        if (budget <= 0 or vae_usage <= 0 or vocoder_sample <= 0
                or ram_draw <= 0 or ram_free <= 0 or commit_free <= 0):
            return False, "incomplete-memory-measurement"
        if vocoder_ready <= 0 or vocoder_ready > vocoder_sample:
            return False, "missing-vocoder-model-ready-measurement"
        # One model may load while the VAE runs, but tile inference starts only
        # after the VAE worker has exited. Budget for model-load transients,
        # not the unrelated later tile-inference peak.
        gpu_reserve = max(512 * 1024 ** 2, int(budget * 0.20))
        # VAE usage is sampled at model-ready, before its decoder activation
        # peak. Leave additional room for that still-unobserved allocation.
        vae_transient = max(256 * 1024 ** 2, int(vae_usage * 0.25))
        gpu_required = int(vocoder_ready * 1.5) + gpu_reserve + vae_transient
        if budget - vae_usage < gpu_required:
            return False, "insufficient-gpu-budget"
        # Preserve the CPU decoder's 4 GiB floor even if VAE has to fall back.
        ram_required = 4.0 + ram_draw * 1.5 + 0.5
        if ram_free < ram_required:
            return False, "insufficient-system-ram"
        if commit_free < ram_draw * 1.5 + 2.0:
            return False, "insufficient-commit-headroom"
        return True, "measured-headroom"
    except (KeyError, TypeError, ValueError, OverflowError):
        return False, "invalid-memory-telemetry"


class GPUPreloadQueue:
    def __init__(self, profile_path: Path, checkpoint_size: int):
        self.profile_path = profile_path
        self.checkpoint_size = checkpoint_size
        self.pending: list[QueuedPreload] = []
        self.sequence = 0
        self.last_reason = "not-evaluated"

    def submit(self, name: str, priority: int,
               start: Callable[[], object]) -> None:
        heapq.heappush(self.pending, QueuedPreload(priority, self.sequence,
                                                   name, start))
        self.sequence += 1

    def try_start(self, vae_ready: dict) -> object | None:
        if not self.pending:
            return None
        try:
            with self.profile_path.open("r", encoding="utf-8") as source:
                profile = json.load(source)
        except (OSError, ValueError):
            self.last_reason = "no-valid-prior-vocoder-profile"
            return None
        admitted, reason = overlap_admission(vae_ready, profile,
                                             self.checkpoint_size)
        self.last_reason = reason
        if not admitted:
            return None
        request = heapq.heappop(self.pending)
        return request.start()
