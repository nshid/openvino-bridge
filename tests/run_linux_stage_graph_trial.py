"""Isolated AudioSR trial with a bounded CPU/GPU dependency graph.

The CPU prepares one future group while a single GPU worker handles the
current neural stage. This script leaves Audacity and installed settings alone.
Use a fresh output path; it deliberately does not resume partial trials.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "effects/audio_sr"))
import bounded_stage_graph as graph
import linux_dml_backend as backend


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration-seconds", type=float, required=True)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--guidance", type=float, default=2.6)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--vocoder-tiles-per-worker", type=int, choices=range(5), default=4)
    options = parser.parse_args()
    if options.duration_seconds <= 0 or not 1 <= options.steps <= 100:
        parser.error("Invalid duration or step count")
    if options.output.exists() or options.output.with_name(options.output.name + ".audiosr-work").exists():
        parser.error("Use a fresh output path")
    config = json.loads(options.config.read_text(encoding="utf-8"))["super_resolution"]
    checkpoint = Path(config["pytorch_checkpoint"])
    if not checkpoint.is_file():
        parser.error("AudioSR Basic checkpoint is missing")
    audio, rate = sf.read(options.input, dtype="float32", always_2d=True)
    audio = audio[:round(options.duration_seconds * rate)]
    if not len(audio) or audio.shape[1] not in (1, 2) or not np.isfinite(audio).all():
        parser.error("Input must contain finite mono or stereo audio")
    if rate != backend.RATE:
        divisor = math.gcd(rate, backend.RATE)
        audio = resample_poly(audio, backend.RATE // divisor, rate // divisor,
                              axis=0).astype(np.float32)
    channels = np.ascontiguousarray(audio.T)
    windows = backend.plan_windows(channels.shape[1], 512)
    groups = [[(channel, window) for window in windows[start:start + backend.MAX_GROUP]]
              for channel in range(len(channels))
              for start in range(0, len(windows), backend.MAX_GROUP)]
    work = options.output.with_name(options.output.name + ".audiosr-work")
    work.mkdir(parents=True)
    settings = SimpleNamespace(checkpoint=checkpoint, steps=options.steps,
                               guidance=options.guidance, seed=42, threads=2,
                               windows_per_channel=len(windows), precision=options.precision,
                               window_seconds="5.12", min_running_free_gib=2.5,
                               require_gpu_vocoder=True,
                               vocoder_tiles_per_worker=options.vocoder_tiles_per_worker,
                               output_rms="intel-per-channel")
    (work / "run.json").write_text(json.dumps({
        "schema": 1, "backend": "linux-bounded-dml-graph-trial",
        "input": str(options.input), "checkpoint": str(checkpoint),
        "duration_seconds": options.duration_seconds, "steps": options.steps,
        "guidance": options.guidance, "precision": options.precision,
        "vocoder_tiles_per_worker": options.vocoder_tiles_per_worker,
        "groups": len(groups)}, indent=2) + "\n", encoding="utf-8")
    started = time.monotonic()
    active: dict[int, list[tuple[int, int]]] = {}

    def run_stage(group_index: int, stage: str) -> None:
        group = groups[group_index]
        items = [(channel, window.index) for channel, window in group]
        if stage == "prepare":
            selected = []
            for channel, window in group:
                folder = work / f"channel_{channel:02d}_window_{window.index:05d}"
                folder.mkdir(exist_ok=True)
                source = np.zeros(512 * 480, dtype=np.float32)
                source[:window.valid] = channels[channel, window.start:window.start + window.valid]
                if np.any(source):
                    backend.atomic_npy(folder / "source.npy", source)
                    selected.append((channel, window.index))
                else:
                    backend.atomic_npy(folder / "result.npy", source)
            active[group_index] = selected
        selected = active.get(group_index, [])
        if selected:
            backend._run_stage(settings, stage, selected, work,
                               sum(len(prior) for prior in groups[:group_index]),
                               len(channels) * len(windows))
        if stage == "finish":
            for channel, index in items:
                folder = work / f"channel_{channel:02d}_window_{index:05d}"
                if not backend._valid_result(folder / "result.npy", 512):
                    raise RuntimeError(f"Invalid result for channel {channel} window {index}")

    def event(kind: str, node: graph.Node) -> None:
        print(f"graph={kind} group={node.group} stage={node.stage} "
              f"resource={node.resource} elapsed_seconds={time.monotonic()-started:.1f}",
              flush=True)

    graph.execute(graph.plan(len(groups)), run_stage, event)
    parts = [[np.load(work / f"channel_{channel:02d}_window_{window.index:05d}" /
                      "result.npy", allow_pickle=False) for window in windows]
             for channel in range(len(channels))]
    output = backend.assemble_windows(parts, windows, channels.shape[1],
                                      settings.output_rms, channels)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    backend.write_float32(options.output, output, backend.RATE)
    print(json.dumps({"status": "complete", "output": str(options.output),
                      "groups": len(groups), "elapsed_seconds": round(time.monotonic()-started, 1),
                      "peak": float(np.max(np.abs(output))),
                      "rms": float(np.sqrt(np.mean(output.astype(np.float64)**2)))},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
