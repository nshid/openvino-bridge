"""Checkpointed two- or four-window GPU VAE -> GPU vocoder reuse trial.

Reads completed AudioSR fixtures but writes only to a fresh trial directory.
The VAE process exits before the vocoder model is loaded. Both grouped and
fresh-worker paths use the same worker code and validate saved outputs.
"""

from __future__ import annotations
import experiment_paths

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

from audio_sr_gpu_vae_trial import memory_snapshot
from audio_sr_parallel_tile_trial import (
    _compare as compare_tiles,
    _read_waveform,
    _stop_tree,
    _validate_paths,
)
from audio_sr_vae_window_reuse_trial import _compare as compare_mel
from audio_sr_gpu_vae_trial import _load_latent
import numpy as np


TILE_SAMPLES = 128 * 480


def _run_worker(args, label: str, command: list[str], output: Path) -> dict:
    output.mkdir()
    log_path = args.output_dir / f"{label}.log"
    started = time.monotonic()
    minimum_free = memory_snapshot()["available_physical_gib"]
    print(f"trial=worker-start name={label}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   cwd=Path(__file__).parent)
        try:
            while process.poll() is None:
                minimum_free = min(minimum_free,
                                   memory_snapshot()["available_physical_gib"])
                if minimum_free < args.min_running_free_gib:
                    raise MemoryError(f"{label}: system RAM below running floor")
                if time.monotonic() - started > args.timeout_seconds:
                    raise TimeoutError(f"{label}: worker timed out")
                time.sleep(0.5)
            if process.returncode:
                raise RuntimeError(f"{label}: worker exited {process.returncode}; see {log_path}")
        finally:
            _stop_tree(process)
    result = {"wall_seconds": round(time.monotonic() - started, 3),
              "minimum_free_ram_gib": round(minimum_free, 3),
              "log": str(log_path)}
    print(f"trial=worker-complete name={label} seconds={result['wall_seconds']:.2f}",
          flush=True)
    return result


def _vae(args, label: str, indexes: list[int], output: Path) -> dict:
    sources = [args.latent_inputs[index] for index in indexes]
    references = [args.work_dirs[index] / "decoded.npz" for index in indexes]
    command = [str(args.gpu_python),
               str(experiment_paths.runtime_file("audio_sr_vae_window_reuse_trial.py")),
               "--worker", "--latent-inputs", *(str(path) for path in sources),
               "--references", *(str(path) for path in references),
               "--output-dir", str(output), "--gpu-python", str(args.gpu_python),
               "--checkpoint", str(args.checkpoint),
               "--audiosr-site-packages", str(args.audiosr_site_packages),
               "--adapter-index", str(args.adapter_index),
               "--min-start-free-gib", str(args.min_start_free_gib),
               "--min-running-free-gib", str(args.min_running_free_gib),
               "--gpu-reserve-mib", str(args.gpu_reserve_mib),
               "--confirm-job-stopped", "--confirm-gpu-risk",
               *(["--allow-short-tail"] if args.allow_short_tail else [])]
    result = _run_worker(args, label, command, output)
    comparisons = []
    for local, reference in enumerate(references):
        metrics = compare_mel(output / f"decoded_{local:02d}.npz", reference)
        comparisons.append({"window": indexes[local], **metrics})
        if metrics["relative_rmse"] > 0.001 or metrics["max_abs_difference"] > 0.01:
            raise ValueError(f"{label}: decoded mel differs for window {indexes[local]}")
    result["mel_comparisons"] = comparisons
    result["worker"] = json.loads((output / "worker.json").read_text(encoding="utf-8"))
    return result


def _prepare_handoff(args, indexes: list[int], vae_output: Path, phase: Path) -> list[Path]:
    work_dirs = []
    for local, index in enumerate(indexes):
        work = phase / f"handoff_{index:02d}"
        work.mkdir()
        shutil.copyfile(vae_output / f"decoded_{local:02d}.npz", work / "decoded.npz")
        shutil.copyfile(args.work_dirs[index] / "prepared.npz", work / "prepared.npz")
        work_dirs.append(work)
    return work_dirs


def _vocoder(args, label: str, indexes: list[int], work_dirs: list[Path],
             output: Path) -> dict:
    command = [str(args.gpu_python),
               str(experiment_paths.runtime_file("audio_sr_vocoder_window_reuse_trial.py")),
               "--worker", "--work-dirs", *(str(path) for path in work_dirs),
               "--output-dir", str(output), "--gpu-python", str(args.gpu_python),
               "--checkpoint", str(args.checkpoint),
               "--generator-source", str(args.generator_source),
               "--adapter-index", str(args.adapter_index),
               "--min-start-free-gib", str(args.min_start_free_gib),
               "--min-running-free-gib", str(args.min_running_free_gib),
               "--gpu-reserve-mib", str(args.gpu_reserve_mib),
               "--confirm-job-stopped", "--confirm-gpu-risk",
               *(["--allow-short-tail"] if args.allow_short_tail else [])]
    result = _run_worker(args, label, command, output)
    comparisons = []
    for local, index in enumerate(indexes):
        for tile in range(1 if args.allow_short_tail else 4):
            name = f"vocoder_tile_{tile:03d}.npz"
            candidate = _read_waveform(output / f"window_{local:02d}" / name,
                                       TILE_SAMPLES)
            reference = _read_waveform(args.work_dirs[index] / name, TILE_SAMPLES)
            metrics = compare_tiles(candidate, reference)
            comparisons.append({"window": index, "tile": tile, **metrics})
            if (metrics["rmse"] > 1e-4 or metrics["max_abs_difference"] > 0.005
                    or metrics["correlation"] < 0.9999):
                raise ValueError(f"{label}: waveform differs for window {index} tile {tile}")
    result["tile_comparisons"] = comparisons
    result["worker"] = json.loads((output / "worker.json").read_text(encoding="utf-8"))
    return result


def _grouped(args) -> dict:
    phase = args.output_dir / "grouped"
    phase.mkdir()
    started = time.monotonic()
    vae_output = phase / "vae"
    indexes = list(range(len(args.latent_inputs)))
    vae = _vae(args, "grouped_vae", indexes, vae_output)
    handoff = _prepare_handoff(args, indexes, vae_output, phase)
    vocoder = _vocoder(args, "grouped_vocoder", indexes, handoff, phase / "vocoder")
    return {"wall_seconds": round(time.monotonic() - started, 3),
            "vae": vae, "vocoder": vocoder}


def _fresh(args) -> dict:
    phase = args.output_dir / "fresh"
    phase.mkdir()
    started = time.monotonic()
    windows = []
    for index in (0, 1):
        vae_output = phase / f"vae_{index}"
        vae = _vae(args, f"fresh_vae_{index}", [index], vae_output)
        handoff = _prepare_handoff(args, [index], vae_output, phase)
        vocoder = _vocoder(args, f"fresh_vocoder_{index}", [index], handoff,
                           phase / f"vocoder_{index}")
        windows.append({"window": index, "vae": vae, "vocoder": vocoder})
    return {"wall_seconds": round(time.monotonic() - started, 3), "windows": windows}


def _paired(args) -> dict:
    """Four-window control: existing two-window VAE/vocoder schedule."""
    phase = args.output_dir / "paired"
    phase.mkdir()
    started = time.monotonic()
    pairs = []
    for indexes in ([0, 1], [2, 3]):
        label = f"pair_{indexes[0]}_{indexes[1]}"
        vae_output = phase / f"vae_{label}"
        vae = _vae(args, f"paired_vae_{label}", indexes, vae_output)
        handoff = _prepare_handoff(args, indexes, vae_output, phase)
        vocoder = _vocoder(args, f"paired_vocoder_{label}", indexes, handoff,
                           phase / f"vocoder_{label}")
        pairs.append({"windows": indexes, "vae": vae, "vocoder": vocoder})
    return {"wall_seconds": round(time.monotonic() - started, 3), "pairs": pairs}


def run(args):
    if not args.confirm_job_stopped or not args.confirm_gpu_risk:
        raise ValueError("Confirm the Audacity job is stopped and accept GPU risk")
    if (len(args.latent_inputs) not in (2, 4)
            or len(args.work_dirs) != len(args.latent_inputs)
            or len({path.resolve() for path in args.latent_inputs}) != len(args.latent_inputs)
            or len({path.resolve() for path in args.work_dirs}) != len(args.work_dirs)):
        raise ValueError("Select two or four distinct saved windows")
    if args.allow_short_tail and len(args.latent_inputs) != 2:
        raise ValueError("The isolated short-tail group requires exactly two windows")
    if (args.adapter_index != 0 or args.timeout_seconds <= 0
            or not 0 < args.min_running_free_gib < args.min_start_free_gib
            or not 64 <= args.gpu_reserve_mib <= 512
            or any(not math.isfinite(value) for value in
                   (args.timeout_seconds, args.min_running_free_gib,
                    args.min_start_free_gib))):
        raise ValueError("Invalid adapter, timeout, or memory limits")
    for source, work in zip(args.latent_inputs, args.work_dirs):
        if not source.is_file():
            raise FileNotFoundError(source)
        _validate_paths(work, args.output_dir)
        if args.allow_short_tail:
            if _load_latent(source, allow_short_tail=True).shape != (1, 16, 16, 32):
                raise ValueError("Short-tail trial requires two saved 1.28-second latents")
            with np.load(work / "decoded.npz", allow_pickle=False) as decoded:
                if decoded["decoded"].shape != (1, 128, 256):
                    raise ValueError("Short-tail decoded reference must have 128 frames")
            with np.load(work / "prepared.npz", allow_pickle=False) as prepared:
                if prepared["lowpass_mel"].shape != (128, 256):
                    raise ValueError("Short-tail prepared reference must have 128 frames")
        for tile in range(1 if args.allow_short_tail else 4):
            if not (work / f"vocoder_tile_{tile:03d}.npz").is_file():
                raise FileNotFoundError(f"Missing reference tile {tile}: {work}")
    for path in (args.gpu_python, args.checkpoint, args.generator_source):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not (args.audiosr_site_packages / "audiosr" / "latent_diffusion").is_dir():
        raise FileNotFoundError(args.audiosr_site_packages)
    args.output_dir.mkdir(parents=True)
    control = "fresh" if len(args.latent_inputs) == 2 else "paired"
    order = ([control, "grouped"] if getattr(args, "fresh_first", False)
             else ["grouped", control])
    report = {"status": "started", "production_modified": False,
              "short_tail_frames": 128 if args.allow_short_tail else None,
              "order": order,
              "latents": [str(path) for path in args.latent_inputs],
              "references": [str(path) for path in args.work_dirs],
              "note": "VAE worker exits before vocoder starts; same-session timings include cold-start effects."}
    report_path = args.output_dir / "report.json"
    try:
        for arm in order:
            report[arm] = (_grouped(args) if arm == "grouped" else
                           _fresh(args) if arm == "fresh" else _paired(args))
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        grouped = report["grouped"]["wall_seconds"]
        baseline = report[control]["wall_seconds"]
        report["seconds_saved"] = round(baseline - grouped, 3)
        report["speedup"] = round(baseline / grouped, 3)
        report["status"] = "passed"
    except (OSError, ValueError, RuntimeError, TimeoutError, MemoryError) as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {key: report.get(key) for key in
               ("status", "production_modified", "seconds_saved", "speedup", "error")
               if key in report}
    summary["report"] = str(report_path)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if report["status"] == "passed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--work-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-python", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--generator-source", type=Path, required=True)
    parser.add_argument("--audiosr-site-packages", type=Path, required=True)
    parser.add_argument("--adapter-index", type=int, default=0)
    parser.add_argument("--timeout-seconds", type=float, default=240)
    parser.add_argument("--min-start-free-gib", type=float, default=5.0)
    parser.add_argument("--min-running-free-gib", type=float, default=3.5)
    parser.add_argument("--gpu-reserve-mib", type=int, default=128)
    parser.add_argument("--allow-short-tail", action="store_true",
                        help="Compare two saved 1.28-second tails with fresh and reused models")
    parser.add_argument("--fresh-first", action="store_true",
                        help="Reverse A/B order to check cold-start bias")
    parser.add_argument("--confirm-job-stopped", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, TimeoutError, MemoryError) as exc:
        print(f"trial=error type={type(exc).__name__} detail={exc}",
              file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
