"""Isolated GPU VAE/vocoder comparison on 12 distinct saved 5.12s windows.

Each group uses one VAE process followed by one vocoder process. The next
group receives fresh processes; no model runs concurrently on DirectML.
"""

from __future__ import annotations
import experiment_paths

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from audio_sr_gpu_vae_trial import memory_snapshot
from audio_sr_parallel_tile_trial import _compare as compare_waveform
from audio_sr_parallel_tile_trial import _read_waveform, _stop_tree
from audio_sr_vae_window_reuse_trial import _compare as compare_mel


SAMPLES_PER_TILE = 128 * 480
GROUP_SIZES = (4, 8, 12)


def group_plan(window_count: int, size: int) -> list[list[int]]:
    if window_count <= 0 or size <= 0:
        raise ValueError("Window count and group size must be positive")
    return [list(range(start, min(start + size, window_count)))
            for start in range(0, window_count, size)]


def discover(jobs: list[Path]) -> tuple[Path, list[dict]]:
    fixtures = []
    seen = set()
    checkpoint = None
    for job in jobs:
        manifest = json.loads((job / "run.json").read_text(encoding="utf-8"))
        steps = manifest.get("steps")
        if steps not in (50, 100):
            raise ValueError(f"Expected a completed 50- or 100-step job: {job}")
        current_checkpoint = Path(manifest["vocoder_checkpoint"])
        if checkpoint is None:
            checkpoint = current_checkpoint
        elif current_checkpoint != checkpoint:
            raise ValueError("Fixture jobs use different vocoder checkpoints")
        latents = list(job.rglob(f"step_{steps:03d}.npy"))
        for work in sorted(job.glob("channel_*.hybrid-vocoder")):
            decoded_path = work / "decoded.npz"
            prepared_path = work / "prepared.npz"
            if not decoded_path.is_file() or not prepared_path.is_file():
                continue
            with np.load(decoded_path, allow_pickle=False) as data:
                decoded = data["decoded"]
                if decoded.shape != (1, 512, 256) or decoded.dtype != np.float32:
                    continue
                if not np.isfinite(decoded).all():
                    raise ValueError(f"Nonfinite decoded mel: {decoded_path}")
                digest = hashlib.sha256(decoded.tobytes()).hexdigest()
            with np.load(prepared_path, allow_pickle=False) as data:
                prepared = data["lowpass_mel"]
                if prepared.shape != (512, 256) or not np.isfinite(prepared).all():
                    raise ValueError(f"Invalid prepared mel: {prepared_path}")
            for tile in range(4):
                if not (work / f"vocoder_tile_{tile:03d}.npz").is_file():
                    raise FileNotFoundError(f"Missing reference tile {tile}: {work}")
            if digest in seen:
                raise ValueError(f"Duplicate decoded window across selected jobs: {work}")
            seen.add(digest)
            stem = work.name.removesuffix(".hybrid-vocoder")
            aliases = (stem, stem.replace(".", "_"))
            matches = [path for path in latents
                       if any(alias in str(path.parent.parent) for alias in aliases)]
            if len(matches) != 1:
                raise ValueError(f"Expected one final DDIM latent for {work}; found {len(matches)}")
            latent = np.load(matches[0], allow_pickle=False, mmap_mode="r")
            if latent.shape != (1, 16, 64, 32) or latent.dtype != np.float32:
                raise ValueError(f"Unexpected latent shape/dtype: {matches[0]}")
            fixtures.append({"work": str(work), "latent": str(matches[0]),
                             "steps": steps, "mel_sha256": digest})
    if len(fixtures) != 12:
        raise ValueError(f"Expected exactly 12 distinct 512-frame windows, found {len(fixtures)}")
    if checkpoint is None or not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint, fixtures


def _run_worker(args, label: str, command: list[str], output: Path, timeout: float) -> dict:
    output.mkdir()
    log_path = args.output_dir / f"{label}.log"
    started = time.monotonic()
    minimum_free = memory_snapshot()["available_physical_gib"]
    print(f"trial=worker-start name={label} log={log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=Path(__file__).parent,
                                   stdout=log, stderr=subprocess.STDOUT)
        try:
            next_heartbeat = 15
            while process.poll() is None:
                elapsed = time.monotonic() - started
                minimum_free = min(minimum_free,
                                   memory_snapshot()["available_physical_gib"])
                if elapsed >= next_heartbeat:
                    print(f"trial=heartbeat name={label} elapsed_seconds={int(elapsed)} "
                          f"free_ram_gib={minimum_free:.2f}", flush=True)
                    next_heartbeat += 15
                if minimum_free < args.min_running_free_gib:
                    raise MemoryError(f"{label}: system RAM below running floor")
                if elapsed > timeout:
                    raise TimeoutError(f"{label}: exceeded {timeout:.0f} seconds")
                time.sleep(0.5)
            if process.returncode:
                raise RuntimeError(f"{label}: worker exited {process.returncode}; see {log_path}")
        finally:
            if process.poll() is None:
                _stop_tree(process)
    result = {"seconds": round(time.monotonic() - started, 3),
              "minimum_free_ram_gib": round(minimum_free, 3),
              "log": str(log_path)}
    print(f"trial=worker-complete name={label} seconds={result['seconds']}", flush=True)
    return result


def _group(args, fixtures: list[dict], size: int, group_number: int,
           checkpoint: Path) -> dict:
    tag = f"size_{size:02d}_group_{group_number:02d}"
    folder = args.output_dir / tag
    folder.mkdir()
    vae_dir = folder / "vae"
    work_dirs = [Path(item["work"]) for item in fixtures]
    latents = [Path(item["latent"]) for item in fixtures]
    vae_command = [str(args.gpu_python),
                   str(experiment_paths.runtime_file("audio_sr_vae_window_reuse_trial.py")),
                   "--worker", "--latent-inputs", *(str(path) for path in latents),
                   "--references", *(str(path / "decoded.npz") for path in work_dirs),
                   "--output-dir", str(vae_dir), "--gpu-python", str(args.gpu_python),
                   "--checkpoint", str(checkpoint),
                   "--audiosr-site-packages", str(args.audiosr_site_packages),
                   "--min-start-free-gib", str(args.min_start_free_gib),
                   "--min-running-free-gib", str(args.min_running_free_gib),
                   "--gpu-reserve-mib", str(args.gpu_reserve_mib),
                   "--confirm-job-stopped", "--confirm-gpu-risk"]
    began = time.monotonic()
    vae = _run_worker(args, f"{tag}_vae", vae_command, vae_dir,
                      90 + 45 * len(fixtures))
    handoffs = []
    mel_comparisons = []
    for index, source in enumerate(work_dirs):
        decoded = vae_dir / f"decoded_{index:02d}.npz"
        metrics = compare_mel(decoded, source / "decoded.npz")
        mel_comparisons.append({"window": index, **metrics})
        if metrics["relative_rmse"] > 0.001 or metrics["max_abs_difference"] > 0.01:
            raise ValueError(f"{tag}: VAE differs from saved reference at window {index}")
        handoff = folder / f"handoff_{index:02d}"
        handoff.mkdir()
        shutil.copyfile(decoded, handoff / "decoded.npz")
        shutil.copyfile(source / "prepared.npz", handoff / "prepared.npz")
        handoffs.append(handoff)
    vocoder_dir = folder / "vocoder"
    vocoder_command = [str(args.gpu_python),
                       str(experiment_paths.runtime_file("audio_sr_vocoder_window_reuse_trial.py")),
                       "--worker", "--work-dirs", *(str(path) for path in handoffs),
                       "--output-dir", str(vocoder_dir),
                       "--gpu-python", str(args.gpu_python),
                       "--checkpoint", str(checkpoint),
                       "--generator-source", str(args.generator_source),
                       "--tile-frames", "128",
                       "--min-start-free-gib", str(args.min_start_free_gib),
                       "--min-running-free-gib", str(args.min_running_free_gib),
                       "--gpu-reserve-mib", str(args.gpu_reserve_mib),
                       "--confirm-job-stopped", "--confirm-gpu-risk"]
    vocoder = _run_worker(args, f"{tag}_vocoder", vocoder_command, vocoder_dir,
                          90 + 70 * len(fixtures))
    vae_worker = json.loads((vae_dir / "worker.json").read_text(encoding="utf-8"))
    vocoder_worker = json.loads((vocoder_dir / "worker.json").read_text(encoding="utf-8"))
    gpu_samples = [row["gpu_after"] for row in vae_worker["outputs"]]
    gpu_samples.extend(row["gpu_after"] for row in vocoder_worker["windows"])
    waveform_comparisons = []
    for index, source in enumerate(work_dirs):
        for tile in range(4):
            name = f"vocoder_tile_{tile:03d}.npz"
            candidate = _read_waveform(vocoder_dir / f"window_{index:02d}" / name,
                                       SAMPLES_PER_TILE)
            reference = _read_waveform(source / name, SAMPLES_PER_TILE)
            waveform_comparisons.append({"window": index, "tile": tile,
                                         **compare_waveform(candidate, reference)})
    return {"tag": tag, "window_count": len(fixtures),
            "seconds": round(time.monotonic() - began, 3),
            "vae": vae, "vocoder": vocoder,
            "minimum_sampled_gpu_headroom_bytes": min(
                row["local_budget_bytes"] - row["local_usage_bytes"]
                for row in gpu_samples),
            "mel_vs_saved": mel_comparisons,
            "waveform_vs_saved": waveform_comparisons,
            "vocoder_output": str(vocoder_dir)}


def _compare_arms(reference: dict, candidate: dict) -> dict:
    metrics = []
    for index, (baseline, current) in enumerate(zip(reference["outputs"],
                                                    candidate["outputs"])):
        for tile in range(4):
            name = f"vocoder_tile_{tile:03d}.npz"
            a = _read_waveform(Path(current) / name, SAMPLES_PER_TILE)
            b = _read_waveform(Path(baseline) / name, SAMPLES_PER_TILE)
            row = {"window": index, "tile": tile, **compare_waveform(a, b)}
            metrics.append(row)
            if row["rmse"] > 0.0001 or row["max_abs_difference"] > 0.005 or row["correlation"] < 0.9999:
                raise ValueError(f"Group-size outputs differ at window {index}, tile {tile}")
    return {"windows_compared": len(candidate["outputs"]),
            "tiles_compared": len(metrics),
            "max_rmse": max(row["rmse"] for row in metrics),
            "max_abs_difference": max(row["max_abs_difference"] for row in metrics),
            "minimum_correlation": min(row["correlation"] for row in metrics)}


def run(args) -> int:
    checkpoint, fixtures = discover(args.jobs)
    if args.inspect_only:
        print(json.dumps({"status": "ready", "production_modified": False,
                          "checkpoint": str(checkpoint), "fixtures": fixtures}, indent=2))
        return 0
    if not args.confirm_job_stopped or not args.confirm_gpu_risk:
        raise ValueError("Confirm the Audacity job stopped and accept GPU risk")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a fresh output directory: {args.output_dir}")
    if any(args.output_dir.resolve().is_relative_to(job.resolve()) for job in args.jobs):
        raise ValueError("Trial output must not be inside a saved job")
    for path in (args.gpu_python, args.generator_source):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not (args.audiosr_site_packages / "audiosr" / "latent_diffusion").is_dir():
        raise FileNotFoundError(args.audiosr_site_packages)
    if not 3 <= args.min_running_free_gib < args.min_start_free_gib:
        raise ValueError("Invalid RAM floors")
    if not 64 <= args.gpu_reserve_mib <= 512:
        raise ValueError("Invalid GPU reserve")
    if memory_snapshot()["available_physical_gib"] < args.min_start_free_gib:
        raise MemoryError("System RAM below start floor")
    args.output_dir.mkdir(parents=True)
    report_path = args.output_dir / "report.json"
    report = {"status": "started", "production_modified": False,
              "fixture_count": len(fixtures), "fixture_sha256": [f["mel_sha256"] for f in fixtures],
              "group_sizes": list(GROUP_SIZES), "arms": [],
              "note": "Saved 50/100-step latents; tests GPU VAE/vocoder tail, not DDIM or all of Audacity."}

    def save():
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    save()
    baseline = None
    try:
        for size in GROUP_SIZES:
            print(f"trial=arm-start group_size={size}", flush=True)
            arm = {"group_size": size, "groups": [], "outputs": [], "seconds": 0}
            report["arms"].append(arm)
            save()
            started = time.monotonic()
            for group_number, indexes in enumerate(group_plan(len(fixtures), size)):
                subset = [fixtures[index] for index in indexes]
                report["active_group"] = {"size": size, "number": group_number,
                                          "fixture_indexes": indexes}
                save()
                group = _group(args, subset, size, group_number, checkpoint)
                arm["groups"].append(group)
                arm["outputs"].extend(str(Path(group["vocoder_output"]) /
                                          f"window_{local:02d}")
                                      for local in range(len(subset)))
                report.pop("active_group", None)
                save()
            arm["seconds"] = round(time.monotonic() - started, 3)
            if baseline is None:
                baseline = arm
            else:
                arm["vs_four"] = _compare_arms(baseline, arm)
                arm["speedup_vs_four"] = round(baseline["seconds"] / arm["seconds"], 3)
            arm["passed"] = True
            save()
            print(f"trial=arm-complete group_size={size} seconds={arm['seconds']}", flush=True)
        report["status"] = "passed"
    except (OSError, ValueError, RuntimeError, TimeoutError, MemoryError) as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
    save()
    print(json.dumps({"status": report["status"], "error": report.get("error"),
                      "arm_seconds": {a["group_size"]: a["seconds"] for a in report["arms"]},
                      "report": str(report_path)}, indent=2), flush=True)
    return 0 if report["status"] == "passed" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", nargs=4, type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-python", type=Path, required=True)
    parser.add_argument("--generator-source", type=Path, required=True)
    parser.add_argument("--audiosr-site-packages", type=Path, required=True)
    parser.add_argument("--min-start-free-gib", type=float, default=5.0)
    parser.add_argument("--min-running-free-gib", type=float, default=3.5)
    parser.add_argument("--gpu-reserve-mib", type=int, default=128)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--confirm-job-stopped", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    try:
        return run(parser.parse_args())
    except (OSError, ValueError, KeyError, RuntimeError, MemoryError) as exc:
        print(f"trial=error type={type(exc).__name__} detail={exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
