"""Isolated, resumable FP16/FP32 listening comparison using one saved DDIM fixture."""

from __future__ import annotations
import experiment_paths

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

from audio_sr_ddim_trajectory_trial import _atomic_json, _compare, _hash


def _copy_verified(source: Path, destination: Path) -> None:
    if destination.is_file():
        if _hash(destination) != _hash(source):
            raise RuntimeError(f"Existing comparison file differs: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_name(destination.name + ".pending")
    shutil.copyfile(source, pending)
    if _hash(pending) != _hash(source):
        raise RuntimeError(f"Incomplete copy: {source}")
    os.replace(pending, destination)


def setup(reference: Path, output: Path) -> dict:
    if reference.resolve() == output.resolve():
        raise RuntimeError("Comparison directory must differ from the original trial")
    source_report = json.loads((reference / "report.json").read_text(encoding="utf-8"))
    if source_report.get("status") != "completed_comparison":
        raise RuntimeError("Original FP16 trajectory is not complete")
    source_gpu_report = json.loads((reference / "gpu_trajectory.json").read_text(encoding="utf-8"))
    if source_gpu_report.get("status") != "complete":
        raise RuntimeError("Original FP16 GPU trajectory is not complete")
    fixture_path = reference / "fixture.npz"
    fixture_report = json.loads((reference / "fixture.json").read_text(encoding="utf-8"))
    if _hash(fixture_path) != fixture_report["fixture_sha256"]:
        raise RuntimeError("Original conditioner/DDIM fixture failed checksum")
    with np.load(fixture_path, allow_pickle=False) as fixture:
        cond = fixture["cond"]
        noises = fixture["noises"]
        if cond.shape != (1, 16, 64, 32) or noises.shape != (50, 1, 16, 64, 32):
            raise RuntimeError("Unexpected saved conditioner or DDIM noise shape")
        cond_sha256 = hashlib.sha256(cond.tobytes()).hexdigest()
        noise_sha256 = hashlib.sha256(noises.tobytes()).hexdigest()
    required = ["fixture.npz", "fixture.json", "cpu_trajectory.json",
                "cpu_50step_5p12s.wav"]
    required += [f"cpu/step_{index:03d}.npy" for index in range(1, 51)]
    required += ["cpu/vocoder_input/decoded.npz", "cpu/vocoder_input/prepared.npz"]
    # Reuse only immutable reference artifacts. New FP32 steps/decoded mel/tiles
    # are written under output/gpu, never in the original reference directory.
    for name in required:
        _copy_verified(reference / name, output / name)
    report = {"status": "ready", "production_modified": False,
              "reference_dir": str(reference.resolve()),
              "fixture_sha256": fixture_report["fixture_sha256"],
              "conditioner_sha256": cond_sha256,
              "ddim_noise_sha256": noise_sha256,
              "fp16_audio": str((reference / "gpu_50step_5p12s.wav").resolve()),
              "note": "The FP16 and FP32 trajectories start from one saved conditioner tensor, starting latent, and per-step DDIM noise sequence. Both are decoded and vocoded by the same CPU stages."}
    manifest = output / "controlled_precision_setup.json"
    if manifest.is_file():
        prior = json.loads(manifest.read_text(encoding="utf-8"))
        if prior != report:
            raise RuntimeError("Existing comparison directory has a different reference")
    else:
        _atomic_json(manifest, report)
    return report


def compare(reference: Path, output: Path) -> dict:
    from audio_sr_runner import read_pcm_wav

    setup_report = json.loads((output / "controlled_precision_setup.json").read_text(encoding="utf-8"))
    if setup_report["reference_dir"] != str(reference.resolve()):
        raise RuntimeError("Reference directory changed")
    with np.load(output / "fixture.npz", allow_pickle=False) as fixture:
        cond = fixture["cond"].copy()
    if cond.shape != (1, 16, 64, 32) or not np.isfinite(cond).all():
        raise RuntimeError("Invalid saved conditioner tensor")
    fp16_trajectory = json.loads((reference / "gpu_trajectory.json").read_text(encoding="utf-8"))
    fp32_trajectory = json.loads((output / "gpu_trajectory.json").read_text(encoding="utf-8"))
    if fp32_trajectory.get("status") != "complete" or fp32_trajectory.get("precision") != "fp32":
        raise RuntimeError("FP32 trajectory is incomplete or uses wrong precision")
    previous, previous_rate = read_pcm_wav(reference / "gpu_50step_5p12s.wav")
    current, current_rate = read_pcm_wav(output / "gpu_50step_5p12s.wav")
    if (previous_rate != 48000 or current_rate != 48000
            or previous.numel() != 512 * 480 or current.numel() != 512 * 480):
        raise RuntimeError("Expected matching 5.12-second 48 kHz mono WAVs")
    a = previous.detach().numpy().reshape(-1)
    b = current.detach().numpy().reshape(-1)
    reference_latent = np.load(reference / "gpu" / "step_050.npy", allow_pickle=False)
    current_latent = np.load(output / "gpu" / "step_050.npy", allow_pickle=False)
    report = {"status": "passed", "production_modified": False,
              "fixture_sha256": setup_report["fixture_sha256"],
              "fp16_audio": str((reference / "gpu_50step_5p12s.wav").resolve()),
              "fp32_audio": str((output / "gpu_50step_5p12s.wav").resolve()),
              "waveform_fp32_vs_fp16": _compare(b, a),
              "latent_fp32_vs_fp16": _compare(current_latent, reference_latent),
              "fp16_peak": float(np.max(np.abs(a))), "fp32_peak": float(np.max(np.abs(b))),
              "fp16_rms": float(np.sqrt(np.mean(a.astype(np.float64)**2))),
              "fp32_rms": float(np.sqrt(np.mean(b.astype(np.float64)**2))),
              "fp16_step_seconds": round(sum(row["seconds"] for row in fp16_trajectory["steps"]
                                               if row.get("seconds") is not None), 3),
              "fp32_step_seconds": round(sum(row["seconds"] for row in fp32_trajectory["steps"]
                                               if row.get("seconds") is not None), 3),
              "note": "The same saved conditioner and DDIM noise were used, with the same CPU VAE decoder/vocoder. This is a 5.12-second mono sample, not a production stereo benchmark or a repeated same-session speed measurement. Listen at matched playback level; the WAVs have not been normalized."}
    _atomic_json(output / "controlled_precision_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("setup", "compare"), required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = setup(args.reference_dir, args.output_dir) if args.stage == "setup" else compare(args.reference_dir, args.output_dir)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
