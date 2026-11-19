"""Verify two saved Windows stereo jobs can serve as a common source reference."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-50", type=Path, required=True)
    parser.add_argument("--job-100", type=Path, required=True)
    args = parser.parse_args()
    inputs = []
    for steps, job in ((50, args.job_50), (100, args.job_100)):
        manifest = json.loads((job / "output.wav.audiosr-work/run.json").read_text())
        expected = {"steps": steps, "guidance": 3.5, "seed": 42,
                    "channels": 2, "sample_rate": 48_000,
                    "chunk_samples": 245_760, "overlap_samples": 4_800}
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise ValueError(f"{job.name}: {key} is {manifest.get(key)!r}, expected {value!r}")
        if manifest.get("output_rms", "off") != "off":
            raise ValueError(f"{job.name}: expected raw output level policy")
        if manifest.get("ddpm_backend") != "directml-fp32-experimental-v1":
            raise ValueError(f"{job.name}: expected FP32 DirectML diffusion")
        if not (job / "output.wav").is_file():
            raise FileNotFoundError(job / "output.wav")
        audio, rate = sf.read(job / "input.wav", dtype="float32", always_2d=True)
        if rate != 48_000 or audio.shape[1] != 2 or len(audio) < 486_720:
            raise ValueError(f"{job.name}: source is not 10.14 seconds of stereo 48 kHz")
        inputs.append(audio[:486_720])
    if not np.array_equal(inputs[0], inputs[1]):
        raise ValueError("Saved Windows jobs do not have identical first 10.14 seconds")
    print("saved_windows_jobs=validated source_prefix_exact=true channels=2 "
          "rate=48000 prefix_samples=486720 steps=50,100 guidance=3.5 seed=42",
          flush=True)


if __name__ == "__main__":
    main()
