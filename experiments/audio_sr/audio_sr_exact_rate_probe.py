"""Compare bounded exact-rate SoX resampling with the old 1-kHz grid.

This is a conditioning-stage timing/shape probe. It does not run models or
change an installed effect, and waveform differences are not a quality score.
"""
import experiment_paths

import argparse
import json
import time

import numpy as np
import torch
import torchaudio
from audio_sr_condition_resample import exact_round_trip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--target-hz", type=int, default=29625)
    args = parser.parse_args()
    if not 2000 <= args.target_hz <= 48000:
        parser.error("target-hz must be between 2000 and 48000")
    rng = np.random.default_rng(42)
    wave = rng.standard_normal(245760).astype(np.float32) * 0.05
    grid_hz = min(48000, ((args.target_hz + 999) // 1000) * 1000)
    started = time.perf_counter()
    source = torch.from_numpy(wave)
    grid = torchaudio.functional.resample(
        torchaudio.functional.resample(source, 48000, grid_hz), grid_hz, 48000)
    grid_seconds = time.perf_counter() - started
    started = time.perf_counter()
    exact = exact_round_trip(wave, args.target_hz, args.ffmpeg)
    exact_seconds = time.perf_counter() - started
    n = min(len(grid), len(exact))
    grid_np = grid.numpy()[:n]
    print(json.dumps({"target_hz": args.target_hz, "grid_hz": grid_hz,
                      "source_samples": len(wave), "grid_samples": len(grid),
                      "exact_samples": len(exact), "grid_seconds": round(grid_seconds, 3),
                      "exact_seconds": round(exact_seconds, 3),
                      "relative_rmse_grid_vs_exact": round(float(np.sqrt(np.mean(
                          (grid_np - exact[:n]) ** 2)) / (np.sqrt(np.mean(exact[:n] ** 2)) + 1e-12)), 6)},
                     indent=2))


if __name__ == "__main__":
    main()
