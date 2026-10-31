"""Compare a completed AudioSR job with an external demo pair, without modifying audio."""

from __future__ import annotations
import experiment_paths

import argparse
import json
import os
from math import gcd
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import soundfile as sf
from scipy import signal


def read(path: Path):
    data, rate = sf.read(path, dtype="float64", always_2d=True)
    info = sf.info(path)
    return data.mean(axis=1), rate, {"path": str(path), "rate": rate,
                                     "frames": info.frames, "channels": info.channels,
                                     "subtype": info.subtype, "seconds": round(info.duration, 5),
                                     "mean": float(np.mean(data)),
                                     "rms": float(np.sqrt(np.mean(data ** 2))),
                                     "ac_rms": float(np.std(data)),
                                     "peak": float(np.max(np.abs(data)))}


def at_rate(data, source_rate, target_rate):
    if source_rate == target_rate:
        return data
    common = gcd(source_rate, target_rate)
    return signal.resample_poly(data, target_rate // common, source_rate // common)


def lowpass(data, rate, cutoff=3800):
    return signal.sosfiltfilt(signal.butter(6, cutoff, fs=rate, output="sos"), data)


def align(reference, candidate, rate):
    limit = min(len(reference), len(candidate), rate * 8)
    ref = lowpass(reference[:limit], rate)
    other = lowpass(candidate[:limit], rate)
    cross = signal.correlate(other, ref, mode="full", method="fft")
    lags = signal.correlation_lags(len(other), len(ref), mode="full")
    eligible = np.flatnonzero(np.abs(lags) <= rate // 4)
    lag = int(lags[eligible[np.argmax(cross[eligible])]])
    if lag >= 0:
        x, y = reference[:len(candidate) - lag], candidate[lag:]
    else:
        x, y = reference[-lag:], candidate[:len(reference) + lag]
    length = min(len(x), len(y))
    return x[:length], y[:length], lag


def band_rms(data, rate, low, high):
    spec = np.fft.rfft(data)
    frequencies = np.fft.rfftfreq(len(data), 1 / rate)
    mask = (frequencies >= low) & (frequencies < high)
    energy = np.sum(np.abs(spec[mask]) ** 2) * 2
    if low == 0:
        energy -= abs(spec[0]) ** 2  # DC has no negative-frequency partner.
    return float(np.sqrt(energy) / len(data))


def compare(reference, candidate, rate):
    x, y, lag = align(reference, candidate, rate)
    x_low, y_low = lowpass(x, rate), lowpass(y, rate)
    x_ac, y_ac = x_low - np.mean(x_low), y_low - np.mean(y_low)
    gain = float(np.dot(x_ac, y_ac) / np.dot(x_ac, x_ac))
    return {"lag_samples": lag, "lag_ms": round(lag / rate * 1000, 3),
            "aligned_seconds": round(len(x) / rate, 4),
            "lowband_correlation": float(np.corrcoef(x_low, y_low)[0, 1]),
            "lowband_gain_vs_reference": gain,
            "lowband_relative_rmse_after_gain": float(np.sqrt(np.mean((gain*x_ac-y_ac)**2)) /
                                                      np.sqrt(np.mean(y_ac**2))),
            "candidate_mean": float(np.mean(y)),
            "candidate_ac_rms": float(np.std(y)),
            "candidate_band_rms": {f"{lo}-{hi}Hz": band_rms(y, rate, lo, hi)
                                   for lo, hi in [(0, 3800), (3800, 8000), (8000, 16000), (16000, 24000)]},
            "one_second_rms": [round(float(np.sqrt(np.mean(y[i:i+rate]**2))), 6)
                               for i in range(0, len(y)-rate+1, rate)]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--demo", type=Path, required=True)
    parser.add_argument("--job-input", type=Path, required=True)
    parser.add_argument("--job-output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    audio = {}
    meta = {}
    for key, path in [("source", args.source), ("demo", args.demo),
                      ("job_input", args.job_input), ("job_output", args.job_output)]:
        audio[key], rate, meta[key] = read(path)
        audio[key] = at_rate(audio[key], rate, 48000)
    comparisons = {"source_vs_job_input": compare(audio["source"], audio["job_input"], 48000),
                   "source_vs_demo": compare(audio["source"], audio["demo"], 48000),
                   "source_vs_job_output": compare(audio["source"], audio["job_output"], 48000),
                   "demo_vs_job_output": compare(audio["demo"], audio["job_output"], 48000)}
    report = {"files": meta, "comparisons": comparisons}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
