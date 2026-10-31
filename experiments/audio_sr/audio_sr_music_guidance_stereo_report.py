"""Compare isolated stereo AudioSR guidance trials with their unchanged source."""

from __future__ import annotations
import experiment_paths

import argparse
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import soundfile as sf
from scipy import signal

RATE = 48_000


def read(path: Path) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float64", always_2d=True)
    if rate != RATE or audio.shape[1] != 2 or not np.isfinite(audio).all():
        raise ValueError(f"Expected finite 48 kHz stereo audio: {path}")
    return audio


def rms(audio: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.square(audio), axis=0))


def band_rms(audio: np.ndarray, low: int, high: int) -> list[float]:
    spectrum = np.fft.rfft(audio - audio.mean(axis=0), axis=0)
    frequencies = np.fft.rfftfreq(audio.shape[0], 1 / RATE)
    mask = (frequencies >= low) & (frequencies < high)
    if low == 0:
        mask[0] = False
    energy = 2 * np.sum(np.abs(spectrum[mask]) ** 2, axis=0)
    return (np.sqrt(energy) / audio.shape[0]).tolist()


def envelope(audio: np.ndarray, half_second: int = RATE // 2) -> list[dict]:
    rows = []
    for start in range(0, len(audio) - half_second + 1, half_second):
        left, right = rms(audio[start:start + half_second])
        rows.append({"start_seconds": round(start / RATE, 2),
                     "left_rms": float(left), "right_rms": float(right),
                     "balance_db": float(20 * np.log10((left + 1e-12) / (right + 1e-12)))})
    return rows


def lowband_comparison(source: np.ndarray, output: np.ndarray) -> list[dict]:
    sos = signal.butter(6, 3800, fs=RATE, output="sos")
    original = signal.sosfiltfilt(sos, source, axis=0)
    candidate = signal.sosfiltfilt(sos, output, axis=0)
    result = []
    for channel in range(2):
        x = original[:, channel] - original[:, channel].mean()
        y = candidate[:, channel] - candidate[:, channel].mean()
        gain = float(np.dot(x, y) / np.dot(x, x))
        result.append({"channel": channel, "correlation": float(np.corrcoef(x, y)[0, 1]),
                       "gain_vs_source": gain,
                       "relative_rmse_after_gain": float(np.sqrt(np.mean((y - gain * x) ** 2)) /
                                                         np.sqrt(np.mean(y ** 2)))})
    return result


def analyze(source: np.ndarray, output: np.ndarray, source_rows: list[dict]) -> dict:
    if output.shape != source.shape:
        raise ValueError(f"Output shape {output.shape} differs from source {source.shape}")
    rows = envelope(output)
    deviations = [row["balance_db"] - original["balance_db"]
                  for row, original in zip(rows, source_rows)]
    suspect = [abs(value) for row, value in zip(rows, deviations)
               if 2 <= row["start_seconds"] < 7]
    focus = output[2 * RATE:7 * RATE]
    return {
        "frames": len(output), "seconds": len(output) / RATE,
        "rms_by_channel": rms(output).tolist(),
        "peak_by_channel": np.max(np.abs(output), axis=0).tolist(),
        "band_rms_by_channel": {f"{low}-{high}Hz": band_rms(output, low, high)
                                for low, high in [(0, 3800), (3800, 8000),
                                                  (8000, 16000), (16000, 24000)]},
        "focus_2_to_7s": {
            "peak_by_channel": np.max(np.abs(focus), axis=0).tolist(),
            "band_rms_by_channel": {f"{low}-{high}Hz": band_rms(focus, low, high)
                                    for low, high in [(0, 3800), (3800, 8000),
                                                      (8000, 16000), (16000, 24000)]},
        },
        "lowband_vs_source": lowband_comparison(source, output),
        "max_balance_deviation_db_2_to_7s": max(suspect),
        "half_second_balance_deviation_db": deviations,
        "half_second_envelope": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--candidate", action="append", required=True,
                        help="NAME=absolute-path-to-WAV; may be repeated")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    source = read(args.source)
    source_rows = envelope(source)
    report = {"source": str(args.source), "source_metrics": analyze(source, source, source_rows),
              "candidates": {}}
    for item in args.candidate:
        name, separator, path = item.partition("=")
        if not separator or not name or name in report["candidates"]:
            raise ValueError(f"Use a unique NAME=path for each candidate: {item}")
        output = read(Path(path))
        report["candidates"][name] = {"path": path, **analyze(source, output, source_rows)}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"status": "measured", "report": str(args.report),
                      "summary": {name: {
                          "max_balance_deviation_db_2_to_7s": values["max_balance_deviation_db_2_to_7s"],
                          "band_3800_8000Hz": values["band_rms_by_channel"]["3800-8000Hz"]}
                          for name, values in report["candidates"].items()}}, indent=2))


if __name__ == "__main__":
    main()
