"""Reassemble saved bounded AudioSR windows with alternate level policies.

This is an offline listening diagnostic. It does not run a model or edit a job.
The four-window policy approximates a longer level-matching interval; it is
not equivalent to running the model with longer inference windows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "effects" / "audio_sr"))
from linux_dml_windows import assemble_windows, plan_windows  # noqa: E402


def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(samples, dtype=np.float64) ** 2)))


def describe(samples: np.ndarray) -> dict:
    return {"peak": float(np.max(np.abs(samples))),
            "rms": rms(samples),
            "over_full_scale_samples": int(np.count_nonzero(np.abs(samples) > 1.0))}


def run(input_path: Path, saved_path: Path, work: Path, output_dir: Path) -> dict:
    source, rate = sf.read(input_path, dtype="float32", always_2d=True)
    saved, saved_rate = sf.read(saved_path, dtype="float32", always_2d=True)
    if rate != 48_000 or saved_rate != rate or source.shape != saved.shape:
        raise ValueError("Expected matching 48 kHz source and saved output")
    if source.shape[1] not in (1, 2):
        raise ValueError("Expected mono or stereo audio")
    source = np.ascontiguousarray(source.T)
    windows = plan_windows(source.shape[1], 128)
    parts = [[np.load(work / f"channel_{channel:02d}_window_{window.index:05d}"
                      / "result.npy", allow_pickle=False)
              for window in windows] for channel in range(source.shape[0])]
    current = assemble_windows(parts, windows, source.shape[1],
                               "intel-per-channel", source)
    error = float(np.max(np.abs(current.T - saved)))
    if error > 2e-6:
        raise ValueError(f"Saved job does not match these windows: max error {error}")
    raw = assemble_windows(parts, windows, source.shape[1], "off")
    global_gain = [rms(source[channel]) / max(rms(raw[channel]), 1e-12)
                   for channel in range(source.shape[0])]
    global_rms = np.asarray([raw[channel] * global_gain[channel]
                             for channel in range(source.shape[0])], dtype=np.float32)
    grouped_parts = [[part.copy() for part in channel] for channel in parts]
    grouped_gains = []
    for offset in range(0, len(windows), 4):
        group = windows[offset:offset + 4]
        start = group[0].start
        stop = group[-1].start + group[-1].valid
        gains = []
        for channel in range(source.shape[0]):
            gain = rms(source[channel, start:stop]) / max(
                rms(raw[channel, start:stop]), 1e-12)
            gains.append(gain)
            for window in group:
                grouped_parts[channel][window.index] *= gain
        grouped_gains.append({"first_window": group[0].index,
                              "last_window": group[-1].index,
                              "gains": gains})
    four_window_rms = assemble_windows(grouped_parts, windows, source.shape[1], "off")
    output_dir.mkdir(parents=True, exist_ok=False)
    variants = {"source": source, "saved_current": current, "raw_no_rms": raw,
                "global_rms": global_rms, "four_window_rms": four_window_rms}
    for name, audio in variants.items():
        sf.write(output_dir / f"{name}.wav", audio.T, rate, subtype="FLOAT")
    report = {"status": "complete", "model_inference": False,
              "saved_max_abs_error": error, "windows": len(windows),
              "global_gain": global_gain, "four_window_gains": grouped_gains,
              "levels": {name: describe(audio) for name, audio in variants.items()},
              "files": {name: str(output_dir / f"{name}.wav") for name in variants}}
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n",
                                             encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--saved-output", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.saved_output, args.work, args.output_dir),
                     indent=2))


if __name__ == "__main__":
    main()
