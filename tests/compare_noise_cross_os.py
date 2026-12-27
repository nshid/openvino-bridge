"""Compare Windows and Linux denoiser WAVs from the same source."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "effects" / "noise_suppression"))
from denseunet_noise_probe import read_wav_selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows_dir", type=Path)
    parser.add_argument("linux_dir", type=Path)
    parser.add_argument("--variants", nargs="+", required=True)
    args = parser.parse_args()
    source, rate = read_wav_selection(args.windows_dir / "source.wav", 0, None,
                                      max_seconds=None)
    source_rms = float(np.sqrt(np.mean(np.square(source.astype(np.float64)))))
    report = {"sample_rate": rate, "frames": len(source),
              "channels": source.shape[1], "source_rms": source_rms,
              "variants": {}}
    for variant in args.variants:
        windows, windows_rate = read_wav_selection(
            args.windows_dir / f"{variant}.wav", 0, None, max_seconds=None)
        linux, linux_rate = read_wav_selection(
            args.linux_dir / f"{variant}.wav", 0, None, max_seconds=None)
        if windows_rate != rate or linux_rate != rate or windows.shape != source.shape or linux.shape != source.shape:
            raise ValueError(f"Rate, duration, or channel mismatch: {variant}")
        if not np.isfinite(windows).all() or not np.isfinite(linux).all():
            raise ValueError(f"Non-finite audio: {variant}")
        difference = linux.astype(np.float64) - windows.astype(np.float64)
        windows_rms = float(np.sqrt(np.mean(np.square(windows.astype(np.float64)))))
        linux_rms = float(np.sqrt(np.mean(np.square(linux.astype(np.float64)))))
        rmse = float(np.sqrt(np.mean(np.square(difference))))
        report["variants"][variant] = {
            "windows_rms": windows_rms,
            "linux_rms": linux_rms,
            "windows_peak": float(np.max(np.abs(windows))),
            "linux_peak": float(np.max(np.abs(linux))),
            "cross_os_rmse": rmse,
            "cross_os_relative_rmse": rmse / max(windows_rms, 1e-12),
            "cross_os_max_abs_difference": float(np.max(np.abs(difference))),
        }
    path = args.windows_dir / "cross_os_comparison.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
