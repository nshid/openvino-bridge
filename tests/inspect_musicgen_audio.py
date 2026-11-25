"""Report objective properties of a MusicGen float WAV and its continuation seam."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np


def inspect(path: Path, seconds: int, seam_seconds: int, channels: int = 1) -> dict:
    raw = path.read_bytes()
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE" \
            or raw[12:16] != b"fmt " or raw[36:40] != b"data":
        raise ValueError("Expected the bridge's 44-byte float WAV header")
    fmt, file_channels, rate = struct.unpack_from("<HHI", raw, 20)
    data_bytes = struct.unpack_from("<I", raw, 40)[0]
    if (fmt, file_channels, rate) != (3, channels, 32000) or data_bytes != len(raw) - 44:
        raise ValueError(f"Expected {channels}-channel 32 kHz IEEE float WAV")
    audio = np.frombuffer(raw, dtype="<f4", offset=44)
    if audio.size != seconds * rate * channels or not np.isfinite(audio).all():
        raise ValueError("Unexpected duration or nonfinite audio")
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    if peak == 0 or rms == 0:
        raise ValueError("MusicGen output is silent")
    report = {"seconds": seconds, "sample_rate": rate, "channels": channels,
              "frames": int(audio.size // channels),
              "peak": peak, "rms": rms}
    seam = seam_seconds * rate * channels
    if 0 < seam < audio.size:
        quarter = rate * channels // 4
        before = audio[seam - quarter:seam].astype(np.float64)
        after = audio[seam:seam + quarter].astype(np.float64)
        preceding = audio[seam - channels:seam].astype(np.float64)
        following = audio[seam:seam + channels].astype(np.float64)
        report["seam"] = {
            "seconds": seam_seconds,
            "sample_jump": float(np.max(np.abs(following - preceding))),
            "rms_before_250ms": float(np.sqrt(np.mean(before ** 2))),
            "rms_after_250ms": float(np.sqrt(np.mean(after ** 2))),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--seam-seconds", type=int, default=20)
    parser.add_argument("--channels", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    print(json.dumps(inspect(args.wav, args.seconds, args.seam_seconds, args.channels), indent=2))


if __name__ == "__main__":
    main()
