"""Report objective properties of a MusicGen float WAV and its continuation seam."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np


def inspect(path: Path, seconds: int, seam_seconds: int) -> dict:
    raw = path.read_bytes()
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE" \
            or raw[12:16] != b"fmt " or raw[36:40] != b"data":
        raise ValueError("Expected the bridge's 44-byte float WAV header")
    fmt, channels, rate = struct.unpack_from("<HHI", raw, 20)
    data_bytes = struct.unpack_from("<I", raw, 40)[0]
    if (fmt, channels, rate) != (3, 1, 32000) or data_bytes != len(raw) - 44:
        raise ValueError("Expected mono 32 kHz IEEE float WAV")
    audio = np.frombuffer(raw, dtype="<f4", offset=44)
    if audio.size != seconds * rate or not np.isfinite(audio).all():
        raise ValueError("Unexpected duration or nonfinite audio")
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    if peak == 0 or rms == 0:
        raise ValueError("MusicGen output is silent")
    report = {"seconds": seconds, "sample_rate": rate, "frames": int(audio.size),
              "peak": peak, "rms": rms}
    seam = seam_seconds * rate
    if 0 < seam < audio.size:
        quarter = rate // 4
        before = audio[seam - quarter:seam].astype(np.float64)
        after = audio[seam:seam + quarter].astype(np.float64)
        report["seam"] = {
            "seconds": seam_seconds,
            "sample_jump": float(abs(float(audio[seam]) - float(audio[seam - 1]))),
            "rms_before_250ms": float(np.sqrt(np.mean(before ** 2))),
            "rms_after_250ms": float(np.sqrt(np.mean(after ** 2))),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--seam-seconds", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(inspect(args.wav, args.seconds, args.seam_seconds), indent=2))


if __name__ == "__main__":
    main()
