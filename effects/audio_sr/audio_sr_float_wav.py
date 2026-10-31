"""Write a floating point WAV handoff so source-RMS peaks are not clipped."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def write_float32(path: Path, channels_first: np.ndarray, rate: int = 48000) -> None:
    if channels_first.ndim != 2 or channels_first.shape[0] not in (1, 2) \
            or channels_first.shape[1] == 0 or rate <= 0:
        raise ValueError("Expected nonempty mono or stereo channels-first audio")
    if not np.isfinite(channels_first).all():
        raise ValueError("Cannot write non-finite AudioSR samples")
    channels = channels_first.shape[0]
    payload = np.ascontiguousarray(channels_first.T, dtype="<f4").tobytes()
    if len(payload) + 36 > 0xFFFFFFFF:
        raise ValueError("AudioSR WAV exceeds the RIFF size limit")
    header = (b"RIFF" + struct.pack("<I", len(payload) + 36) + b"WAVE"
              + b"fmt " + struct.pack("<IHHIIHH", 16, 3, channels, rate,
                                       rate * channels * 4, channels * 4, 32)
              + b"data" + struct.pack("<I", len(payload)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as output:
        output.write(header)
        output.write(payload)
