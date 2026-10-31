"""Exact-rate SoX resampling for AudioSR conditioning.

Intel's Audacity effect downsamples to the integer rate inferred from twice
the spectral cutoff and then upsamples to 48 kHz. FFmpeg's SoX resampler keeps
that rate without TorchAudio's very large irrational-ratio kernel.
"""

from __future__ import annotations

import subprocess

import numpy as np


def exact_round_trip(wave: np.ndarray, target_hz: int, ffmpeg: str = "ffmpeg") -> np.ndarray:
    if wave.ndim != 1 or wave.dtype != np.float32 or not 2000 <= target_hz <= 48000:
        raise ValueError("Expected mono float32 waveform and 2–48 kHz target rate")
    if target_hz == 48000:
        return wave.copy()
    filters = (f"aresample={target_hz}:resampler=soxr:precision=28,"
               "aresample=48000:resampler=soxr:precision=28")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
               "-f", "f32le", "-ar", "48000", "-ac", "1", "-i", "pipe:0",
               "-af", filters, "-f", "f32le", "-ar", "48000", "-ac", "1", "pipe:1"]
    result = subprocess.run(command, input=wave.astype("<f4", copy=False).tobytes(),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=60, check=False)
    if result.returncode:
        raise RuntimeError("Exact-rate AudioSR conditioning resample failed: "
                           + result.stderr.decode("utf-8", errors="replace"))
    if len(result.stdout) % 4:
        raise RuntimeError("Exact-rate AudioSR resampler returned a partial float32 sample")
    output = np.frombuffer(result.stdout, dtype="<f4").copy()
    if not len(output) or not np.isfinite(output).all():
        raise RuntimeError("Exact-rate AudioSR resampler returned invalid audio")
    return output
