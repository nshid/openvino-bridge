"""Window geometry and stereo assembly for bounded Linux AudioSR stages."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RATE = 48_000
OVERLAP = 4_800  # Same 100 ms overlap as the OpenVINO bridge.
SUPPORTED_FRAMES = (128, 256, 512, 1024)


@dataclass(frozen=True)
class Window:
    index: int
    start: int
    valid: int
    frames: int

    @property
    def samples(self) -> int:
        return self.frames * 480


def plan_windows(length: int, frames: int = 128) -> list[Window]:
    """Plan fixed model shapes, padding only the final window for inference."""
    if length <= 0 or frames not in SUPPORTED_FRAMES:
        raise ValueError("AudioSR requires positive audio length and supported frame count")
    width = frames * 480
    hop = width - OVERLAP
    windows = []
    start = 0
    while start < length:
        windows.append(Window(len(windows), start, min(width, length - start), frames))
        if start + width >= length:
            break
        start += hop
    return windows


def assemble_windows(parts: list[list[np.ndarray]], windows: list[Window],
                     length: int, output_rms: str = "intel-per-channel",
                     source: np.ndarray | None = None) -> np.ndarray:
    """Apply source RMS on valid samples, then overlap add each channel."""
    if not windows or len(parts) not in (1, 2) or any(len(p) != len(windows) for p in parts):
        raise ValueError("Missing channel or window outputs")
    if output_rms not in ("off", "intel-per-channel"):
        raise ValueError("Unsupported output RMS policy")
    if output_rms != "off" and (source is None or source.shape != (len(parts), length)):
        raise ValueError("RMS matching requires the original per-channel audio")
    result = np.zeros((len(parts), length), dtype=np.float64)
    weights = np.zeros(length, dtype=np.float64)
    for window in windows:
        begin, end = window.start, window.start + window.valid
        if begin < 0 or end > length:
            raise ValueError("Window exceeds selected audio")
        fade = np.ones(window.valid, dtype=np.float64)
        width = min(OVERLAP, window.valid)
        if window.index:
            fade[:width] *= np.linspace(0.0, 1.0, width, dtype=np.float64)
        if window.index + 1 < len(windows):
            fade[-width:] *= np.linspace(1.0, 0.0, width, dtype=np.float64)
        weights[begin:end] += fade
        for channel, channel_parts in enumerate(parts):
            data = np.asarray(channel_parts[window.index], dtype=np.float64)
            if data.ndim != 1 or len(data) < window.valid or not np.isfinite(data).all():
                raise ValueError("Invalid bounded stage output")
            data = data[:window.valid]
            if source is not None and output_rms == "intel-per-channel":
                reference = source[channel, begin:end].astype(np.float64)
                target = np.sqrt(np.mean(reference ** 2))
                measured = np.sqrt(np.mean(data ** 2))
                data = data * (target / measured if measured > 1e-12 else 1.0)
            result[channel, begin:end] += data * fade
    if np.any(weights <= 0):
        raise ValueError("AudioSR assembly left uncovered samples")
    output = (result / weights).astype(np.float32)
    if not np.isfinite(output).all():
        raise ValueError("Non-finite assembled audio")
    return output
