"""Blend overlapping EnCodec decodes without changing the audio duration."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def generated_context_codes(audio_ids: np.ndarray, context_tokens: int,
                            codebooks: int) -> np.ndarray:
    """Keep the actual generated codebook tail in its mono/stereo order."""
    if (audio_ids.ndim != 4 or audio_ids.shape[:3] != (1, 1, codebooks)
            or audio_ids.shape[-1] < context_tokens or context_tokens <= 0):
        raise ValueError("Invalid generated MusicGen context shape")
    codes = audio_ids[0, 0, :, -context_tokens:].copy()
    if not np.issubdtype(codes.dtype, np.integer) or np.any(codes < 0) or np.any(
            codes >= 2048):
        raise ValueError("Invalid generated MusicGen context codebooks")
    return codes


def read_float_wav(path: Path) -> np.ndarray:
    """Read the 32 kHz float WAV format emitted by the MusicGen bridge."""
    raw = path.read_bytes()
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Not a WAV: {path}")
    fmt, channels, rate = struct.unpack_from("<HHI", raw, 20)
    if (fmt, rate) != (3, 32000) or channels not in (1, 2):
        raise ValueError(f"Expected 32 kHz float mono/stereo WAV: {path}")
    nbytes = struct.unpack_from("<I", raw, 40)[0]
    if nbytes != len(raw) - 44 or nbytes % (4 * channels):
        raise ValueError(f"Invalid WAV payload: {path}")
    audio = np.frombuffer(raw, dtype="<f4", offset=44).reshape(-1, channels).T
    if not np.isfinite(audio).all():
        raise ValueError(f"Nonfinite samples: {path}")
    return audio


def blend_context_tail(previous: np.ndarray, decoded: np.ndarray,
                       context_samples: int, fade_samples: int = 640) -> np.ndarray:
    """Fade the previous tail into the same-time context in the next decode.

    ``decoded`` contains context followed by new audio. The caller retains
    ``decoded[..., context_samples:]`` after this blend. Both arrays may be
    mono ``[frames]`` or stereo ``[channels, frames]``.
    """
    if (previous.ndim not in (1, 2) or decoded.ndim != previous.ndim
            or previous.shape[:-1] != decoded.shape[:-1]
            or not 2 <= fade_samples <= context_samples
            or previous.shape[-1] < context_samples
            or decoded.shape[-1] <= context_samples):
        raise ValueError("Invalid MusicGen overlap or channel layout")
    if not np.isfinite(previous[..., -fade_samples:]).all() or not np.isfinite(
            decoded[..., context_samples - fade_samples:context_samples + 1]).all():
        raise ValueError("Nonfinite MusicGen seam samples")
    phase = np.linspace(0, np.pi, fade_samples, dtype=np.float64)
    gain = (0.5 - 0.5 * np.cos(phase)).astype(np.float32)
    result = previous.copy()
    old = previous[..., -fade_samples:]
    overlap = decoded[..., context_samples - fade_samples:context_samples]
    result[..., -fade_samples:] = old * (1.0 - gain) + overlap * gain
    return result
