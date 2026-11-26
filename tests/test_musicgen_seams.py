"""Check MusicGen continuation token identity and time-preserving overlap."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from effects.music_generation.musicgen_seams import (
    blend_context_tail, generated_context_codes,
)


def main() -> None:
    # Stereo codebooks alternate left/right. Reusing the tail must retain all
    # codebook IDs and their order instead of encoding a waveform a second time.
    all_codes = np.arange(8 * 1000, dtype=np.int64).reshape(1, 1, 8, 1000) % 2048
    expected = all_codes[0, 0, :, -250:].copy()
    actual = generated_context_codes(all_codes, 250, 8)
    assert np.array_equal(actual, expected)
    actual[0, 0] = 999
    assert all_codes[0, 0, 0, -250] != 999

    rate = 32000
    t = np.arange(rate, dtype=np.float32) / rate
    previous = np.stack((np.sin(2 * np.pi * 220 * t),
                         np.sin(2 * np.pi * 330 * t))).astype(np.float32)
    untouched = previous.copy()
    context = previous[:, -rate // 2:].copy()
    context += np.array([[0.02], [-0.03]], dtype=np.float32)
    future = np.zeros((2, 100), np.float32)
    future[:, 0] = context[:, -1] + np.array([0.001, -0.002], np.float32)
    decoded = np.concatenate((context, future), axis=1)
    repaired = blend_context_tail(previous, decoded, context.shape[1], 640)
    assert repaired.shape == previous.shape
    assert np.array_equal(repaired[:, :-640], previous[:, :-640])
    assert np.array_equal(repaired[:, -640], previous[:, -640])
    assert np.allclose(repaired[:, -1], context[:, -1], atol=1e-7)
    assert np.allclose(future[:, 0] - repaired[:, -1], [0.001, -0.002], atol=1e-7)
    assert np.array_equal(previous, untouched)
    mono = blend_context_tail(previous[0], decoded[0], context.shape[1], 640)
    assert mono.shape == previous[0].shape
    print("MusicGen token continuation and stereo/mono seam blend: OK")


if __name__ == "__main__":
    main()
