"""Check the DeepFilterNet3 handoff length and long-selection boundaries."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from deepfilternet3_worker import CHUNK, OVERLAP, segment_bounds, write_float32_wav
from denseunet_noise_probe import read_wav_selection


class DeepFilterNet3WorkerTest(unittest.TestCase):
    def test_segment_boundaries_cover_full_selection(self):
        frames = 2 * CHUNK + 123
        self.assertEqual(list(segment_bounds(frames)), [
            (0, CHUNK), (CHUNK - OVERLAP, CHUNK),
            (2 * CHUNK - 2 * OVERLAP, frames - 2 * CHUNK + 2 * OVERLAP),
        ])

    def test_float_wav_preserves_stereo_samples_and_rate(self):
        source = np.array([[1.25, -1.5], [0.125, 0.75]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "denoised.wav"
            write_float32_wav(target, source, 48_000)
            recovered, rate = read_wav_selection(target, 0.0, None, max_seconds=None)
            self.assertEqual(rate, 48_000)
            np.testing.assert_array_equal(recovered, source)


if __name__ == "__main__":
    unittest.main()
