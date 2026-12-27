"""Check the DenseUNet patch stream compensates the model's output delay."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "effects" / "noise_suppression"))
from denseunet_noise_probe import process_patches


class DelayedSession:
    patch_size = 128
    delay = 384

    def __init__(self):
        self.samples = np.empty(0, dtype=np.float32)

    def run_patch(self, patch):
        start = len(self.samples)
        self.samples = np.concatenate((self.samples, patch))
        offsets = np.arange(start, start + self.patch_size) - self.delay
        output = np.zeros(self.patch_size, dtype=np.float32)
        valid = offsets >= 0
        output[valid] = self.samples[offsets[valid]]
        return output


class DenseUnetAlignmentTest(unittest.TestCase):
    def test_delay_and_tail_are_compensated(self):
        source = np.arange(513, dtype=np.float32) / 1024
        np.testing.assert_array_equal(process_patches(source, DelayedSession()), source)


if __name__ == "__main__":
    unittest.main()
