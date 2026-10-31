import unittest

import numpy as np

from audio_sr_tail_ab import variants


class TailABTests(unittest.TestCase):
    def test_preserves_pre_fade_and_uses_per_channel_gain(self):
        source = np.array([[0.1, 0.2], [0.1, 0.2], [0.01, 0.02],
                           [-0.01, -0.02], [0.01, 0.02], [-0.01, -0.02]],
                          dtype=np.float32)
        processed = np.full_like(source, 0.5)
        restored, bypass, gains = variants(source, processed, 2, 0, 0.5, 1)
        np.testing.assert_array_equal(restored[0], processed[0])
        np.testing.assert_array_equal(bypass[0], processed[0])
        np.testing.assert_array_equal(bypass[2:], source[2:])
        self.assertGreater(gains[0], gains[1])
        self.assertLess(restored[-1, 0], restored[-1, 1])


if __name__ == "__main__":
    unittest.main()
