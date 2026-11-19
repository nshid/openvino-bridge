"""AudioSR bounded stereo geometry and source level checks."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "effects/audio_sr"))
from linux_dml_windows import assemble_windows, plan_windows


class BoundedWindowsTests(unittest.TestCase):
    def test_stereo_assembly_retains_length_and_independent_channel_level(self):
        length = 145_000
        windows = plan_windows(length)
        self.assertEqual([w.start for w in windows], [0, 56_640, 113_280])
        source = np.stack((np.full(length, .12, np.float32),
                           np.full(length, .03, np.float32)))
        parts = [[np.full(w.samples, .5, np.float32) for w in windows]
                 for _ in range(2)]
        output = assemble_windows(parts, windows, length, source=source)
        self.assertEqual(output.shape, source.shape)
        np.testing.assert_allclose(output, source, atol=1e-6)

    def test_short_tail_and_missing_output_are_rejected(self):
        windows = plan_windows(70_000)
        self.assertEqual(windows[-1].valid, 13_360)
        with self.assertRaises(ValueError):
            assemble_windows([[np.ones(w.samples, np.float32) for w in windows[:-1]]],
                             windows, 70_000, output_rms="off")

    def test_crossfade_uses_windows_endpoint_weights(self):
        windows = plan_windows(120_000)
        parts = [[np.zeros(w.samples, np.float32) if w.index == 0
                  else np.ones(w.samples, np.float32) for w in windows]]
        output = assemble_windows(parts, windows, 120_000, output_rms="off")[0]
        boundary = windows[1].start
        self.assertEqual(float(output[boundary]), 0.0)
        self.assertAlmostEqual(float(output[boundary + 4_799]), 1.0, places=6)
        self.assertAlmostEqual(float(output[boundary + 2_399]), 2_399 / 4_799,
                               places=6)


if __name__ == "__main__":
    unittest.main()
