"""Checks for the output-only source RMS restoration."""

import unittest

from audio_sr_window_level import source_rms_gain


class SourceRmsGainTests(unittest.TestCase):
    def test_independent_channel_gains_restore_stereo_balance(self):
        source_left = [0.12] * 128
        source_right = [0.03] * 128
        output_left = [0.24] * 128
        output_right = [0.12] * 128
        left_gain, _, _ = source_rms_gain(source_left, output_left)
        right_gain, _, _ = source_rms_gain(source_right, output_right)
        self.assertAlmostEqual(left_gain, 0.5)
        self.assertAlmostEqual(right_gain, 0.25)
        self.assertAlmostEqual(output_left[0] * left_gain, 0.12, places=6)
        self.assertAlmostEqual(output_right[0] * right_gain, 0.03, places=6)

    def test_quiet_and_zero_windows(self):
        zeros = [0.0] * 128
        noise = [0.2] * 128
        self.assertEqual(source_rms_gain(zeros, noise)[0], 0.0)
        self.assertEqual(source_rms_gain(zeros, zeros)[0], 1.0)
        self.assertEqual(source_rms_gain(noise, zeros)[0], 1.0)

    def test_mismatched_or_nonfinite_input_fails(self):
        with self.assertRaises(ValueError):
            source_rms_gain([0, 0], [0, 0, 0])
        with self.assertRaises(ValueError):
            source_rms_gain([float('nan')], [0])


if __name__ == "__main__":
    unittest.main()
