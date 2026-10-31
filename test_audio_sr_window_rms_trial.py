import unittest

import numpy as np

from audio_sr_window_rms_trial import guarded_linked_window, match_window_rms


class WindowRmsTests(unittest.TestCase):
    def test_per_channel_matches_each_source_rms(self):
        t = np.arange(1000, dtype=np.float32) / 1000
        source = np.stack([0.1 * np.sin(t * 20), 0.02 * np.sin(t * 20)], axis=1)
        processed = np.stack([0.2 * np.sin(t * 20), 0.2 * np.sin(t * 20)], axis=1)
        result, detail = match_window_rms(source, processed, linked=False)
        np.testing.assert_allclose(result, source, atol=1e-7)
        np.testing.assert_allclose(detail["applied_gain"], [0.5, 0.1], atol=1e-6)

    def test_linked_uses_one_gain_for_stereo(self):
        source = np.full((1000, 2), (0.1, 0.01), np.float32)
        processed = np.full((1000, 2), (0.2, 0.2), np.float32)
        result, detail = match_window_rms(source, processed, linked=True)
        self.assertEqual(detail["applied_gain"][0], detail["applied_gain"][1])
        np.testing.assert_array_equal(result[:, 0], result[:, 1])

    def test_zero_source_window_cannot_create_output(self):
        source = np.zeros((100, 1), np.float32)
        processed = np.ones((100, 1), np.float32) * 0.2
        result, _ = match_window_rms(source, processed, linked=False)
        np.testing.assert_array_equal(result, source)

    def test_peak_guard_is_reported(self):
        source = np.ones((100, 1), np.float32) * 1.1
        processed = np.ones((100, 1), np.float32) * 0.1
        result, detail = match_window_rms(source, processed, linked=False)
        self.assertTrue(detail["peak_guarded"][0])
        self.assertLess(np.max(np.abs(result)), 1.0)

    def test_guarded_linked_attenuates_large_rise_without_stereo_shift(self):
        source = np.full((100, 2), (0.1, 0.05), np.float32)
        processed = source * 2
        result, detail = guarded_linked_window(source, processed)
        np.testing.assert_allclose(result, source, atol=1e-7)
        self.assertTrue(detail["attenuated"])
        self.assertAlmostEqual(detail["applied_gain"], 0.5)

    def test_guarded_linked_leaves_small_rise_and_lower_output_untouched(self):
        source = np.full((100, 1), 0.1, np.float32)
        for multiplier in (0.5, 1.2, 1.25):
            processed = source * multiplier
            result, detail = guarded_linked_window(source, processed)
            np.testing.assert_array_equal(result, processed)
            self.assertFalse(detail["attenuated"])

    def test_guarded_linked_zero_source_is_for_pre_bypass(self):
        source = np.zeros((100, 2), np.float32)
        processed = np.full_like(source, 0.2)
        result, detail = guarded_linked_window(source, processed)
        np.testing.assert_array_equal(result, processed)
        self.assertFalse(detail["attenuated"])


if __name__ == "__main__":
    unittest.main()
