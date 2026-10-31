import unittest

import numpy as np

from audio_sr_silence_matrix import (chunk_plan, make_cases, make_phone_like_cases,
                                    natural_tail_bounds, preflight)
from audio_sr_silence_policy import classify_windows


class SilenceMatrixTests(unittest.TestCase):
    def test_natural_ending_bounds_keep_the_original_final_window(self):
        rate = 48_000
        start, length = natural_tail_bounds(round(192.84 * rate), rate)
        self.assertEqual((start / rate, length / rate), (180.72, 12.12))
        plan = chunk_plan(length, rate)
        self.assertEqual([item["start_seconds"] for item in plan], [0, 5.02, 10.04])
        self.assertEqual((start + plan[-1]["start_frame"]) / rate, 190.76)

    def test_tail_shape_and_whole_silent_middle_window(self):
        rate = 100
        head = np.ones((710, 2), dtype=np.float32) * 0.1
        continuation = np.ones((324, 2), dtype=np.float32) * 0.1
        quiet = np.ones((208, 2), dtype=np.float32) * 0.001
        cases = make_cases(head, continuation, quiet, rate)
        tail, _ = cases["tail_zero_7p10"]
        self.assertEqual(len(tail), 710)
        self.assertTrue(np.all(tail[502:] == 0))
        plan = chunk_plan(len(tail), rate)
        self.assertEqual([p["start_frame"] for p in plan], [0, 502])
        self.assertEqual(plan[-1]["window_seconds"], 2.56)
        tail_window = preflight(tail, rate)[-1]
        self.assertTrue(tail_window["source"]["exact_zero"])
        self.assertEqual(tail_window["frontend_gain"], [None, None])
        self.assertTrue(tail_window["frontend_input_remains_zero"])
        internal, _ = cases["internal_silent_window_13p46"]
        self.assertTrue(preflight(internal, rate)[1]["source"]["exact_zero"])
        self.assertEqual(preflight(internal, rate)[1]["frontend_gain"], [None, None])

    def test_short_gap_shares_window_with_music(self):
        rate = 100
        head = np.ones((710, 2), dtype=np.float32) * 0.1
        continuation = np.ones((324, 2), dtype=np.float32) * 0.1
        quiet = np.ones((208, 2), dtype=np.float32) * 0.001
        cases = make_cases(head, continuation, quiet, rate)
        internal, _ = cases["internal_gap_4p90"]
        self.assertEqual(len(chunk_plan(len(internal), rate)), 1)
        self.assertFalse(preflight(internal, rate)[0]["source"]["exact_zero"])
        self.assertTrue(np.all(internal[150:250] == 0))

    def test_phone_like_mono_pause_and_matched_tails(self):
        rate = 8000
        cases = make_phone_like_cases(rate)
        zero, regions = cases["phone_like_zero_tail_12p10"]
        quiet, _ = cases["phone_like_quiet_tail_12p10"]
        self.assertEqual(zero.shape, (round(12.1 * rate), 1))
        self.assertEqual(regions, [[2.2, 3.4], [10.04, 12.1]])
        self.assertTrue(np.array_equal(zero[:round(10.04 * rate)],
                                       quiet[:round(10.04 * rate)]))
        self.assertTrue(np.all(zero[round(2.2 * rate):round(3.4 * rate)] == 0))
        self.assertTrue(np.all(zero[round(10.04 * rate):] == 0))
        self.assertGreater(float(np.max(np.abs(quiet[round(10.04 * rate):]))), 0)
        self.assertTrue(preflight(zero, rate)[-1]["source"]["exact_zero"])
        self.assertFalse(preflight(quiet, rate)[-1]["source"]["exact_zero"])
        starts = [item["start_frame"] for item in chunk_plan(len(zero), rate)]
        self.assertEqual([item["decision"] for item in classify_windows(
            zero, starts, round(5.12 * rate), rate)],
            ["process_normally", "process_normally", "exact_zero_window"])
        self.assertEqual([item["decision"] for item in classify_windows(
            quiet, starts, round(5.12 * rate), rate)],
            ["process_normally", "process_normally", "near_silent_final_window"])
        lead, _ = cases["phone_like_quiet_lead_12p10"]
        middle, _ = cases["phone_like_quiet_middle_12p10"]
        self.assertGreater(float(np.max(np.abs(lead[:round(2.1 * rate)]))), 0)
        self.assertGreater(float(np.max(np.abs(middle[round(2.2 * rate):round(3.4 * rate)]))), 0)
        self.assertTrue(np.array_equal(lead[round(3.6 * rate):round(6.7 * rate)],
                                       zero[round(3.6 * rate):round(6.7 * rate)]))
        self.assertTrue(np.array_equal(middle[round(3.6 * rate):round(6.7 * rate)],
                                       zero[round(3.6 * rate):round(6.7 * rate)]))
        self.assertEqual(classify_windows(lead, starts, round(5.12 * rate), rate)[0]["decision"],
                         "process_normally")


if __name__ == "__main__":
    unittest.main()
