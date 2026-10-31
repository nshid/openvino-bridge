from __future__ import annotations

import unittest

from audio_sr_ddpm_batch_probe import TIMESTEPS, _inputs, _timing_summary


class DdpmBatchProbeTests(unittest.TestCase):
    def test_warm_median_ignores_outlier(self):
        summary = _timing_summary([25.0, 26.0, 60.0, 24.0, 25.5])
        self.assertEqual(summary["warm_seconds"], 25.5)
        self.assertEqual(summary["warm_mad_seconds"], 0.5)
        self.assertEqual(len(summary["warm_samples_seconds"]), 5)

    def test_invalid_timing_rejected(self):
        for samples in ([], [0.0], [float("nan")], [float("inf")]):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                _timing_summary(samples)

    def test_representative_timesteps(self):
        self.assertEqual(TIMESTEPS, (981, 751, 501, 251, 21))

    def test_cases_are_reproducible_and_distinct(self):
        first = _inputs(1)
        repeated = _inputs(1)
        second = _inputs(2)
        self.assertEqual(tuple(value.shape for value in first),
                         ((1, 16, 128, 32),) * 3)
        self.assertTrue((first[0] == repeated[0]).all())
        self.assertFalse((first[0] == second[0]).all())


if __name__ == "__main__":
    unittest.main()
