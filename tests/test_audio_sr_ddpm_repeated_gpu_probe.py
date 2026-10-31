import unittest

import numpy as np

from audio_sr_ddpm_repeated_gpu_probe import _case, _compare, _summary


class RepeatedGpuProbeTests(unittest.TestCase):
    def test_guidance_pair_uses_same_latent_and_timestep(self):
        x0, cond, t0, branch0 = _case(0)
        x1, uncond, t1, branch1 = _case(1)
        np.testing.assert_array_equal(x0, x1)
        np.testing.assert_array_equal(t0, t1)
        self.assertEqual((branch0, branch1), ("conditional", "unconditional"))
        self.assertTrue(np.all(uncond == np.float32(-11.4981)))
        self.assertFalse(np.array_equal(cond, uncond))

    def test_cases_advance_timestep(self):
        self.assertNotEqual(int(_case(0)[2][0]), int(_case(2)[2][0]))

    def test_warm_median_excludes_first_call(self):
        summary = _summary([20.0, 3.0, 4.0, 5.0])
        self.assertEqual(summary["first_seconds"], 20.0)
        self.assertEqual(summary["warm_median_seconds"], 4.0)
        self.assertEqual(summary["warm_mad_seconds"], 1.0)

    def test_comparison_rejects_large_difference(self):
        expected = np.ones((1, 16, 64, 32), dtype=np.float32)
        self.assertTrue(_compare(expected.copy(), expected)["passed"])
        self.assertFalse(_compare(expected + 0.5, expected)["passed"])


if __name__ == "__main__":
    unittest.main()
