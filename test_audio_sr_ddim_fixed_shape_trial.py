import unittest

import numpy as np

from audio_sr_ddim_fixed_shape_trial import _compare


class FixedShapeTrialTests(unittest.TestCase):
    def test_exact_latent(self):
        latent = np.arange(32, dtype=np.float32).reshape(1, 1, 1, 32)
        result = _compare(latent, latent.copy())
        self.assertTrue(result["exact"])
        self.assertEqual(result["rmse"], 0.0)

    def test_rejects_bad_output(self):
        latent = np.ones((1, 1, 1, 32), dtype=np.float32)
        with self.assertRaises(ValueError):
            _compare(latent, latent.astype(np.float64))
        with self.assertRaises(ValueError):
            _compare(latent, np.full_like(latent, np.nan))


if __name__ == "__main__":
    unittest.main()
