"""Lightweight sampler tests; no OpenVINO model or GPU required."""

import unittest

import numpy as np
import torch

import audio_sr_ddim_trajectory_trial as trial


class TrajectoryMathTests(unittest.TestCase):
    def test_vocoder_expects_the_padded_mel_length(self):
        self.assertEqual(trial.VOCODER_INPUT_FRAMES, trial.FRAMES * 2)

    def test_numpy_step_matches_production_torch_expression(self):
        rng = np.random.default_rng(73)
        sample, conditional, unconditional, noise = (
            rng.standard_normal(trial.LATENT_SHAPE).astype(np.float32)
            for _ in range(4)
        )
        at, ap, sigma = (np.float32(value) for value in (0.2, 0.45, 0.1))
        actual = trial._step(sample, conditional, unconditional, at, ap, sigma, noise)
        x, c, u, n = (torch.from_numpy(value) for value in
                      (sample, conditional, unconditional, noise))
        v = u + float(trial.GUIDANCE) * (c - u)
        at_t, ap_t, sigma_t = (torch.tensor(value) for value in (at, ap, sigma))
        eps = at_t.sqrt() * v + (1 - at_t).sqrt() * x
        pred_x0 = at_t.sqrt() * x - (1 - at_t).sqrt() * v
        direction = torch.sqrt(torch.clamp(1 - ap_t - sigma_t.square(), min=0)) * eps
        expected = (ap_t.sqrt() * pred_x0 + direction + sigma_t * n).numpy()
        self.assertEqual(actual.dtype, np.float32)
        self.assertEqual(actual.shape, trial.LATENT_SHAPE)
        self.assertLess(float(np.max(np.abs(actual - expected))), 1e-6)

    def test_identical_arrays_compare_equal(self):
        rng = np.random.default_rng(19)
        value = rng.standard_normal(trial.LATENT_SHAPE).astype(np.float32)
        result = trial._compare(value, value)
        self.assertEqual(result["relative_rmse"], 0.0)
        self.assertEqual(result["max_abs_difference"], 0.0)
        self.assertAlmostEqual(result["correlation"], 1.0)


if __name__ == "__main__":
    unittest.main()
