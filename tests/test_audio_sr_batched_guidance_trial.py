"""CPU-only algebra checks for isolated batched-guidance trial."""

import unittest

import numpy as np

from audio_sr_batched_guidance_trial import comparison, predict, step


class _IndependentBatchSession:
    def __init__(self):
        self.calls = 0

    def run(self, _names, inputs):
        self.calls += 1
        x = inputs["x"]
        t = inputs["timesteps"].reshape(-1, 1, 1, 1)
        return [(x[:, :16] * np.float32(0.25)
                 + x[:, 16:] * np.float32(0.1)
                 + t.astype(np.float32) * np.float32(0.001)).astype(np.float32)]


class BatchedGuidanceTests(unittest.TestCase):
    def setUp(self):
        self.sample = np.full((1, 16, 64, 32), 0.2, dtype=np.float32)
        self.cond = np.full_like(self.sample, 0.3)
        self.uncond = np.full_like(self.sample, -11.4981)

    def test_two_branches_match_one_batch(self):
        session = _IndependentBatchSession()
        baseline = predict(session, self.sample, self.cond, self.uncond,
                           np.float32(0.33424014), np.array([17], dtype=np.int64), False)
        self.assertEqual(session.calls, 2)
        batched = predict(session, self.sample, self.cond, self.uncond,
                          np.float32(0.33424014), np.array([17], dtype=np.int64), True)
        self.assertEqual(session.calls, 3)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(baseline, batched)))

    def test_ddim_update_matches_for_independent_batches(self):
        fixture = {"cond": self.cond, "times": np.array([17], dtype=np.int64),
                   "guidance": np.array(3.5, dtype=np.float32),
                   "alpha_t": np.array([0.8], dtype=np.float32),
                   "alpha_prev": np.array([0.9], dtype=np.float32),
                   "sigmas": np.array([0.1], dtype=np.float32),
                   "noises": np.zeros((1, *self.sample.shape), dtype=np.float32)}
        session = _IndependentBatchSession()
        a = step(session, fixture, self.sample, np.float32(0.33424014), 0, False)
        b = step(session, fixture, self.sample, np.float32(0.33424014), 0, True)
        self.assertEqual(a.shape, self.sample.shape)
        self.assertTrue(comparison(a, b)["exact"])


if __name__ == "__main__":
    unittest.main()
