"""Check that bounded Linux DML uses the Windows conditioner/DDIM draws."""

from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "effects/audio_sr"))
from linux_dml_backend import window_seed, windows_conditioner_rng


class WindowsRandomSequenceTests(unittest.TestCase):
    def test_saved_job_seed_schedule_is_separate_from_production(self):
        args = SimpleNamespace(seed=42, channel=1, windows_per_channel=28,
                               legacy_increment_seed_for_saved_job=False)
        self.assertEqual(window_seed(args, 3), 42)
        args.legacy_increment_seed_for_saved_job = True
        self.assertEqual(window_seed(args, 3), 73)

    def test_conditioner_and_ddim_streams_are_independent(self):
        shape = (1, 16, 16, 32)
        seed = 42
        expected_noise = np.random.default_rng(seed).standard_normal(
            shape).astype(np.float32)
        windows_generator = torch.Generator(device="cpu").manual_seed(seed)
        torch.randn(shape, generator=windows_generator, dtype=torch.float32)
        expected_start = torch.randn(shape, generator=windows_generator,
                                     dtype=torch.float32).numpy()
        expected_step_noise = torch.randn(shape, generator=windows_generator,
                                          dtype=torch.float32).numpy()

        noise, saved_state = windows_conditioner_rng(seed, shape)
        np.testing.assert_array_equal(noise, expected_noise)
        restored_generator = torch.Generator(device="cpu")
        restored_generator.set_state(torch.from_numpy(saved_state.copy()))
        np.testing.assert_array_equal(
            torch.randn(shape, generator=restored_generator, dtype=torch.float32).numpy(),
            expected_start)
        np.testing.assert_array_equal(
            torch.randn(shape, generator=restored_generator, dtype=torch.float32).numpy(),
            expected_step_noise)


if __name__ == "__main__":
    unittest.main()
