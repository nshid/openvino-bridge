"""Verify and isolate zero DirectML DDIM checkpoints before resuming."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "effects/audio_sr"))
from audio_sr_directml_ddim_worker import _latent, run, ZeroLatentError


class ZeroCheckpointTests(unittest.TestCase):
    def test_zero_checkpoint_is_invalid(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "step_041.npy"
            shape = (1, 16, 64, 32)
            np.save(path, np.zeros(shape, dtype=np.float32))
            with self.assertRaisesRegex(ZeroLatentError, "requires verification"):
                _latent(path, shape)
            np.save(path, np.ones(shape, dtype=np.float32))
            np.testing.assert_array_equal(_latent(path, shape), np.ones(shape, dtype=np.float32))

    def test_saved_zero_rebuilds_descendant_checkpoints(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            args, shape = self._fixture(Path(directory), steps=2)
            with self._mock_runtime():
                run(args, session_bundle=(self._session([0] * 4), np.float32(1), "model"),
                    finish_profile=False)
                np.save(args.step_dir / "step_001.npy", np.zeros(shape, np.float32))
                np.save(args.step_dir / "step_002.npy", np.full(shape, 9, np.float32))
                run(args, session_bundle=(self._session([0] * 4), np.float32(1), "model"),
                    finish_profile=False)
            self.assertTrue(np.any(_latent(args.step_dir / "step_001.npy", shape)))
            self.assertFalse(np.all(_latent(args.step_dir / "step_002.npy", shape) == 9))
            quarantine = list(args.step_dir.glob("zero-review-from-001-*/step_002.npy"))
            self.assertEqual(len(quarantine), 1)
            self.assertEqual(json.loads((args.step_dir / "step_001.zero-review.json")
                                        .read_text())["status"], "recomputed_nonzero")

    def test_new_zero_retries_once_then_records_result(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            args, shape = self._fixture(Path(directory), steps=1)
            with self._mock_runtime():
                run(args, session_bundle=(self._session([1, 1, 0, 0]), np.float32(1), "model"),
                    finish_profile=False)
            self.assertTrue(np.any(_latent(args.step_dir / "step_001.npy", shape)))
            self.assertEqual(json.loads((args.step_dir / "step_001.zero-review.json")
                                        .read_text())["status"], "recomputed_nonzero")

    def test_repeated_zero_stops_for_review(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            args, _shape = self._fixture(Path(directory), steps=1)
            with self._mock_runtime():
                with self.assertRaisesRegex(ZeroLatentError, "reproducibly returned"):
                    run(args, session_bundle=(self._session([1] * 4), np.float32(1), "model"),
                        finish_profile=False)
            self.assertFalse((args.step_dir / "step_001.npy").exists())
            self.assertEqual(json.loads((args.step_dir / "step_001.zero-review.json")
                                        .read_text())["status"], "recomputed_zero_requires_review")

    @staticmethod
    def _fixture(root, steps):
        shape = (1, 16, 64, 32)
        fixture = root / "fixture.npz"
        np.savez(fixture, cond=np.zeros(shape, np.float32),
                 start=np.ones(shape, np.float32),
                 noises=np.zeros((steps, *shape), np.float32),
                 times=np.arange(steps, dtype=np.int64),
                 alpha_t=np.full(steps, .5, np.float32),
                 alpha_prev=np.ones(steps, np.float32),
                 sigmas=np.zeros(steps, np.float32), guidance=np.float32(1))
        args = SimpleNamespace(confirm_gpu_risk=True, min_free_gib=0,
                               wait_for_fixture=False, fixture=fixture,
                               model_dir=root, precision="fp32",
                               step_dir=root / "steps", timing_report=None)
        return args, shape

    @staticmethod
    def _session(values):
        class Session:
            calls = 0

            def get_providers(self):
                return ["DmlExecutionProvider"]

            def run(self, _outputs, feeds):
                value = values[self.calls]
                self.calls += 1
                return [np.full(feeds["x"].shape[:1] + (16,) + feeds["x"].shape[2:],
                                value, np.float32)]

        return Session()

    @staticmethod
    def _mock_runtime():
        from contextlib import ExitStack
        stack = ExitStack()
        stack.enter_context(patch("audio_sr_hybrid_vocoder_probe._free_gib", return_value=10))
        stack.enter_context(patch("audio_sr_directml_ddim_worker._free_ram_gib", return_value=10))
        return stack


if __name__ == "__main__":
    unittest.main()
