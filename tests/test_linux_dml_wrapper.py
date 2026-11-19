"""Unit checks for the bounded Linux DirectML wrapper."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "effects" / "audio_sr"))

from linux_dml_wrapper import StageSpec, checkpoint_weights, run_bounded_stage


class LinuxDmlWrapperTests(unittest.TestCase):
    def test_stage_spec_keeps_checkpoint_prefix_separate(self):
        spec = StageSpec("diffusion", "model.diffusion_model.", lambda: object())
        self.assertEqual(spec.name, "diffusion")
        self.assertEqual(spec.prefix, "model.diffusion_model.")

    def test_missing_checkpoint_is_rejected_before_gpu_work(self):
        with self.assertRaises(FileNotFoundError):
            checkpoint_weights(Path("does-not-exist.ckpt"), "model.")

    def test_bounded_operation_api_is_present(self):
        self.assertTrue(callable(run_bounded_stage))


if __name__ == "__main__":
    unittest.main()
