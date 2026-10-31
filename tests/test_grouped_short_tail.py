"""CPU-only integration gate for grouped 1.28-second GPU-tail checkpoint plumbing."""

import argparse
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

sys.modules.setdefault("openvino", types.ModuleType("openvino"))
groupnorm_stub = types.ModuleType("patch_audiosr_groupnorm")
groupnorm_stub.replace_groupnorm = lambda model: model
sys.modules.setdefault("patch_audiosr_groupnorm", groupnorm_stub)
import audio_sr_runner as runner


class GroupedShortTailTests(unittest.TestCase):
    def test_two_tail_checkpoints_commit_with_one_tile_each(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "trial-output") as temporary:
            root = Path(temporary)
            checkpoints = set()
            for channel in range(2):
                prefix = f"channel_{channel:02d}.chunk_00000.tail128"
                checkpoint = root / f"{prefix}.after_ddim.npz"
                runner._atomic_npz(
                    checkpoint,
                    samples=np.zeros((1, 16, 16, 32), np.float32),
                    lowpass_mel=np.zeros((128, 256), np.float32),
                    lowpass_wave=np.zeros((128 * runner.HOP,), np.float32),
                )
                checkpoints.add(checkpoint)
            args = argparse.Namespace(
                resume=False, experimental_short_tail=True,
                experimental_short_tail_frames=128,
                experimental_grouped_short_tail=True,
                experimental_grouped_gpu_tail_windows=12,
                experimental_gpu_vae_python=Path("vae-python"),
                vocoder_python=Path("vocoder-python"),
                vocoder_gpu_python=Path("gpu-python"),
                vocoder_checkpoint=Path("checkpoint"),
                vocoder_gpu_generator_source=Path("generator"),
            )
            calls = []

            def fake_worker(command, **kwargs):
                calls.append(command)
                self.assertIn("--allow-short-tail", command)
                target = Path(command[command.index("--output-dir") + 1])
                if "audio_sr_vae_window_reuse_trial.py" in command[1]:
                    for index in range(2):
                        runner._atomic_npz(target / f"decoded_{index:02d}.npz",
                                           decoded=np.zeros((1, 128, 256), np.float32))
                else:
                    for index in range(2):
                        destination = target / f"window_{index:02d}"
                        destination.mkdir(parents=True)
                        runner._atomic_npz(destination / "vocoder_tile_000.npz",
                                           waveform=np.zeros((1, 1, 128 * runner.HOP),
                                                             np.float32))

            with patch.object(runner, "_run_stage_reuse_worker", side_effect=fake_worker), \
                 patch.object(runner, "_short_tail_window", return_value=128 * runner.HOP):
                committed, _ = runner._precompute_grouped_gpu_tail(
                    root, checkpoints, args, 2, [0], 512 * runner.HOP,
                    128 * runner.HOP)
            self.assertEqual(committed, checkpoints)
            self.assertEqual(len(calls), 2)
            for channel in range(2):
                prefix = f"channel_{channel:02d}.chunk_00000.tail128"
                hybrid = root / f"{prefix}.hybrid-vocoder"
                self.assertTrue((hybrid / "vocoder.npz").is_file())
                self.assertTrue((hybrid / "vocoder_tile_000.npz").is_file())
                self.assertFalse((hybrid / "vocoder_tile_001.npz").exists())


if __name__ == "__main__":
    unittest.main()
