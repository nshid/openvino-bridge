"""CPU-only scheduling and numerical validation tests."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from audio_sr_bounded_gpu_tail_trial import _compare_arms, group_plan


class BoundedGpuTailTests(unittest.TestCase):
    def test_group_plans_cover_each_window_once(self):
        for size, lengths in ((4, [4, 4, 4]), (8, [8, 4]), (12, [12])):
            plan = group_plan(12, size)
            self.assertEqual([len(group) for group in plan], lengths)
            self.assertEqual([window for group in plan for window in group],
                             list(range(12)))

    def test_arm_comparison_detects_output_change(self):
        with tempfile.TemporaryDirectory() as directory:
            folders = [Path(directory) / name for name in ("baseline", "candidate")]
            for folder in folders:
                folder.mkdir()
                for tile in range(4):
                    np.savez_compressed(folder / f"vocoder_tile_{tile:03d}.npz",
                                        waveform=np.ones((1, 1, 128 * 480),
                                                         dtype=np.float32))
            reference = {"outputs": [str(folders[0])]}
            candidate = {"outputs": [str(folders[1])]}
            self.assertEqual(_compare_arms(reference, candidate)["tiles_compared"], 4)
            np.savez_compressed(folders[1] / "vocoder_tile_002.npz",
                                waveform=np.full((1, 1, 128 * 480), 0.9,
                                                 dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "window 0, tile 2"):
                _compare_arms(reference, candidate)


if __name__ == "__main__":
    unittest.main()
