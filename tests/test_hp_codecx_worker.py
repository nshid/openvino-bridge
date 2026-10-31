"""Check the Music worker's window coverage and installation gate without model loading."""

import tempfile
import unittest
from pathlib import Path

from hp_codecx_worker import check_install, window_starts


class MusicWorkerTest(unittest.TestCase):
    def test_window_coverage_and_overlap(self):
        for length in (1, 48000, 240000, 240001, 600000):
            starts = window_starts(length, 48000)
            self.assertEqual(starts[0], 0)
            self.assertLess(starts[-1], length)
            self.assertGreaterEqual(starts[-1] + 240000, length)
            self.assertTrue(all(right - left == 228000
                                for left, right in zip(starts, starts[1:])))

    def test_requires_both_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "repo/scripts").mkdir(parents=True)
            (root / "repo/scripts/predict.py").touch()
            (root / "repo/scripts/train_codecx.py").touch()
            (root / "codec/dac").mkdir(parents=True)
            (root / "predictor/transformermodel").mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                check_install(root / "repo", root / "codec", root / "predictor")
            (root / "codec/dac/package.pth").touch()
            (root / "predictor/transformermodel/package.pth").touch()
            check_install(root / "repo", root / "codec", root / "predictor")


if __name__ == "__main__":
    unittest.main()
