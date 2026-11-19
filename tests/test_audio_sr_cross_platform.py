"""Check stage-comparison arithmetic and saved Windows directory discovery."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_audio_sr_cross_platform import metrics, windows_stage_dir


class CrossPlatformComparisonTests(unittest.TestCase):
    def test_metrics_separate_exact_shape_and_numerical_drift(self):
        value = np.array([1, -2], dtype=np.float32)
        self.assertTrue(metrics(value, value)["exact"])
        drift = metrics(value, value + .25)
        self.assertEqual(drift["status"], "compared")
        self.assertGreater(drift["relative_rmse"], 0)
        self.assertEqual(metrics(value, value[:1])["status"], "shape_mismatch")

    def test_stage_directory_requires_unambiguous_group(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "stage-reuse-512-c00" / "channel_00_chunk_00000"
            target.mkdir(parents=True)
            self.assertEqual(windows_stage_dir(root, 0, 0), target)
            (root / "stage-reuse-512-other" / target.name).mkdir(parents=True)
            self.assertIsNone(windows_stage_dir(root, 0, 0))


if __name__ == "__main__":
    unittest.main()
