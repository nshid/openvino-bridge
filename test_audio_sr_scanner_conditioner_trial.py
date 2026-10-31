import tempfile
import unittest
from pathlib import Path

import numpy as np

from audio_sr_scanner_conditioner_trial import (
    _fixture_equal, _load_trial_float_wav, _reference_fixtures,
)


class ScannerFixtureTests(unittest.TestCase):
    def test_float_wav_handoff(self):
        from scipy.io import wavfile

        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "input.wav"
            values = np.asarray([[0.25, -0.25], [0.5, -0.5]], dtype=np.float32)
            wavfile.write(source, 48000, values)
            tensor = _load_trial_float_wav(source, 2)
            np.testing.assert_array_equal(tensor.numpy(), values.T)
            with self.assertRaises(ValueError):
                _load_trial_float_wav(source, 3)

    def test_fixture_equality(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first, second = root / "first.npz", root / "second.npz"
            np.savez(first, mel=np.ones((1, 1, 2, 2), dtype=np.float32),
                     noise=np.zeros((1, 1, 2, 2), dtype=np.float32))
            np.savez(second, mel=np.ones((1, 1, 2, 2), dtype=np.float32),
                     noise=np.zeros((1, 1, 2, 2), dtype=np.float32))
            self.assertTrue(_fixture_equal(first, second))
            np.savez(second, mel=np.zeros((1, 1, 2, 2), dtype=np.float32),
                     noise=np.zeros((1, 1, 2, 2), dtype=np.float32))
            self.assertFalse(_fixture_equal(first, second))

    def test_reference_discovery_requires_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            group = root / "stage-reuse-512-fixture"
            for index in range(2):
                window = group / f"channel_00_chunk_{index:05d}"
                window.mkdir(parents=True)
                np.savez(window / "conditioner_fixture.npz", mel=np.array([index]))
                np.save(window / "condition.npy", np.array([index]))
            self.assertEqual(len(_reference_fixtures(root, 2)), 2)
            (group / "channel_00_chunk_00001" / "condition.npy").unlink()
            with self.assertRaises(FileNotFoundError):
                _reference_fixtures(root, 2)


if __name__ == "__main__":
    unittest.main()
