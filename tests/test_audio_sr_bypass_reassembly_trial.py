import unittest
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np

from audio_sr_bypass_reassembly_trial import classify_windows, load_wav, reassemble, window_starts


class BypassReassemblyTests(unittest.TestCase):
    def test_exact_zero_middle_and_quiet_final(self):
        rate = 100
        chunk = 512
        overlap = 10
        starts = window_starts(1200, chunk, overlap)
        self.assertEqual(starts, [0, 502, 1004])
        source = np.zeros((1200, 2), dtype=np.float32)
        source[:500] = 0.2
        source[1014:] = 0.0005
        decisions = classify_windows(source, starts, chunk, rate)
        self.assertEqual([row["decision"] for row in decisions],
                         ["process_normally", "exact_zero_window",
                          "near_silent_final_window"])

    def test_overlap_reassembles_and_bypasses_only_selected_window(self):
        source = np.zeros((9, 1), dtype=np.float32)
        chunks = [[np.ones(6, dtype=np.float32),
                   np.full(5, 0.5, dtype=np.float32)]]
        baseline = reassemble(source, chunks, [0, 4], 2, set())
        candidate = reassemble(source, chunks, [0, 4], 2, {1})
        self.assertEqual(baseline.shape, source.shape)
        self.assertEqual(float(baseline[0, 0]), 1.0)
        self.assertEqual(float(baseline[-1, 0]), 0.5)
        self.assertEqual(float(candidate[-1, 0]), 0.0)
        self.assertEqual(float(candidate[0, 0]), 1.0)

    def test_music_control_is_not_bypassed(self):
        source = np.zeros((710, 2), dtype=np.float32)
        t = np.arange(710, dtype=np.float32)
        source[:] = (0.1 * np.sin(t / 4))[:, None]
        decisions = classify_windows(source, [0, 502], 512, 100)
        self.assertEqual([row["decision"] for row in decisions],
                         ["process_normally", "process_normally"])

    def test_partial_silence_and_stereo_activity_are_not_bypassed(self):
        source = np.zeros((710, 2), dtype=np.float32)
        t = np.arange(710, dtype=np.float32)
        source[:200, 0] = 0.1 * np.sin(t[:200] / 4)
        source[550:, 1] = 0.1 * np.sin(t[550:] / 4)
        decisions = classify_windows(source, [0, 502], 512, 100)
        self.assertEqual([row["decision"] for row in decisions],
                         ["process_normally", "process_normally"])

    def test_float_wav_metadata_and_samples(self):
        rate = 100
        samples = np.array([0.1, -0.2, 0.3], dtype="<f4")
        fmt = struct.pack("<HHIIHH", 3, 1, rate, rate * 4, 4, 32)
        data = samples.tobytes()
        riff_size = 4 + (8 + len(fmt)) + (8 + len(data))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "float.wav"
            path.write_bytes(b"RIFF" + struct.pack("<I", riff_size) + b"WAVE"
                             + b"fmt " + struct.pack("<I", len(fmt)) + fmt
                             + b"data" + struct.pack("<I", len(data)) + data)
            loaded, loaded_rate = load_wav(path)
        self.assertEqual(loaded_rate, rate)
        np.testing.assert_array_equal(loaded[:, 0], samples)


if __name__ == "__main__":
    unittest.main()
