"""CPU-only checks for the trial's variable-size tile reconstruction."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from audio_sr_large_vocoder_group_trial import _stitched_waveform


class StitchedWaveformTests(unittest.TestCase):
    def test_reconstructs_complete_window_for_each_tile_size(self):
        for frames in (128, 256, 512):
            expected = np.arange(frames * 480, dtype=np.float32).reshape(1, 1, -1)
            for tile_frames in (64, 96, 128):
                with self.subTest(frames=frames, tile_frames=tile_frames):
                    with tempfile.TemporaryDirectory() as directory:
                        folder = Path(directory)
                        for tile, start in enumerate(range(0, frames, tile_frames)):
                            end = min(frames, start + tile_frames)
                            np.savez_compressed(
                                folder / f"vocoder_tile_{tile:03d}.npz",
                                waveform=expected[:, :, start * 480:end * 480],
                            )
                        np.testing.assert_array_equal(
                            _stitched_waveform(folder, frames, tile_frames), expected)


if __name__ == "__main__":
    unittest.main()
