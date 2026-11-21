"""Check HTDemucs model tensor shapes and spectral reconstruction without loading weights."""

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from effects.music_separation.htdemucs_worker import SEGMENT, _infer_segment


class ShapeProbe:
    def infer(self, inputs):
        assert inputs["input.25"].shape == (1, 4, 2048, 336)
        assert inputs["input.1"].shape == (1, 2, SEGMENT)
        assert np.isfinite(inputs["input.25"]).all()
        return {
            "frequency": np.zeros((1, 16, 2048, 336), dtype=np.float32),
            "waveform": np.zeros((1, 8, SEGMENT), dtype=np.float32),
        }


def test_shapes():
    torch.set_num_threads(2)
    audio = torch.zeros(1, 2, SEGMENT)
    result = _infer_segment(audio, ShapeProbe(), torch)
    assert result.shape == (4, 2, SEGMENT)
    assert torch.isfinite(result).all()


if __name__ == "__main__":
    test_shapes()
    print("HTDemucs front end shapes: OK")
