"""Check that stereo MusicGen codes reach separate EnCodec channels."""

from pathlib import Path
import tempfile

import numpy as np

from effects.music_generation import musicgen_mono_worker as worker
from inspect_musicgen_audio import inspect


class FakeEncodec:
    def output(self, index):
        return index

    def __call__(self, inputs):
        codes = inputs[0]
        assert codes.shape == (1, 1, 4, 250)
        return {0: np.full((1, 1, 160000), codes[0, 0, 0, 0], dtype=np.float32)}


def main():
    mono_pattern = worker.delay_pattern(54, 4)
    stereo_pattern = worker.delay_pattern(54, 8)
    for codebook in range(4):
        assert np.array_equal(stereo_pattern[2 * codebook], mono_pattern[codebook])
        assert np.array_equal(stereo_pattern[2 * codebook + 1], mono_pattern[codebook])
    assert np.all(np.sum(stereo_pattern == -1, axis=1) == 50)
    # AudioCraft/Hugging Face stereo delay: 0,0,1,1,2,2,3,3.
    valid_positions = [np.flatnonzero(row == -1) for row in stereo_pattern]
    assert [(int(row[0]), int(row[-1])) for row in valid_positions] == [
        (1, 50), (1, 50), (2, 51), (2, 51),
        (3, 52), (3, 52), (4, 53), (4, 53)]
    original = worker.compile_ir
    worker.compile_ir = lambda *args, **kwargs: FakeEncodec()
    try:
        codes = np.ones((1, 1, 8, 50), dtype=np.int64)
        codes[:, :, 1::2, :] = 2
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stereo.wav"
            audio = worker.decode_audio(None, Path(directory), codes, path, channels=2)
            assert audio.shape == (2, 32000)
            assert np.all(audio[0] == 1) and np.all(audio[1] == 2)
            assert path.stat().st_size == 44 + 32000 * 2 * 4
            restored = np.frombuffer(path.read_bytes(), dtype="<f4", offset=44)
            assert np.all(restored[::2] == 1) and np.all(restored[1::2] == 2)
            report = inspect(path, seconds=1, seam_seconds=0, channels=2)
            assert report["channels"] == 2 and report["frames"] == 32000

            seam_audio = np.zeros((2, 64000), dtype=np.float32)
            seam_audio[0, :32000], seam_audio[0, 32000:] = 1, 2
            seam_audio[1, :32000], seam_audio[1, 32000:] = 4, 7
            seam_path = Path(directory) / "stereo-seam.wav"
            worker.write_float32(seam_path, seam_audio, 32000)
            seam_report = inspect(seam_path, seconds=2, seam_seconds=1, channels=2)
            assert seam_report["seam"]["sample_jump"] == 3
    finally:
        worker.compile_ir = original
    print("MusicGen stereo codebook-to-WAV routing: OK")


if __name__ == "__main__":
    main()
