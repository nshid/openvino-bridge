import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from audio_sr_vocoder_100step_stereo_trial import merge_stereo


class StereoMergeTests(unittest.TestCase):
    def test_interleave_and_trim(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sources = []
            for name, values in (("left", [1, 2, 3, 4]),
                                 ("right", [10, 20, 30, 40])):
                source = root / f"{name}.wav"
                with wave.open(str(source), "wb") as writer:
                    writer.setnchannels(1)
                    writer.setsampwidth(2)
                    writer.setframerate(48000)
                    writer.writeframes(np.asarray(values, dtype="<i2").tobytes())
                sources.append(source)
            output = root / "stereo.wav"
            merge_stereo(*sources, output, 3)
            with wave.open(str(output), "rb") as reader:
                self.assertEqual(reader.getnchannels(), 2)
                self.assertEqual(reader.getnframes(), 3)
                self.assertEqual(np.frombuffer(reader.readframes(3), dtype="<i2").tolist(),
                                 [1, 10, 2, 20, 3, 30])


if __name__ == "__main__":
    unittest.main()
