import unittest
import tempfile
import struct
import wave
from pathlib import Path

import numpy as np

from denseunet_noise_probe import (DenseUnetSession, process_patches,
                                  read_wav_selection, write_pcm24_wav)


class FakeSession:
    patch_size = 128
    delay = 1

    def __init__(self):
        self.calls = 0

    def run_patch(self, patch):
        self.calls += 1
        return patch * 2


class DenseUnetPatchTests(unittest.TestCase):
    def test_pcm24_writer_preserves_stereo_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pilot.wav"
            write_pcm24_wav(path, np.array([[0.25, -0.5], [0.0, 0.75]],
                                           dtype=np.float32), 48_000)
            with wave.open(str(path), "rb") as handle:
                self.assertEqual(handle.getnchannels(), 2)
                self.assertEqual(handle.getsampwidth(), 3)
                self.assertEqual(handle.getframerate(), 48_000)
                self.assertEqual(handle.getnframes(), 2)
            loaded, rate = read_wav_selection(path, 0.0, None)
            self.assertEqual(rate, 48_000)
            np.testing.assert_allclose(loaded,
                                       [[0.25, -0.5], [0.0, 0.75]], atol=1e-7)
            with self.assertRaises(FileExistsError):
                write_pcm24_wav(path, np.zeros((1, 1), dtype=np.float32), 48_000)

    def test_float32_wav_selection_reads_only_requested_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "float.wav"
            values = np.array([0.1, -0.2, 0.3, -0.4], dtype="<f4")
            payload = values.tobytes()
            with path.open("wb") as handle:
                handle.write(b"RIFF" + struct.pack("<I", 36 + len(payload))
                             + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 3, 1,
                                                       4, 16, 4, 32)
                             + b"data" + struct.pack("<I", len(payload))
                             + payload)
            loaded, rate = read_wav_selection(path, 0.25, 0.5)
            self.assertEqual(rate, 4)
            np.testing.assert_array_equal(loaded[:, 0], values[1:3])

    def test_pads_tail_and_returns_original_length(self):
        session = FakeSession()
        source = np.linspace(-0.5, 0.5, 257, dtype=np.float32)
        result = process_patches(source, session)
        self.assertEqual(session.calls, 3)
        np.testing.assert_array_equal(result, source * 2)

    def test_rejects_invalid_input_and_model_response(self):
        with self.assertRaises(ValueError):
            process_patches(np.array([np.nan], dtype=np.float32), FakeSession())

        class BadSession(FakeSession):
            def run_patch(self, patch):
                return patch[:-1]

        with self.assertRaises(RuntimeError):
            process_patches(np.ones(2, dtype=np.float32), BadSession())

    def test_model_state_advances_between_patches_and_resets_per_session(self):
        class Port:
            def __init__(self, name, shape):
                self.name, self.shape = name, shape

            def get_any_name(self):
                return self.name

        class Tensor:
            def __init__(self, data):
                self.data = data

        class Request:
            def infer(self, inputs):
                prior = inputs["inp_state_000"]
                self.tensors = {
                    "delay": Tensor(np.array([1])),
                    "out_state_000": Tensor(prior + 1),
                    "output": Tensor(inputs["input"] + prior),
                }

            def get_tensor(self, name):
                return self.tensors[name]

        class Compiled:
            inputs = (Port("input", (1, 128)),
                      Port("inp_state_000", (1, 128)))
            outputs = (Port("delay", (1,)),
                       Port("out_state_000", (1, 128)),
                       Port("output", (1, 128)))

            def input(self, name):
                return self.inputs[0]

            def create_infer_request(self):
                return Request()

        first = DenseUnetSession(Compiled())
        self.assertEqual(first.delay, 1)
        np.testing.assert_array_equal(first.run_patch(np.zeros(128, dtype=np.float32)),
                                      np.zeros((1, 128), dtype=np.float32))
        np.testing.assert_array_equal(first.run_patch(np.zeros(128, dtype=np.float32)),
                                      np.ones((1, 128), dtype=np.float32))
        second = DenseUnetSession(Compiled())
        np.testing.assert_array_equal(second.run_patch(np.zeros(128, dtype=np.float32)),
                                      np.zeros((1, 128), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
