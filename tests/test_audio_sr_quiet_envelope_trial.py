import unittest
import tempfile
import wave
from pathlib import Path

import numpy as np

from audio_sr_silence_policy import limit_quiet_output
from denseunet_noise_probe import read_wav_selection, write_pcm24_wav


class QuietEnvelopeTests(unittest.TestCase):
    def test_normal_audio_unchanged(self):
        rate = 1000
        t = np.arange(3000) / rate
        source = (0.2 * np.sin(2 * np.pi * 37 * t))[:, None].astype(np.float32)
        enhanced = (0.4 * np.sin(2 * np.pi * 37 * t))[:, None].astype(np.float32)
        corrected, report = limit_quiet_output(source, enhanced, rate)
        np.testing.assert_array_equal(corrected, enhanced)
        self.assertEqual(report["limited_frames"], 0)

    def test_middle_silence_and_quiet_room_tone(self):
        rate = 1000
        t = np.arange(3000) / rate
        source = (0.2 * np.sin(2 * np.pi * 37 * t))[:, None].astype(np.float32)
        source[1000:1500] = 0
        source[1500:2000] = 0.0003 * np.sin(2 * np.pi * 37 * t[1500:2000, None])
        enhanced = np.full_like(source, 0.1)
        enhanced[:1000] = source[:1000]
        enhanced[2000:] = source[2000:]
        corrected, report = limit_quiet_output(source, enhanced, rate)
        self.assertGreater(report["limited_frames"], 0)
        self.assertTrue(np.all(corrected[1100:1400] == 0))
        self.assertLess(np.sqrt(np.mean(corrected[1600:1900] ** 2)), 0.001)
        np.testing.assert_array_equal(corrected[100:900], enhanced[100:900])
        np.testing.assert_array_equal(corrected[2100:2900], enhanced[2100:2900])

    def test_stereo_gain_is_linked(self):
        rate = 1000
        source = np.zeros((2000, 2), np.float32)
        source[:1000] = (0.2, 0.1)
        source[1000:] = (0.0002, 0.0001)
        enhanced = np.ones_like(source) * (0.4, 0.2)
        corrected, _ = limit_quiet_output(source, enhanced, rate)
        np.testing.assert_allclose(corrected[:, 0], 2 * corrected[:, 1], atol=1e-7)
        np.testing.assert_array_equal(corrected[100:900], enhanced[100:900])

    def test_quiet_beginning_and_end_without_muting_room_tone(self):
        rate = 1000
        source = np.full((3000, 1), 0.0002, np.float32)
        source[1000:2000] = 0.1
        enhanced = np.full_like(source, 0.1)
        corrected, _ = limit_quiet_output(source, enhanced, rate)
        self.assertGreater(np.min(corrected[:900]), 0)
        self.assertLess(np.max(corrected[:900]), 0.001)
        np.testing.assert_array_equal(corrected[1100:1900], enhanced[1100:1900])
        self.assertGreater(np.min(corrected[2100:]), 0)
        self.assertLess(np.max(corrected[2100:]), 0.001)

    def test_source_blend_restores_exact_silence_and_quiet_level(self):
        rate = 1000
        source = np.full((3000, 2), 0.0002, np.float32)
        source[1000:2000] = (0.2, 0.1)
        source[2200:2600] = 0
        enhanced = np.full_like(source, 0.1)
        corrected, report = limit_quiet_output(source, enhanced, rate,
                                               mode="source_blend")
        self.assertEqual(report["mode"], "source_blend")
        np.testing.assert_array_equal(corrected[1100:1900], enhanced[1100:1900])
        np.testing.assert_array_equal(corrected[2300:2500], source[2300:2500])
        self.assertLess(np.max(np.abs(corrected[100:900] - source[100:900])), 0.001)

    def test_full_length_wav_reader_preserves_pilot_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "long.wav"
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(1000)
                handle.writeframes(b"\x00\x00" * 6000)
            with self.assertRaises(ValueError):
                read_wav_selection(path, 0, None)
            samples, rate = read_wav_selection(path, 0, None, max_seconds=None)
            self.assertEqual((samples.shape, rate), ((6000, 1), 1000))
            output = Path(directory) / "copy.wav"
            write_pcm24_wav(output, samples, rate)
            restored, _ = read_wav_selection(output, 0, None, max_seconds=None)
            np.testing.assert_array_equal(restored, samples)

    def test_source_blend_does_not_reduce_quiet_source_if_model_is_silent(self):
        source = np.full((3000, 1), 0.0002, np.float32)
        source[1000:2000] = 0.1
        enhanced = source.copy()
        enhanced[:1000] = 0
        corrected, _ = limit_quiet_output(source, enhanced, 1000,
                                          mode="source_blend")
        np.testing.assert_array_equal(corrected[:900], source[:900])
        np.testing.assert_array_equal(corrected[1100:1900], enhanced[1100:1900])


if __name__ == "__main__":
    unittest.main()
