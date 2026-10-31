import unittest

from audio_sr_vocoder_context_trial import tile_bounds


class ContextBoundsTests(unittest.TestCase):
    def test_first_tile(self):
        self.assertEqual(tile_bounds(512, 0, 48), (0, 176, 0, 61440))

    def test_middle_tile(self):
        self.assertEqual(tile_bounds(512, 128, 48), (80, 304, 23040, 61440))

    def test_last_tile(self):
        self.assertEqual(tile_bounds(512, 384, 32), (352, 512, 15360, 61440))

    def test_invalid_context(self):
        with self.assertRaises(ValueError):
            tile_bounds(512, 0, 65)


if __name__ == "__main__":
    unittest.main()
