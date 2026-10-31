"""CPU-only guards for the isolated 1.28-second grouped tail trial."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from audio_sr_gpu_vae_trial import _load_latent
from audio_sr_vocoder_window_reuse_trial import _mel_for_window


class ShortTailReuseTests(unittest.TestCase):
    def test_short_latent_requires_explicit_admission(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "step_050.npy"
            np.save(source, np.zeros((1, 16, 16, 32), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "Unexpected DDIM latent"):
                _load_latent(source)
            self.assertEqual(_load_latent(source, allow_short_tail=True).shape,
                             (1, 16, 16, 32))

    def test_short_mel_requires_explicit_admission(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)
            np.savez(source / "decoded.npz",
                     decoded=np.zeros((1, 128, 256), dtype=np.float32))
            np.savez(source / "prepared.npz",
                     lowpass_mel=np.zeros((128, 256), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "Invalid saved mel"):
                _mel_for_window(torch, source)
            mel = _mel_for_window(torch, source, allow_short_tail=True)
            self.assertEqual(tuple(mel.shape), (1, 128, 256))
            self.assertTrue(torch.isfinite(mel).all().item())


if __name__ == "__main__":
    unittest.main()
