"""Checks for the experimental WSL DirectML AudioSR route without a GPU."""

from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "effects" / "audio_sr"))

from audio_sr_gpu_device import gpu_device

try:
    import torch
    from audio_sr_upstream_runner import _load_model, _window_seed
except ImportError:
    torch = None
    _window_seed = None


class DirectMLRouteTests(unittest.TestCase):
    @unittest.skipUnless(_window_seed is not None, "AudioSR dependencies are required")
    def test_upstream_uses_same_seed_for_every_window_like_windows_bridge(self):
        self.assertEqual([_window_seed(42, i) for i in range(4)], [42, 42, 42, 42])

    def test_native_linux_cannot_select_wsl_directml(self):
        with mock.patch("audio_sr_gpu_device.wsl_gpu_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "WSL 2"):
                gpu_device("DML")

    @unittest.skipUnless(torch is not None, "PyTorch and audio dependencies are required")
    def test_upstream_model_receives_selected_device(self):
        selected = torch.device("privateuseone:0")
        seen = []
        pipeline = types.ModuleType("audiosr.pipeline")
        pipeline.download_checkpoint = lambda name: "unused"
        pipeline.build_model = lambda **kwargs: seen.append(kwargs) or "model"
        pipeline.super_resolution = lambda *args, **kwargs: None
        audiosr = types.ModuleType("audiosr")
        audiosr.pipeline = pipeline
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "basic.ckpt"
            checkpoint.touch()
            with mock.patch.dict(sys.modules, {"audiosr": audiosr,
                                               "audiosr.pipeline": pipeline}):
                model, infer = _load_model("basic", checkpoint, selected)
        self.assertEqual(model, "model")
        self.assertIs(infer, pipeline.super_resolution)
        self.assertEqual(seen[0]["device"], selected)
        self.assertEqual(seen[0]["ckpt_path"], str(checkpoint))

if __name__ == "__main__":
    unittest.main()
