"""Exercise the DirectML checkpoint loading compatibility path without a GPU."""

from pathlib import Path
import sys
import tempfile
import types
import unittest
import zipfile
from unittest import mock


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "effects" / "audio_sr"))
try:
    from audio_sr_upstream_runner import _load_model
except ImportError:
    _load_model = None


@unittest.skipIf(_load_model is None, "AudioSR worker dependencies are unavailable")
class CheckpointLoadTests(unittest.TestCase):
    def test_directml_checkpoint_loads_on_cpu_and_restores_hooks(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.bin"
            with zipfile.ZipFile(checkpoint, "w") as archive:
                archive.writestr("data.pkl", b"test")
            device = types.SimpleNamespace(type="privateuseone")
            original_load = mock.Mock(return_value={"state_dict": {}})
            original_download = mock.Mock()
            fake_torch = types.SimpleNamespace(load=original_load)

            def build_model(**kwargs):
                self.assertEqual(kwargs["device"], device)
                self.assertEqual(kwargs["ckpt_path"], str(checkpoint))
                self.assertEqual(pipeline.download_checkpoint("basic"), str(checkpoint))
                fake_torch.load(str(checkpoint), map_location=device)
                return "model"

            pipeline = types.SimpleNamespace(
                torch=fake_torch, download_checkpoint=original_download,
                build_model=build_model, super_resolution="infer")
            package = types.ModuleType("audiosr")
            package.pipeline = pipeline
            with mock.patch.dict(sys.modules, {"audiosr": package}):
                self.assertEqual(_load_model("basic", checkpoint, device),
                                 ("model", "infer"))
            self.assertEqual(original_load.call_args.kwargs["map_location"], "cpu")
            self.assertTrue(original_load.call_args.kwargs["mmap"])
            self.assertIs(fake_torch.load, original_load)
            self.assertIs(pipeline.download_checkpoint, original_download)

    def test_nonzip_checkpoint_uses_cpu_without_mmap(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "legacy.bin"
            checkpoint.write_bytes(b"legacy")
            device = types.SimpleNamespace(type="cuda")
            original_load = mock.Mock(return_value={"state_dict": {}})
            fake_torch = types.SimpleNamespace(load=original_load)

            def build_model(**kwargs):
                fake_torch.load(str(checkpoint), map_location=device)
                return "model"

            pipeline = types.SimpleNamespace(
                torch=fake_torch, download_checkpoint=mock.Mock(),
                build_model=build_model, super_resolution="infer")
            package = types.ModuleType("audiosr")
            package.pipeline = pipeline
            with mock.patch.dict(sys.modules, {"audiosr": package}):
                self.assertEqual(_load_model("basic", checkpoint, device),
                                 ("model", "infer"))
            self.assertEqual(original_load.call_args.kwargs["map_location"], "cpu")
            self.assertNotIn("mmap", original_load.call_args.kwargs)

    def test_failed_model_load_restores_hooks(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.bin"
            checkpoint.touch()
            device = types.SimpleNamespace(type="privateuseone")
            original_load = mock.Mock()
            original_download = mock.Mock()
            fake_torch = types.SimpleNamespace(load=original_load)
            pipeline = types.SimpleNamespace(
                torch=fake_torch, download_checkpoint=original_download,
                build_model=mock.Mock(side_effect=RuntimeError("model failed")))
            package = types.ModuleType("audiosr")
            package.pipeline = pipeline
            with mock.patch.dict(sys.modules, {"audiosr": package}):
                with self.assertRaisesRegex(RuntimeError, "model failed"):
                    _load_model("basic", checkpoint, device)
            self.assertIs(fake_torch.load, original_load)
            self.assertIs(pipeline.download_checkpoint, original_download)


if __name__ == "__main__":
    unittest.main()
