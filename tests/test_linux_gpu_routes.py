"""GPU routing checks that do not require a physical GPU."""

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "effects" / "audio_sr"))
from openvino_device import (compile_with_cpu_fallback, device_available,
                             validate_device)
from ov_bridge import super_resolve


class FakeModel:
    inputs = [object()]
    outputs = [object()]

    def __init__(self, fail=False):
        self.fail = fail

    def __call__(self, inputs):
        if self.fail:
            raise RuntimeError("GPU allocation failed")
        return inputs

    def output(self, index):
        return index


class DeviceTests(unittest.TestCase):
    def test_device_validation_and_visibility(self):
        self.assertEqual(validate_device("GPU.1"), "GPU.1")
        self.assertTrue(device_available("GPU", ["CPU", "GPU.0"]))
        self.assertTrue(device_available("GPU.0", ["CPU", "GPU"]))
        self.assertFalse(device_available("GPU.1", ["GPU.0"]))
        for invalid in ("CUDA", "ROCM", "GPU.abc", "AUTO", "CPU,GPU"):
            with self.assertRaises(ValueError):
                validate_device(invalid)

    def test_compile_and_inference_fallback(self):
        compiled = []

        def compile_for(device):
            compiled.append(device)
            return FakeModel(fail=(device == "GPU"))

        model = compile_with_cpu_fallback(compile_for, "GPU", "ddpm")
        self.assertEqual(model([1]), [1])
        self.assertEqual(model([2]), [2])
        self.assertEqual(compiled, ["GPU", "CPU"])
        self.assertEqual(model.device, "CPU")

    def test_strict_gpu_does_not_hide_failure(self):
        model = compile_with_cpu_fallback(lambda device: FakeModel(fail=True),
                                          "GPU", "ddpm", require_gpu=True)
        with self.assertRaisesRegex(RuntimeError, "allocation"):
            model([1])

    def test_gpu_compile_fallback(self):
        def compile_for(device):
            if device == "GPU":
                raise RuntimeError("unsupported graph")
            return FakeModel()

        model = compile_with_cpu_fallback(compile_for, "GPU", "vocoder")
        self.assertEqual(model.device, "CPU")
        self.assertEqual(model([3]), [3])
        with self.assertRaisesRegex(RuntimeError, "unsupported"):
            compile_with_cpu_fallback(compile_for, "GPU", "vocoder", require_gpu=True)


class BridgeRouteTests(unittest.TestCase):
    def test_intel_gpu_dry_run_selects_gpu_runner_and_strict_mode(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "audiosr/basic").mkdir(parents=True)
            (root / "audiosr/basic/ddpm.xml").touch()
            (root / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")).touch()
            (root / "input.wav").touch()
            config = {"model_root": str(root), "ffmpeg_bin": str(root),
                      "super_resolution": {"enabled": True, "backend": "openvino",
                                           "device": "GPU", "require_gpu": True,
                                           "openvino_python": sys.executable}}
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(super_resolve(config, root / "input.wav",
                                               root / "output.wav", False, True), 0)
            report = json.loads(output.getvalue())
            self.assertIn("--require-gpu", report["command"])
            self.assertIn("--device", report["command"])
            self.assertIn("GPU", report["command"])
            self.assertTrue(report["command"][1].endswith("audio_sr_runner.py"))

    def test_wsl_directml_dry_run_selects_upstream_worker(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "ffmpeg").touch()
            (root / "input.wav").touch()
            checkpoint = root / "basic.ckpt"
            checkpoint.touch()
            config = {"model_root": str(root), "ffmpeg_bin": str(root),
                      "super_resolution": {"enabled": True,
                                           "backend": "upstream-pytorch",
                                           "device": "DML",
                                           "pytorch_python": sys.executable,
                                           "pytorch_checkpoint": str(checkpoint)}}
            output = io.StringIO()
            # Exercise the Linux command route even when CI runs on Windows.
            with mock.patch("ov_bridge.os", types.SimpleNamespace(name="posix")):
                with contextlib.redirect_stdout(output):
                    self.assertEqual(super_resolve(config, root / "input.wav",
                                                   root / "output.wav", False, True), 0)
            command = json.loads(output.getvalue())["command"]
            self.assertTrue(command[1].endswith("audio_sr_upstream_runner.py"))
            self.assertEqual(command[command.index("--device") + 1], "DML")
            self.assertIn("--require-gpu", command)


if __name__ == "__main__":
    unittest.main()
