"""CPU-only checks for opt-in FP32 bridge command construction."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import ov_bridge


class FP32BridgeConfigTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "input.wav"
        self.source.write_bytes(b"fixture")
        model_root = self.root / "models"
        (model_root / "audiosr" / "basic").mkdir(parents=True)
        (model_root / "audiosr" / "basic" / "ddpm.xml").write_bytes(b"fixture")
        ffmpeg = self.root / "ffmpeg"
        ffmpeg.mkdir()
        (ffmpeg / "ffmpeg.exe").write_bytes(b"fixture")
        self.runtime = self.root / "python.exe"
        self.runtime.write_bytes(b"fixture")
        self.model_dir = self.root / "fp32"
        self.model_dir.mkdir()
        for name in ("ddpm.onnx", "ddpm.onnx.data", "vae_feature_extract.onnx"):
            (self.model_dir / name).write_bytes(b"fixture")
        self.validation = self.root / "controlled_precision_report.json"
        self.validation.write_text('{"status":"passed"}', encoding="utf-8")
        self.config = {"model_root": str(model_root), "ffmpeg_bin": str(ffmpeg),
                       "super_resolution": {"enabled": True, "backend": "openvino", "device": "CPU",
                                            "openvino_python": str(self.runtime),
                                            "ddpm_directml_experimental": True,
                                            "ddpm_directml_python": str(self.runtime),
                                            "ddpm_directml_model_dir": str(self.model_dir),
                                            "ddpm_directml_precision": "fp32",
                                            "ddpm_fp32_validation_report": str(self.validation),
                                            "conditioner_directml_experimental": True,
                                            "conditioner_directml_python": str(self.runtime),
                                            "conditioner_directml_model": str(self.model_dir / "vae_feature_extract.onnx")}}

    def _dry_run(self, precision=None):
        stream = io.StringIO()
        with mock.patch.object(ov_bridge, "_python_status", return_value={"runnable": True}), \
             contextlib.redirect_stdout(stream):
            ov_bridge.super_resolve(self.config, self.source, self.root / "output.wav",
                                    False, True, 2, precision_override=precision)
        return json.loads(stream.getvalue())

    def test_fp32_and_conditioner_are_passed_to_runner(self):
        result = self._dry_run()
        command = result["command"]
        self.assertIn("--experimental-ddpm-directml-precision", command)
        self.assertEqual(command[command.index("--experimental-ddpm-directml-precision") + 1], "fp32")
        self.assertIn("--experimental-ddpm-fp32-validation-report", command)
        self.assertIn("--experimental-conditioner-directml-python", command)
        self.assertIn("--experimental-conditioner-directml-model", command)
        self.assertIn("--experimental-ddpm-directml-fallback-cpu", command)
        self.assertIsNone(result["conditioner_gpu_fallback_reason"])

    def test_intel_style_output_controls_and_music_removal(self):
        command = self._dry_run()["command"]
        self.assertEqual(command[command.index("--output-rms") + 1], "intel-per-channel")
        self.assertNotIn("--experimental-silence-bypass", command)
        stream = io.StringIO()
        with mock.patch.object(ov_bridge, "_python_status", return_value={"runnable": True}), \
             contextlib.redirect_stdout(stream):
            ov_bridge.super_resolve(self.config, self.source, self.root / "output.wav",
                                    False, True, 50, output_rms_override="off",
                                    seed_override=123, guidance_override=2.5)
        command = json.loads(stream.getvalue())["command"]
        self.assertEqual(command[command.index("--output-rms") + 1], "off")
        self.assertEqual(command[command.index("--seed") + 1], "123")
        self.assertEqual(command[command.index("--guidance") + 1], "2.5")
        with self.assertRaisesRegex(ValueError, "Unknown Super Resolution model"):
            ov_bridge.super_resolve(self.config, self.source, self.root / "output.wav",
                                    False, True, model="music")

    def test_legacy_silence_bypass_cli_flag_is_preserved(self):
        self.assertNotIn("--experimental-silence-bypass", self._dry_run()["command"])
        stream = io.StringIO()
        with mock.patch.object(ov_bridge, "_python_status", return_value={"runnable": True}), \
             contextlib.redirect_stdout(stream):
            ov_bridge.super_resolve(self.config, self.source, self.root / "output.wav",
                                    False, True, 2, experimental_silence_bypass=True)
        command = json.loads(stream.getvalue())["command"]
        self.assertEqual(command.count("--experimental-silence-bypass"), 1)


    def test_missing_conditioner_model_falls_back_without_disabling_diffusion(self):
        self.config["super_resolution"]["conditioner_directml_model"] = str(self.root / "missing.onnx")
        result = self._dry_run()
        self.assertEqual(result["conditioner_gpu_fallback_reason"], "missing-model")
        self.assertNotIn("--experimental-conditioner-directml-python", result["command"])
        self.assertIn("--experimental-ddpm-directml-precision", result["command"])

    def test_short_tail_is_opt_in(self):
        self.assertNotIn("--experimental-short-tail", self._dry_run()["command"])
        self.config["super_resolution"]["short_tail_256_experimental"] = True
        self.assertNotIn("--experimental-short-tail", self._dry_run()["command"])
        cpu_python = self.root / "cpu" / "Scripts" / "python.exe"
        cpu_python.parent.mkdir(parents=True)
        cpu_python.write_bytes(b"fixture")
        gpu_python = self.root / "gpu" / "Scripts" / "python.exe"
        gpu_python.parent.mkdir(parents=True)
        gpu_python.write_bytes(b"fixture")
        (self.root / "cpu" / "Lib" / "site-packages" / "audiosr").mkdir(parents=True)
        checkpoint = self.root / "checkpoint.bin"
        checkpoint.write_bytes(b"fixture")
        generator = self.root / "models.py"
        generator.write_bytes(b"fixture")
        self.config["super_resolution"].update({
            "backend": "pytorch", "pytorch_python": str(cpu_python),
            "pytorch_checkpoint": str(checkpoint), "vocoder_tile_frames": 128,
            "vocoder_directml_primary": True, "directml_python": str(gpu_python),
            "directml_generator_source": str(generator),
            "gpu_vae_experimental": True,
        })
        self.assertIn("--experimental-short-tail", self._dry_run()["command"])
        self.config["super_resolution"].update({
            "short_tail_frames": 128,
            "gpu_stage_reuse_experimental": True,
            "grouped_gpu_tail_experimental": True,
            "grouped_gpu_tail_windows": 4,
        })
        command = self._dry_run()["command"]
        self.assertEqual(command[command.index("--experimental-short-tail-frames") + 1], "128")
        self.assertEqual(command[command.index("--experimental-grouped-gpu-tail-windows") + 1], "4")
        self.config["super_resolution"]["grouped_gpu_tail_windows"] = 12
        command = self._dry_run()["command"]
        self.assertEqual(command[command.index("--experimental-grouped-gpu-tail-windows") + 1], "12")

    def test_stage_reuse_requires_fp32_conditioner_and_is_opt_in(self):
        self.assertNotIn("--experimental-gpu-stage-reuse", self._dry_run()["command"])
        self.config["super_resolution"]["gpu_stage_reuse_experimental"] = True
        self.assertIn("--experimental-gpu-stage-reuse", self._dry_run()["command"])
        self.config["super_resolution"]["conditioner_directml_experimental"] = False
        self.assertNotIn("--experimental-gpu-stage-reuse", self._dry_run()["command"])

    def test_twelve_window_stage_reuse_is_explicit_and_fp32_only(self):
        sr = self.config["super_resolution"]
        sr["gpu_stage_reuse_experimental"] = True
        command = self._dry_run()["command"]
        self.assertNotIn("--experimental-gpu-stage-reuse-max-windows", command)
        sr["gpu_stage_reuse_max_windows"] = 12
        command = self._dry_run()["command"]
        self.assertEqual(command[command.index("--experimental-gpu-stage-reuse-max-windows") + 1],
                         "12")
        sr["conditioner_directml_experimental"] = False
        self.assertNotIn("--experimental-gpu-stage-reuse-max-windows",
                         self._dry_run()["command"])

    def test_fast_stages_require_stage_reuse(self):
        self.config["super_resolution"]["gpu_stage_fast_experimental"] = True
        self.assertNotIn("--experimental-gpu-stage-fast", self._dry_run()["command"])
        self.config["super_resolution"]["gpu_stage_reuse_experimental"] = True
        self.assertIn("--experimental-gpu-stage-fast", self._dry_run()["command"])
        self.config["super_resolution"]["conditioner_directml_experimental"] = False
        self.assertNotIn("--experimental-gpu-stage-fast", self._dry_run()["command"])

    def test_fixed_ddim_shape_is_opt_in_and_only_forwarded_for_fp32_stage_reuse(self):
        sr = self.config["super_resolution"]
        self.assertNotIn("--experimental-ddim-fixed-shape", self._dry_run()["command"])
        sr["ddim_fixed_shape_experimental"] = True
        self.assertNotIn("--experimental-ddim-fixed-shape", self._dry_run()["command"])
        sr["gpu_stage_reuse_experimental"] = True
        self.assertIn("--experimental-ddim-fixed-shape", self._dry_run()["command"])
        sr["conditioner_directml_experimental"] = False
        self.assertNotIn("--experimental-ddim-fixed-shape", self._dry_run()["command"])
        sr["conditioner_directml_experimental"] = True
        fp16 = self.root / "fp16"
        fp16.mkdir()
        for name in ("ddpm.onnx", "ddpm.onnx.data"):
            (fp16 / name).write_bytes(b"fixture")
        sr["ddpm_fp16_model_dir"] = str(fp16)
        self.assertNotIn("--experimental-ddim-fixed-shape", self._dry_run("fp16")["command"])

    def test_precision_choice_switches_only_diffusion_model_for_job(self):
        fp16 = self.root / "fp16"
        fp16.mkdir()
        for name in ("ddpm.onnx", "ddpm.onnx.data"):
            (fp16 / name).write_bytes(b"fixture")
        sr = self.config["super_resolution"]
        sr["ddpm_fp16_model_dir"] = str(fp16)
        sr["gpu_stage_reuse_experimental"] = True
        sr["gpu_stage_fast_experimental"] = True
        fp16_command = self._dry_run("fp16")["command"]
        self.assertEqual(fp16_command[fp16_command.index("--experimental-ddpm-directml-precision") + 1], "fp16")
        self.assertEqual(fp16_command[fp16_command.index("--experimental-ddpm-directml-model-dir") + 1], str(fp16))
        self.assertNotIn("--experimental-ddpm-fp32-validation-report", fp16_command)
        self.assertNotIn("--experimental-short-tail", fp16_command)
        self.assertNotIn("--experimental-gpu-stage-reuse", fp16_command)
        self.assertNotIn("--experimental-gpu-stage-fast", fp16_command)
        self.assertEqual(sr["ddpm_directml_precision"], "fp32")
        self.assertEqual(sr["ddpm_directml_model_dir"], str(self.model_dir))

    def test_unregistered_precision_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "not registered"):
            self._dry_run("fp16")


if __name__ == "__main__":
    unittest.main()
