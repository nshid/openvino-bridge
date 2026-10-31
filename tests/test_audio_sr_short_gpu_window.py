"""CPU-only gate checks for the 5.12-second DirectML DDPM path."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from audio_sr_ddpm_directml_probe import short_window_validated
from audio_sr_directml_ddim_worker import _latent


class ShortGPUWindowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model_dir = self.root / "model-fp16"
        self.model_dir.mkdir()
        self.openvino_model = self.root / "ddpm.xml"
        self.openvino_model.write_text("test", encoding="utf-8")
        (self.root / "reference.json").write_text(json.dumps({
            "status": "reference_ready", "shape": [1, 16, 64, 32],
            "model": str(self.openvino_model),
        }), encoding="utf-8")
        (self.root / "gpu_report.json").write_text(json.dumps({
            "status": "passed", "relative_rmse_vs_openvino_cpu": 0.002,
            "max_abs_difference": 0.014,
            "node_provider_counts": {"DmlExecutionProvider": 100},
        }), encoding="utf-8")

    @mock.patch("audio_sr_ddpm_directml_probe._verify_assets", return_value={})
    def test_matching_reports_admit_short_window(self, _verify):
        self.assertEqual(short_window_validated(self.model_dir, self.openvino_model),
                         (True, "validated-5.12-graph"))

    @mock.patch("audio_sr_ddpm_directml_probe._verify_assets", return_value={})
    def test_cpu_reference_mismatch_defers(self, _verify):
        other = self.root / "other.xml"
        self.assertEqual(short_window_validated(self.model_dir, other)[1],
                         "cpu-reference-mismatch")

    @mock.patch("audio_sr_ddpm_directml_probe._verify_assets", return_value={})
    def test_missing_gpu_nodes_defers(self, _verify):
        report = self.root / "gpu_report.json"
        data = json.loads(report.read_text(encoding="utf-8"))
        data["node_provider_counts"] = {"CPUExecutionProvider": 100}
        report.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(short_window_validated(self.model_dir, self.openvino_model)[1],
                         "gpu-probe-not-passed")

    def test_checkpoint_shape_validation(self):
        path = self.root / "step.npy"
        np.save(path, np.zeros((1, 16, 64, 32), dtype=np.float32))
        self.assertEqual(_latent(path, (1, 16, 64, 32)).shape,
                         (1, 16, 64, 32))
        with self.assertRaises(RuntimeError):
            _latent(path, (1, 16, 128, 32))


if __name__ == "__main__":
    unittest.main()
