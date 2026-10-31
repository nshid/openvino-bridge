"""CPU-only tests for GPU VAE orchestration and fallback behavior."""

from pathlib import Path
import json
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

from audio_sr_gpu_vae import GPUVaeSettings, try_decode
from audio_sr_gpu_vae_trial import _load_latent


class GPUVaeOrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.settings = GPUVaeSettings(
            python=Path(sys.executable), checkpoint=Path(__file__),
            audiosr_site_packages=self.root,
        )
        self.latent = np.zeros((1, 16, 64, 32), dtype=np.float32)

    @mock.patch("audio_sr_gpu_vae.memory_snapshot", return_value={"available_physical_gib": 8.0})
    @mock.patch("audio_sr_gpu_vae.subprocess.run")
    def test_valid_worker_output(self, run, _memory):
        def fake_worker(command, **_kwargs):
            self.assertIn("--worker", command)
            self.assertNotIn("--reference", command)
            output_dir = Path(command[command.index("--output-dir") + 1])
            np.savez(output_dir / "directml_vae_decoded.npz",
                     decoded=np.zeros((1, 512, 256), dtype=np.float32))
            return mock.Mock(returncode=0, stdout="stage=gpu-vae-complete")

        run.side_effect = fake_worker
        result = try_decode(self.latent, self.root, self.settings)
        self.assertEqual(result.shape, (1, 512, 256))

    @mock.patch("audio_sr_gpu_vae.memory_snapshot", return_value={"available_physical_gib": 8.0})
    @mock.patch("audio_sr_gpu_vae.subprocess.run", return_value=mock.Mock(returncode=1, stdout="GPU error"))
    def test_worker_error_falls_back(self, _run, _memory):
        self.assertIsNone(try_decode(self.latent, self.root, self.settings))

    @mock.patch("audio_sr_gpu_vae.memory_snapshot", return_value={"available_physical_gib": 3.0})
    @mock.patch("audio_sr_gpu_vae.subprocess.run")
    def test_low_memory_skips_worker(self, run, _memory):
        self.assertIsNone(try_decode(self.latent, self.root, self.settings))
        run.assert_not_called()

    @mock.patch("audio_sr_gpu_vae.memory_snapshot", return_value={"available_physical_gib": 8.0})
    @mock.patch("audio_sr_gpu_vae.subprocess.run")
    def test_bad_shape_falls_back(self, run, _memory):
        def fake_worker(command, **_kwargs):
            output_dir = Path(command[command.index("--output-dir") + 1])
            np.savez(output_dir / "directml_vae_decoded.npz",
                     decoded=np.zeros((1, 1, 256), dtype=np.float32))
            return mock.Mock(returncode=0, stdout="")

        run.side_effect = fake_worker
        self.assertIsNone(try_decode(self.latent, self.root, self.settings))

    @mock.patch("audio_sr_gpu_vae.memory_snapshot", return_value={"available_physical_gib": 8.0})
    @mock.patch("audio_sr_gpu_vae.subprocess.run")
    def test_ten_second_window(self, run, _memory):
        self.latent = np.zeros((1, 16, 128, 32), dtype=np.float32)

        def fake_worker(command, **_kwargs):
            output_dir = Path(command[command.index("--output-dir") + 1])
            np.savez(output_dir / "directml_vae_decoded.npz",
                     decoded=np.zeros((1, 1024, 256), dtype=np.float32))
            return mock.Mock(returncode=0, stdout="")

        run.side_effect = fake_worker
        self.assertEqual(try_decode(self.latent, self.root, self.settings).shape,
                         (1, 1024, 256))

    @mock.patch("audio_sr_gpu_vae.memory_snapshot", return_value={"available_physical_gib": 8.0})
    @mock.patch("audio_sr_gpu_vae.subprocess.run")
    def test_short_tail_requires_explicit_gate(self, run, _memory):
        self.latent = np.zeros((1, 16, 32, 32), dtype=np.float32)
        with self.assertRaises(ValueError):
            try_decode(self.latent, self.root, self.settings)

        def fake_worker(command, **_kwargs):
            self.assertIn("--allow-short-tail", command)
            output_dir = Path(command[command.index("--output-dir") + 1])
            np.savez(output_dir / "directml_vae_decoded.npz",
                     decoded=np.zeros((1, 256, 256), dtype=np.float32))
            return mock.Mock(returncode=0, stdout="")

        run.side_effect = fake_worker
        self.assertEqual(try_decode(self.latent, self.root, self.settings,
                                    short_tail=True).shape, (1, 256, 256))

    def test_short_tail_worker_latent_requires_explicit_gate(self):
        path = self.root / "latent.npy"
        np.save(path, np.zeros((1, 16, 32, 32), dtype=np.float32))
        with self.assertRaises(ValueError):
            _load_latent(path)
        self.assertEqual(_load_latent(path, allow_short_tail=True).shape,
                         (1, 16, 32, 32))
        np.save(path, np.zeros((1, 16, 16, 32), dtype=np.float32))
        with self.assertRaises(ValueError):
            _load_latent(path)
        self.assertEqual(_load_latent(path, allow_short_tail=True).shape,
                         (1, 16, 16, 32))

    @mock.patch("audio_sr_gpu_vae.memory_snapshot", return_value={"available_physical_gib": 8.0})
    @mock.patch("audio_sr_gpu_vae.subprocess.run")
    def test_128_frame_tail_requires_gate_and_checks_result(self, run, _memory):
        latent = np.zeros((1, 16, 16, 32), dtype=np.float32)
        with self.assertRaises(ValueError):
            try_decode(latent, self.root, self.settings)

        def fake_worker(command, **_kwargs):
            self.assertIn("--allow-short-tail", command)
            output_dir = Path(command[command.index("--output-dir") + 1])
            np.savez(output_dir / "directml_vae_decoded.npz",
                     decoded=np.zeros((1, 128, 256), dtype=np.float32))
            return mock.Mock(returncode=0, stdout="")

        run.side_effect = fake_worker
        self.assertEqual(try_decode(latent, self.root, self.settings,
                                    short_tail=True).shape, (1, 128, 256))

    @mock.patch("audio_sr_gpu_vae.memory_snapshot", return_value={"available_physical_gib": 8.0})
    @mock.patch("audio_sr_gpu_vae.subprocess.run")
    def test_timeout_falls_back(self, run, _memory):
        import subprocess

        run.side_effect = subprocess.TimeoutExpired(cmd="gpu-vae", timeout=1)
        self.assertIsNone(try_decode(self.latent, self.root, self.settings))

    @mock.patch("audio_sr_gpu_vae.memory_snapshot", return_value={"available_physical_gib": 8.0})
    @mock.patch("audio_sr_gpu_vae.subprocess.run")
    def test_model_ready_callback_runs_before_decode_completes(self, run, _memory):
        observed = []

        def fake_worker(command, **_kwargs):
            output_dir = Path(command[command.index("--output-dir") + 1])
            (output_dir / "gpu_vae_ready.json").write_text(
                json.dumps({"checkpoint_size": 123}), encoding="utf-8")
            time.sleep(0.35)
            np.savez(output_dir / "directml_vae_decoded.npz",
                     decoded=np.zeros((1, 512, 256), dtype=np.float32))
            return mock.Mock(returncode=0, stdout="")

        run.side_effect = fake_worker
        result = try_decode(self.latent, self.root, self.settings,
                            on_model_ready=lambda ready: observed.append(ready))
        self.assertEqual(result.shape, (1, 512, 256))
        self.assertEqual(observed, [{"checkpoint_size": 123}])


if __name__ == "__main__":
    unittest.main()
