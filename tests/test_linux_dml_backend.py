"""Production orchestration checks without depending on a GPU or AudioSR weights."""

from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "effects/audio_sr"))
import linux_dml_backend as backend


class BoundedBackendTests(unittest.TestCase):
    def test_atomic_result_preserves_previous_checkpoint_if_replace_fails(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            path = Path(temporary) / "result.npy"
            original = np.array([0.25, -0.5], dtype=np.float32)
            backend.atomic_npy(path, original)
            with patch.object(backend.os, "replace", side_effect=OSError("interrupted")):
                with self.assertRaisesRegex(OSError, "interrupted"):
                    backend.atomic_npy(path, np.array([0.75], dtype=np.float32))
            np.testing.assert_array_equal(np.load(path, allow_pickle=False), original)

    def test_vocoder_schedules_fresh_gpu_worker_after_saved_tiles(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            work = Path(temporary)
            folder = work / "channel_00_window_00000"
            folder.mkdir()
            args = SimpleNamespace(checkpoint=work / "basic.ckpt", steps=20,
                                   guidance=2.6, seed=42, threads=2,
                                   windows_per_channel=1, precision="fp32",
                                   window_seconds="5.12", min_running_free_gib=0,
                                   vocoder_tiles_per_worker=2,
                                   require_gpu_vocoder=True)
            launches = []

            def launch(command, **_kwargs):
                self.assertEqual(command[command.index("--vocoder-tiles-per-worker") + 1],
                                 "2")
                launches.append(1)
                if len(launches) == 1:
                    for index in range(2):
                        backend.atomic_npz(folder / f"vocoder_tile_{index:03d}.npz",
                                           waveform=np.zeros((1, 1, 61440), np.float32))
                else:
                    for index in range(2, 4):
                        backend.atomic_npz(folder / f"vocoder_tile_{index:03d}.npz",
                                           waveform=np.zeros((1, 1, 61440), np.float32))
                    backend.atomic_npz(folder / "vocoder.npz",
                                       waveform=np.zeros((1, 1, 512 * 480), np.float32))
                return SimpleNamespace(poll=lambda: 0, returncode=0)

            with patch.object(backend.subprocess, "Popen", side_effect=launch), \
                 patch.object(backend.time, "sleep"):
                backend._run_stage(args, "vocoder", [(0, 0)], work, 0, 1)
            self.assertEqual(len(launches), 2)

    def test_vocoder_budget_does_not_loop_without_progress(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            work = Path(temporary)
            (work / "channel_00_window_00000").mkdir()
            args = SimpleNamespace(checkpoint=work / "basic.ckpt", steps=20,
                                   guidance=2.6, seed=42, threads=2,
                                   windows_per_channel=1, precision="fp32",
                                   window_seconds="5.12", min_running_free_gib=0,
                                   vocoder_tiles_per_worker=2,
                                   require_gpu_vocoder=True)
            launches = []

            def launch(_command, **_kwargs):
                launches.append(1)
                return SimpleNamespace(poll=lambda: 0, returncode=0)

            with patch.object(backend.subprocess, "Popen", side_effect=launch), \
                 patch.object(backend.time, "sleep"):
                with self.assertRaisesRegex(RuntimeError, "vocoder failed"):
                    backend._run_stage(args, "vocoder", [(0, 0)], work, 0, 1)
            self.assertEqual(len(launches), 1)

    def test_vocoder_oom_restarts_worker_after_a_saved_tile(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            work = Path(temporary)
            folder = work / "channel_00_window_00000"
            folder.mkdir()
            args = SimpleNamespace(checkpoint=work / "basic.ckpt", steps=20,
                                   guidance=2.6, seed=42, threads=2,
                                   windows_per_channel=1, precision="fp32",
                                   window_seconds="auto", min_running_free_gib=0,
                                   require_gpu_vocoder=True)
            launches = []

            def launch(_command, stdout, **_kwargs):
                launches.append(1)
                if len(launches) == 1:
                    backend.atomic_npz(folder / "vocoder_tile_000.npz",
                                       waveform=np.zeros((1, 1, 61440), np.float32))
                    stdout.write("There is not enough GPU video memory available!\n")
                    code = 1
                else:
                    backend.atomic_npz(folder / "vocoder.npz",
                                       waveform=np.zeros((1, 1, 61440), np.float32))
                    code = 0
                stdout.flush()
                return SimpleNamespace(poll=lambda: code, returncode=code)

            with patch.object(backend.subprocess, "Popen", side_effect=launch), \
                 patch.object(backend.time, "sleep"):
                backend._run_stage(args, "vocoder", [(0, 0)], work, 0, 1)
            self.assertEqual(len(launches), 2)

    def test_vocoder_oom_without_checkpoint_progress_stops(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            work = Path(temporary)
            (work / "channel_00_window_00000").mkdir()
            args = SimpleNamespace(checkpoint=work / "basic.ckpt", steps=20,
                                   guidance=2.6, seed=42, threads=2,
                                   windows_per_channel=1, precision="fp32",
                                   window_seconds="auto", min_running_free_gib=0,
                                   require_gpu_vocoder=True)
            launches = []

            def launch(_command, stdout, **_kwargs):
                launches.append(1)
                stdout.write("There is not enough GPU video memory available!\n")
                stdout.flush()
                return SimpleNamespace(poll=lambda: 1, returncode=1)

            with patch.object(backend.subprocess, "Popen", side_effect=launch), \
                 patch.object(backend.time, "sleep"):
                with self.assertRaisesRegex(RuntimeError, "vocoder failed"):
                    backend._run_stage(args, "vocoder", [(0, 0)], work, 0, 1)
            self.assertEqual(len(launches), 1)

    def test_trial_window_geometry_matches_windows_vocoder_tiles(self):
        self.assertEqual(backend.window_frames(SimpleNamespace(window_seconds="auto")), 128)
        self.assertEqual(backend.window_frames(SimpleNamespace(window_seconds="2.56")), 256)
        self.assertEqual(backend.window_frames(SimpleNamespace(window_seconds="5.12")), 512)
        self.assertEqual(backend.latent_shape(SimpleNamespace(window_seconds="5.12")),
                         (1, 16, 64, 32))
        self.assertEqual(backend.vocoder_tiles(512),
                         [(0, 128, 0, 192), (128, 256, 64, 320),
                          (256, 384, 192, 448), (384, 512, 320, 512)])
        self.assertEqual(backend.vocoder_tiles(256),
                         [(0, 128, 0, 192), (128, 256, 64, 256)])

    def test_checkpoint_shape_changes_with_trial_window(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            folder = Path(temporary)
            backend.atomic_npz(folder / "decoded.npz",
                               decoded=np.ones((1, 256, 256), np.float32))
            self.assertTrue(backend._stage_ready(folder, "mel", 256))
            self.assertFalse(backend._stage_ready(folder, "mel", 128))
            np.save(folder / "result.npy", np.ones(256 * 480, np.float32))
            self.assertTrue(backend._stage_ready(folder, "finish", 256))
            self.assertFalse(backend._stage_ready(folder, "finish", 128))

    def test_trial_window_planning_and_output_length(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            root = Path(temporary)
            source = root / "input.wav"
            source.write_bytes(b"fixture")
            checkpoint = root / "basic.ckpt"
            checkpoint.write_bytes(b"fixture")
            output = root / "output.wav"
            samples = 130_000
            data = np.full((samples, 1), .02, np.float32)
            fake_sf = types.ModuleType("soundfile")
            fake_sf.read = lambda *_a, **_k: (data.copy(), 48_000)
            fake_scipy = types.ModuleType("scipy")
            fake_signal = types.ModuleType("scipy.signal")
            fake_signal.resample_poly = lambda *_a, **_k: self.fail("No resample expected")
            fake_scipy.signal = fake_signal
            calls = []

            def finish_only(_args, stage, items, work, _base, _total):
                calls.append((stage, tuple(items)))
                if stage == "finish":
                    for channel, index in items:
                        folder = work / f"channel_{channel:02d}_window_{index:05d}"
                        np.save(folder / "result.npy", np.load(folder / "source.npy",
                                allow_pickle=False), allow_pickle=False)

            args = SimpleNamespace(device="DML", model_variant="basic",
                                   checkpoint=checkpoint, input=source, output=output,
                                   steps=2, guidance=2.6, seed=42, threads=2,
                                   window_seconds="2.56", output_rms="intel-per-channel",
                                   resume=False)
            with patch.dict(sys.modules, {"soundfile": fake_sf, "scipy": fake_scipy,
                                          "scipy.signal": fake_signal}), \
                 patch.object(backend.sys, "platform", "linux"), \
                 patch.object(backend, "wsl_gpu_available", return_value=True), \
                 patch.object(backend, "_run_stage", side_effect=finish_only):
                backend.run(args)
            self.assertEqual([call for call in calls if call[0] == "finish"],
                             [("finish", ((0, 0), (0, 1)))])
            self.assertEqual(len(output.read_bytes()), 44 + samples * 4)

    def test_vocoder_recovers_only_missing_windows_after_gpu_worker_exits(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            work = Path(temporary)
            folders = [work / f"channel_00_window_{index:05d}" for index in range(2)]
            for folder in folders:
                folder.mkdir()
            calls = []

            class FinishedWorker:
                def __init__(self, command, **_kwargs):
                    device = command[command.index("--vocoder-device") + 1]
                    calls.append(device)
                    if device == "directml":
                        backend.atomic_npz(folders[0] / "vocoder.npz",
                                           waveform=np.ones((1, 1, backend.SAMPLES), np.float32))
                        self.returncode = 1
                    else:
                        self.assert_only_missing()
                        backend.atomic_npz(folders[1] / "vocoder.npz",
                                           waveform=np.ones((1, 1, backend.SAMPLES), np.float32))
                        self.returncode = 0

                @staticmethod
                def assert_only_missing():
                    assert backend._stage_ready(folders[0], "vocoder")
                    assert not backend._stage_ready(folders[1], "vocoder")

                def poll(self):
                    return self.returncode

            args = SimpleNamespace(checkpoint=work / "basic.ckpt", steps=50,
                                   guidance=2.6, seed=42, threads=2,
                                   min_running_free_gib=0.5)
            with patch.object(backend.subprocess, "Popen", FinishedWorker):
                backend._run_stage(args, "vocoder", [(0, 0), (0, 1)], work, 0, 2)
            self.assertEqual(calls, ["directml", "cpu"])
            self.assertTrue(all(backend._stage_ready(folder, "vocoder")
                                for folder in folders))

    def test_exact_silence_does_not_load_gpu_models(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            root = Path(temporary)
            source = root / "input.wav"
            source.write_bytes(b"silent input")
            checkpoint = root / "basic.ckpt"
            checkpoint.write_bytes(b"synthetic checkpoint")
            output = root / "output.wav"
            fake_sf = types.ModuleType("soundfile")
            fake_sf.read = lambda *_args, **_kwargs: (np.zeros((800, 1), np.float32), 48_000)
            fake_scipy = types.ModuleType("scipy")
            fake_signal = types.ModuleType("scipy.signal")
            fake_signal.resample_poly = lambda *_args, **_kwargs: self.fail("No resample expected")
            fake_scipy.signal = fake_signal
            args = SimpleNamespace(device="DML", model_variant="basic",
                                   checkpoint=checkpoint, input=source, output=output,
                                   steps=2, guidance=2.6, seed=42, threads=2,
                                   output_rms="intel-per-channel", resume=False)
            with patch.dict(sys.modules, {"soundfile": fake_sf, "scipy": fake_scipy,
                                          "scipy.signal": fake_signal}), \
                 patch.object(backend.sys, "platform", "linux"), \
                 patch.object(backend, "wsl_gpu_available", return_value=True), \
                 patch.object(backend, "_run_stage", side_effect=AssertionError("GPU stage called")):
                backend.run(args)
            result = np.frombuffer(output.read_bytes()[44:], dtype="<f4")
            self.assertEqual(result.shape, (800,))
            self.assertFalse(np.any(result))

    def test_stereo_windows_resume_and_float_output(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            root = Path(temporary)
            source = root / "input.wav"
            source.write_bytes(b"synthetic test input")
            checkpoint = root / "basic.ckpt"
            checkpoint.write_bytes(b"synthetic checkpoint")
            output = root / "output.wav"
            samples = 70_000
            t = np.arange(samples, dtype=np.float32)
            original = np.stack((.12 * np.sin(t * .03),
                                 .03 * np.cos(t * .021)), axis=1).astype(np.float32)
            fake_sf = types.ModuleType("soundfile")
            fake_sf.read = lambda *_args, **_kwargs: (original.copy(), 48_000)
            fake_scipy = types.ModuleType("scipy")
            fake_signal = types.ModuleType("scipy.signal")
            fake_signal.resample_poly = lambda *_args, **_kwargs: self.fail("No resample expected")
            fake_scipy.signal = fake_signal
            calls = []

            def fake_stage(_args, stage, items, work, _completed_base, _total):
                calls.append((stage, tuple(items)))
                if stage == "finish":
                    for channel, index in items:
                        folder = work / f"channel_{channel:02d}_window_{index:05d}"
                        np.save(folder / "result.npy",
                                np.load(folder / "source.npy", allow_pickle=False),
                                allow_pickle=False)

            args = SimpleNamespace(device="DML", model_variant="basic",
                                   checkpoint=checkpoint, input=source, output=output,
                                   steps=2, guidance=2.6, seed=42, threads=2,
                                   output_rms="intel-per-channel", resume=False)
            with patch.dict(sys.modules, {"soundfile": fake_sf, "scipy": fake_scipy,
                                          "scipy.signal": fake_signal}), \
                 patch.object(backend.sys, "platform", "linux"), \
                 patch.object(backend, "wsl_gpu_available", return_value=True), \
                 patch.object(backend, "_run_stage", side_effect=fake_stage):
                backend.run(args)
                self.assertEqual(len([c for c in calls if c[0] == "finish"]), 2)
                payload = output.read_bytes()
                self.assertEqual(payload[:4], b"RIFF")
                self.assertEqual(struct.unpack_from("<H", payload, 22)[0], 2)
                result = np.frombuffer(payload[44:], dtype="<f4").reshape(-1, 2)
                np.testing.assert_allclose(result, original, atol=2e-6)
                output.unlink()
                args.resume = True
                calls.clear()
                backend.run(args)
                self.assertFalse(calls)

    def test_cross_channel_group_reuses_one_model_for_stereo_windows(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            root = Path(temporary)
            source = root / "input.wav"
            source.write_bytes(b"fixture")
            checkpoint = root / "basic.ckpt"
            checkpoint.write_bytes(b"fixture")
            output = root / "output.wav"
            original = np.full((70_000, 2), .02, np.float32)
            fake_sf = types.ModuleType("soundfile")
            fake_sf.read = lambda *_a, **_k: (original.copy(), 48_000)
            fake_scipy = types.ModuleType("scipy")
            fake_signal = types.ModuleType("scipy.signal")
            fake_signal.resample_poly = lambda *_a, **_k: self.fail("No resample expected")
            fake_scipy.signal = fake_signal
            calls = []

            def fake_stage(_args, stage, items, work, _base, _total):
                calls.append((stage, tuple(items)))
                if stage == "finish":
                    for channel, index in items:
                        folder = work / f"channel_{channel:02d}_window_{index:05d}"
                        np.save(folder / "result.npy", np.load(folder / "source.npy",
                                allow_pickle=False), allow_pickle=False)

            args = SimpleNamespace(device="DML", model_variant="basic",
                                   checkpoint=checkpoint, input=source, output=output,
                                   steps=2, guidance=2.6, seed=42, threads=2,
                                   output_rms="intel-per-channel", resume=False,
                                   cross_channel_group=True)
            with patch.dict(sys.modules, {"soundfile": fake_sf, "scipy": fake_scipy,
                                          "scipy.signal": fake_signal}), \
                 patch.object(backend.sys, "platform", "linux"), \
                 patch.object(backend, "wsl_gpu_available", return_value=True), \
                 patch.object(backend, "_run_stage", side_effect=fake_stage):
                backend.run(args)
            self.assertEqual([entry for entry in calls if entry[0] == "finish"],
                             [("finish", ((0, 0), (0, 1), (1, 0), (1, 1)))])
            np.testing.assert_array_equal(
                np.frombuffer(output.read_bytes()[44:], dtype="<f4").reshape(-1, 2),
                original)

    def test_interrupted_channel_group_resumes_without_repeating_completed_channel(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            root = Path(temporary)
            source = root / "input.wav"
            source.write_bytes(b"fixture")
            checkpoint = root / "basic.ckpt"
            checkpoint.write_bytes(b"fixture")
            output = root / "output.wav"
            original = np.full((70_000, 2), .02, np.float32)
            fake_sf = types.ModuleType("soundfile")
            fake_sf.read = lambda *_a, **_k: (original.copy(), 48_000)
            fake_scipy = types.ModuleType("scipy")
            fake_signal = types.ModuleType("scipy.signal")
            fake_signal.resample_poly = lambda *_a, **_k: self.fail("No resample expected")
            fake_scipy.signal = fake_signal
            calls = []

            def fake_stage(_args, stage, items, work, _base, _total):
                calls.append((stage, tuple(items)))
                if stage == "prepare" and items[0][0] == 1 and not _args.resume:
                    raise RuntimeError("simulated interrupted GPU worker")
                if stage == "finish":
                    for channel, index in items:
                        folder = work / f"channel_{channel:02d}_window_{index:05d}"
                        np.save(folder / "result.npy", np.load(folder / "source.npy",
                                allow_pickle=False), allow_pickle=False)

            args = SimpleNamespace(device="DML", model_variant="basic",
                                   checkpoint=checkpoint, input=source, output=output,
                                   steps=2, guidance=2.6, seed=42, threads=2,
                                   output_rms="intel-per-channel", resume=False)
            with patch.dict(sys.modules, {"soundfile": fake_sf, "scipy": fake_scipy,
                                          "scipy.signal": fake_signal}), \
                 patch.object(backend.sys, "platform", "linux"), \
                 patch.object(backend, "wsl_gpu_available", return_value=True), \
                 patch.object(backend, "_run_stage", side_effect=fake_stage):
                with self.assertRaisesRegex(RuntimeError, "simulated interrupted"):
                    backend.run(args)
                self.assertFalse(output.exists())
                calls.clear()
                args.resume = True
                backend.run(args)
            self.assertTrue(calls)
            self.assertTrue(all(items[0][0] == 1 for _, items in calls))
            np.testing.assert_array_equal(
                np.frombuffer(output.read_bytes()[44:], dtype="<f4").reshape(-1, 2),
                original)

    def test_corrupt_stage_result_does_not_count_as_completed(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            folder = Path(temporary)
            (folder / "result.npy").write_bytes(b"partial")
            self.assertFalse(backend._stage_ready(folder, "finish"))
            np.save(folder / "result.npy", np.ones(backend.SAMPLES, np.float32))
            self.assertTrue(backend._stage_ready(folder, "finish"))


if __name__ == "__main__":
    unittest.main()
