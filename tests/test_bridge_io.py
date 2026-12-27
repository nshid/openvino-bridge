"""Fast, inference-free checks for bridge audio I/O and channel handling."""

from __future__ import annotations

import sys
import io
import contextlib
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

# These tests exercise PCM I/O, not OpenVINO inference. The PyTorch AudioSR
# environment can therefore test them even when the OpenVINO venv is broken.
sys.modules.setdefault("openvino", types.ModuleType("openvino"))
groupnorm_stub = types.ModuleType("patch_audiosr_groupnorm")
groupnorm_stub.replace_groupnorm = lambda model: model
sys.modules.setdefault("patch_audiosr_groupnorm", groupnorm_stub)
import audio_sr_runner as runner
import audio_sr_hybrid_vocoder_probe as vocoder_probe
import ov_bridge


class StageReuseFixtureTests(unittest.TestCase):
    def test_precomputed_chunk_counts_as_a_timed_sample(self):
        checkpoint = Path("batched.after_ddim.npz")
        self.assertEqual(runner._chunk_timing_sample(
            True, checkpoint, {checkpoint}, 180.0, 120.0), 300.0)
        self.assertIsNone(runner._chunk_timing_sample(
            True, checkpoint, set(), 0.0, 120.0))
        self.assertEqual(runner._chunk_timing_sample(
            False, checkpoint, set(), 0.0, 120.0), 120.0)

    def test_repeated_fixture_preserves_identity_and_rejects_changes(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path = Path(folder) / "fixture.npz"
            arrays = {"latent": np.arange(8, dtype=np.float32)}
            runner._ensure_stage_reuse_fixture(path, arrays)
            original = path.read_bytes()
            runner._ensure_stage_reuse_fixture(path, arrays)
            self.assertEqual(path.read_bytes(), original)
            with self.assertRaisesRegex(RuntimeError, "fixture differs"):
                runner._ensure_stage_reuse_fixture(
                    path, {"latent": np.zeros(8, dtype=np.float32)})
            self.assertEqual(path.read_bytes(), original)

    def test_batch_failure_returns_to_normal_window_path(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root = Path(folder)
            base = runner.CHUNK_SAMPLES
            starts = [0, base - 4800]
            wav = torch.zeros((1, base * 2), dtype=torch.float32)
            args = SimpleNamespace(
                seed=42, experimental_short_tail=False,
                experimental_short_tail_frames=256, steps=50, guidance=3.5,
                experimental_conditioner_directml_python=Path("conditioner-python"),
                experimental_ddpm_directml_python=Path("ddpm-python"),
                experimental_conditioner_directml_model=Path("conditioner-model"),
                experimental_ddpm_directml_model_dir=Path("ddpm-model"))
            with patch.object(runner, "_prepare_stage_reuse_item", return_value={}), \
                 patch.object(runner, "_run_stage_reuse_group",
                              side_effect=RuntimeError("simulated GPU failure")):
                completed = runner._precompute_reused_stages(
                    wav, starts, base, torch.empty(0), args, root)
            self.assertEqual(completed, 0)
            self.assertFalse(list(root.glob("*.after_ddim.npz")))

    def test_twelve_window_prepass_remains_bounded_to_four_per_gpu_worker(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root = Path(folder)
            base = 512 * runner.HOP
            starts = [index * (base - 4800) for index in range(12)]
            wav = torch.zeros((1, starts[-1] + base), dtype=torch.float32)
            args = SimpleNamespace(
                seed=42, experimental_short_tail=False,
                experimental_short_tail_frames=256, steps=50, guidance=3.5,
                experimental_conditioner_directml_python=Path("conditioner-python"),
                experimental_ddpm_directml_python=Path("ddpm-python"),
                experimental_conditioner_directml_model=Path("conditioner-model"),
                experimental_ddpm_directml_model_dir=Path("ddpm-model"))
            sizes = []

            def fake_gpu_group(items, *_args, **_kwargs):
                sizes.append(len(items))
                for item in items:
                    item["stage_checkpoint"].write_bytes(b"test-checkpoint")

            timing = {}
            with patch.object(runner, "_prepare_stage_reuse_item", side_effect=lambda *_a: {}), \
                 patch.object(runner, "_run_stage_reuse_group", side_effect=fake_gpu_group):
                completed = runner._precompute_reused_stages(
                    wav, starts, base, torch.empty(0), args, root, timing=timing)
            self.assertEqual(sizes, [4, 4, 4])
            self.assertEqual(completed, 12)
            self.assertEqual(len(timing["paths"]), 12)

    def test_opt_in_twelve_window_prepass_uses_one_gpu_group(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root = Path(folder)
            base = 512 * runner.HOP
            starts = [index * (base - 4800) for index in range(12)]
            wav = torch.zeros((1, starts[-1] + base), dtype=torch.float32)
            args = SimpleNamespace(
                seed=42, experimental_short_tail=False,
                experimental_short_tail_frames=256, steps=50, guidance=3.5,
                experimental_gpu_stage_reuse_max_windows=12,
                experimental_conditioner_directml_python=Path("conditioner-python"),
                experimental_ddpm_directml_python=Path("ddpm-python"),
                experimental_conditioner_directml_model=Path("conditioner-model"),
                experimental_ddpm_directml_model_dir=Path("ddpm-model"))
            sizes = []

            def fake_gpu_group(items, *_args, **kwargs):
                sizes.append((len(items), kwargs["max_windows"]))
                for item in items:
                    item["stage_checkpoint"].write_bytes(b"test-checkpoint")

            with patch.object(runner, "_prepare_stage_reuse_item", side_effect=lambda *_a: {}), \
                 patch.object(runner, "_run_stage_reuse_group", side_effect=fake_gpu_group):
                completed = runner._precompute_reused_stages(
                    wav, starts, base, torch.empty(0), args, root)
            self.assertEqual(sizes, [(12, 12)])
            self.assertEqual(completed, 12)


class AudioIOTests(unittest.TestCase):
    def test_stereo_pcm24_round_trip_preserves_channels(self):
        left = np.array([0.25, 0.5, -0.25, -0.5], dtype=np.float32)
        right = -left
        source = torch.from_numpy(np.stack([left, right]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "stereo.wav"
            runner._write_pcm24(path, source)
            restored, rate = runner.load_audio(path, preserve_channels=True), runner.SAMPLE_RATE
            self.assertEqual(rate, 48_000)
            self.assertEqual(tuple(restored.shape), (2, 4))
            np.testing.assert_allclose(restored.numpy(), source.numpy(), atol=2e-7)
            mono = runner.load_audio(path)
            self.assertEqual(tuple(mono.shape), (4,))
            np.testing.assert_allclose(mono.numpy(), np.zeros(4), atol=2e-7)

    def test_mono_pcm24_round_trip(self):
        source = torch.tensor([0.0, 0.3, -0.3], dtype=torch.float32)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mono.wav"
            runner._write_pcm24(path, source)
            restored = runner.load_audio(path, preserve_channels=True)
            self.assertEqual(tuple(restored.shape), (1, 3))
            np.testing.assert_allclose(restored[0].numpy(), source.numpy(), atol=2e-7)

    def test_float_wav_uses_codec_fallback(self):
        source = np.array([[0.1], [-0.2], [0.3]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "float.wav"
            sf.write(path, source, 48_000, subtype="FLOAT")
            with patch.object(runner.torchaudio, "load",
                              return_value=(torch.from_numpy(source.T.copy()), 48_000)) as decoder:
                restored = runner.load_audio(path, preserve_channels=True)
            decoder.assert_called_once_with(str(path))
            np.testing.assert_allclose(restored.numpy(), source.T)


class ResumeTests(unittest.TestCase):
    def test_auto_window_requires_validated_cpu_and_gpu_models(self):
        short = runner.SHORT_CHUNK_SAMPLES
        full = runner.CHUNK_SAMPLES
        self.assertEqual(runner._choose_chunk_samples(short - 1, "auto", False, True), short)
        self.assertEqual(runner._choose_chunk_samples(short + 1, "auto", False, True), full)
        self.assertEqual(runner._choose_chunk_samples(short - 1, "auto", True, True), full)
        self.assertEqual(runner._choose_chunk_samples(short - 1, "auto", True, True, True), short)
        self.assertEqual(runner._choose_chunk_samples(short + 1, "auto", True, True, True), full)
        self.assertEqual(runner._choose_chunk_samples(short - 1, "auto", False, False), full)
        with self.assertRaises(ValueError):
            runner._choose_chunk_samples(short - 1, "5.12", False, False)
        with self.assertRaises(ValueError):
            runner._choose_chunk_samples(short - 1, "5.12", True, True)
        self.assertEqual(runner._choose_chunk_samples(short - 1, "5.12", True, True, True), short)

    def test_fp32_auto_validates_short_gpu_model_for_multiple_windows(self):
        short = runner.SHORT_CHUNK_SAMPLES
        self.assertTrue(runner._needs_short_gpu_validation("auto", "fp32", short - 1))
        self.assertTrue(runner._needs_short_gpu_validation("auto", "fp32", short * 3))
        self.assertTrue(runner._needs_short_gpu_validation("5.12", "fp16", short * 3))
        self.assertFalse(runner._needs_short_gpu_validation("auto", "fp16", short * 3))
        self.assertFalse(runner._needs_short_gpu_validation("10.24", "fp32", short * 3))
        self.assertEqual(runner._choose_chunk_samples(short * 3, "5.12", True, True, True), short)

    def test_short_shape_is_applied_before_cpu_compile(self):
        class FakeModel:
            def __init__(self):
                self.shape = None

            def reshape(self, shape):
                self.shape = shape

        class FakeCore:
            def __init__(self):
                self.model = FakeModel()

            def read_model(self, _path):
                return self.model

            def compile_model(self, model, _device, _config):
                return model

        properties = types.SimpleNamespace(inference_num_threads=lambda: "threads",
                                           num_streams=lambda: "streams")
        with patch.object(runner.ov, "properties", properties, create=True):
            core = FakeCore()
            runner._compile(core, Path("conditioner.xml"), "CPU", 1,
                            frames=512, name="conditioner")
            self.assertEqual(core.model.shape, [1, 512, 256])
            core = FakeCore()
            runner._compile(core, Path("ddpm.xml"), "CPU", 1,
                            frames=512, name="ddpm")
            self.assertEqual(core.model.shape["x_noisy"], [1, 16, 64, 32])

    def test_gpu_compile_omits_cpu_stream_and_thread_properties(self):
        class FakeCore:
            def read_model(self, _path):
                return object()

            def compile_model(self, _model, device, config):
                self.device = device
                self.config = config
                return object()

        properties = types.SimpleNamespace(inference_num_threads=lambda: "threads",
                                           num_streams=lambda: "streams")
        with patch.object(runner.ov, "properties", properties, create=True):
            core = FakeCore()
            runner._compile(core, Path("conditioner.xml"), "GPU", 1,
                            name="conditioner")
            self.assertEqual(core.device, "GPU")
            self.assertEqual(core.config, {})

            core = FakeCore()
            runner._compile(core, Path("conditioner.xml"), "CPU", 1,
                            name="conditioner")
            self.assertEqual(core.config, {"streams": 1, "threads": 1})

    def test_skipped_encoder_preserves_sampler_random_state(self):
        shape = (1, 16, 128, 32)
        original = torch.Generator(device="cpu").manual_seed(42)
        # The old posterior path consumed this one normal draw. Its mean and
        # variance affected z, but never the subsequent sampler RNG state.
        torch.randn(shape, generator=original, dtype=torch.float32)
        optimized = runner._sampler_generator_after_encode(42, shape)
        self.assertTrue(torch.equal(original.get_state(), optimized.get_state()))
        self.assertTrue(torch.equal(
            torch.randn(shape, generator=original),
            torch.randn(shape, generator=optimized),
        ))

    def test_cpu_thread_budget_reserves_one_physical_core(self):
        self.assertEqual(ov_bridge._cap_cpu_threads(8, 1), 1)
        self.assertEqual(ov_bridge._cap_cpu_threads(8, 4), 3)
        self.assertEqual(ov_bridge._cap_cpu_threads(2, 8), 2)
        self.assertEqual(ov_bridge._cap_cpu_threads(3, None), 3)

    def test_directml_partial_failure_falls_back_to_missing_cpu_tiles(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "audacity4-native" / "build") as folder:
            work = Path(folder)
            settings = runner.HybridVocoderSettings(
                python=Path("cpu-python"), gpu_python=Path("gpu-python"),
                gpu_generator_source=Path("generator.py"),
                checkpoint=Path("checkpoint"), work_dir=work, threads=2,
                timeout_seconds=300, min_free_gib=4,
                min_running_free_gib=1.5, resume=False, tile_frames=128,
            )
            cpu_tiles = []
            gpu_commands = []

            class FakeWorker:
                def __init__(self, command, **_kwargs):
                    self.stdout = io.StringIO("stage=checkpoint-write-complete\n")
                    if "--backend" in command:
                        gpu_commands.append(command)
                        for index in (1, 2, 3):
                            np.savez_compressed(work / f"vocoder_tile_{index:03d}.npz",
                                                waveform=np.full((1, 1, 128 * 480), index,
                                                                 dtype=np.float32))
                        self.code = 1
                    else:
                        tile = Path(command[command.index("--output-npz") + 1])
                        index = int(tile.stem.rsplit("_", 1)[1])
                        cpu_tiles.append(index)
                        np.savez_compressed(tile, waveform=np.full((1, 1, 128 * 480), index,
                                                                     dtype=np.float32))
                        self.code = 0

                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return None

                def wait(self, timeout=None):
                    return self.code

                def poll(self):
                    return self.code

            with patch.object(runner.subprocess, "Popen", FakeWorker):
                waveform = runner._render_hybrid_vocoder(
                    np.zeros((1, 1024, 256), dtype=np.float32),
                    torch.zeros((1024, 256)), torch.zeros(runner.CHUNK_SAMPLES), settings)
            self.assertEqual(cpu_tiles, [0, 4, 5, 6, 7])
            self.assertEqual(tuple(waveform.shape), (1, 1, runner.CHUNK_SAMPLES))
            self.assertIn("--production-tile-output", gpu_commands[0])
            self.assertEqual(gpu_commands[0][gpu_commands[0].index("--threads") + 1], "1")
            self.assertEqual(gpu_commands[0][gpu_commands[0].index("--tile-starts") + 1], "0")

    def test_directml_success_uses_no_cpu_vocoder_tiles(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "audacity4-native" / "build") as folder:
            work = Path(folder)
            progress = []
            settings = runner.HybridVocoderSettings(
                python=Path("cpu-python"), gpu_python=Path("gpu-python"),
                gpu_generator_source=Path("generator.py"),
                checkpoint=Path("checkpoint"), work_dir=work, threads=2,
                timeout_seconds=300, min_free_gib=4,
                min_running_free_gib=1.5, resume=False, tile_frames=128,
                progress=lambda fraction, *_args, **_kwargs: progress.append(fraction),
            )
            commands = []

            class FakeWorker:
                def __init__(self, command, **_kwargs):
                    commands.append(command)
                    if "--backend" not in command:
                        raise AssertionError("CPU worker must not start when all GPU tiles are valid")
                    self.stdout = io.StringIO("stage=gpu-all-tiles-complete\n")
                    self.next_tile = 0

                def wait(self, timeout=None):
                    return 0

                def poll(self):
                    if self.next_tile < 8:
                        index = self.next_tile
                        np.savez_compressed(work / f"vocoder_tile_{index:03d}.npz",
                                            waveform=np.full((1, 1, 128 * 480), index,
                                                             dtype=np.float32))
                        self.next_tile += 1
                        return None
                    return 0

            with patch.object(runner.subprocess, "Popen", FakeWorker), \
                    patch.object(runner.time, "sleep", return_value=None):
                waveform = runner._render_hybrid_vocoder(
                    np.zeros((1, 1024, 256), dtype=np.float32),
                    torch.zeros((1024, 256)), torch.zeros(runner.CHUNK_SAMPLES), settings)
            self.assertEqual(len(commands), 1)
            self.assertEqual(tuple(waveform.shape), (1, 1, runner.CHUNK_SAMPLES))
            self.assertEqual(len(progress), 16)
            self.assertAlmostEqual(progress[7], 0.98)

    def test_opt_in_cpu_gpu_vocoder_reserves_independent_tiles(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "audacity4-native" / "build") as folder:
            work = Path(folder)
            settings = runner.HybridVocoderSettings(
                python=Path("cpu-python"), gpu_python=Path("gpu-python"),
                gpu_generator_source=Path("generator.py"), checkpoint=Path("checkpoint"),
                work_dir=work, threads=1, timeout_seconds=300, min_free_gib=4,
                min_running_free_gib=1.5, resume=False, tile_frames=128,
                parallel_cpu_gpu=True,
            )
            commands = []

            class FakeWorker:
                def __init__(self, command, **_kwargs):
                    commands.append(command)
                    self.stdout = io.StringIO("stage=tile-complete\n")
                    self.code = 0
                    if "--backend" in command:
                        starts = [int(value) for value in command[
                            command.index("--tile-starts") + 1:command.index("--tile-output-dir")]]
                        for start in starts:
                            index = start // 128
                            np.savez_compressed(work / f"vocoder_tile_{index:03d}.npz",
                                                waveform=np.full((1, 1, 128 * 480), index,
                                                                 dtype=np.float32))
                    else:
                        self.tile = Path(command[command.index("--output-npz") + 1])

                def __enter__(self):
                    np.savez_compressed(self.tile, waveform=np.zeros((1, 1, 128 * 480),
                                                                      dtype=np.float32))
                    return self

                def __exit__(self, *_args):
                    return None

                def wait(self, timeout=None):
                    return self.code

                def poll(self):
                    return self.code

            with patch.object(runner.subprocess, "Popen", FakeWorker), \
                    patch.object(runner, "_available_physical_gib", return_value=8.0):
                waveform = runner._render_hybrid_vocoder(
                    np.zeros((1, 1024, 256), dtype=np.float32),
                    torch.zeros((1024, 256)), torch.zeros(runner.CHUNK_SAMPLES), settings)
            gpu = next(command for command in commands if "--backend" in command)
            cpu = next(command for command in commands if "--backend" not in command)
            self.assertEqual(gpu[gpu.index("--tile-starts") + 1], "128")
            self.assertEqual(cpu[cpu.index("--tile-start") + 1], "0")
            self.assertEqual(tuple(waveform.shape), (1, 1, runner.CHUNK_SAMPLES))

    def test_directml_corrupt_tile_falls_back_to_cpu_only_for_that_tile(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "audacity4-native" / "build") as folder:
            work = Path(folder)
            settings = runner.HybridVocoderSettings(
                python=Path("cpu-python"), gpu_python=Path("gpu-python"),
                gpu_generator_source=Path("generator.py"),
                checkpoint=Path("checkpoint"), work_dir=work, threads=1,
                timeout_seconds=300, min_free_gib=4,
                min_running_free_gib=1.5, resume=False, tile_frames=128,
            )
            cpu_tiles = []

            class FakeWorker:
                def __init__(self, command, **_kwargs):
                    self.stdout = io.StringIO("")
                    if "--backend" in command:
                        for index in range(8):
                            shape = (1, 1, 1) if index == 2 else (1, 1, 128 * 480)
                            np.savez_compressed(work / f"vocoder_tile_{index:03d}.npz",
                                                waveform=np.full(shape, index, dtype=np.float32))
                    else:
                        tile = Path(command[command.index("--output-npz") + 1])
                        cpu_tiles.append(int(tile.stem.rsplit("_", 1)[1]))
                        np.savez_compressed(tile, waveform=np.full((1, 1, 128 * 480), 2,
                                                                     dtype=np.float32))

                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return None

                def wait(self, timeout=None):
                    return 0

                def poll(self):
                    return 0

            with patch.object(runner.subprocess, "Popen", FakeWorker):
                runner._render_hybrid_vocoder(
                    np.zeros((1, 1024, 256), dtype=np.float32),
                    torch.zeros((1024, 256)), torch.zeros(runner.CHUNK_SAMPLES), settings)
            self.assertEqual(cpu_tiles, [2])

    def test_directml_launch_failure_uses_cpu_for_all_tiles(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "audacity4-native" / "build") as folder:
            work = Path(folder)
            settings = runner.HybridVocoderSettings(
                python=Path("cpu-python"), gpu_python=Path("gpu-python"),
                gpu_generator_source=Path("generator.py"),
                checkpoint=Path("checkpoint"), work_dir=work, threads=1,
                timeout_seconds=300, min_free_gib=4,
                min_running_free_gib=1.5, resume=False, tile_frames=128,
            )
            cpu_tiles = []

            class FakeWorker:
                def __init__(self, command, **_kwargs):
                    if "--backend" in command:
                        raise OSError("DirectML unavailable")
                    tile = Path(command[command.index("--output-npz") + 1])
                    cpu_tiles.append(int(tile.stem.rsplit("_", 1)[1]))
                    np.savez_compressed(tile, waveform=np.zeros((1, 1, 128 * 480),
                                                                 dtype=np.float32))
                    self.stdout = io.StringIO("")

                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return None

                def wait(self, timeout=None):
                    return 0

                def poll(self):
                    return 0

            with patch.object(runner.subprocess, "Popen", FakeWorker):
                runner._render_hybrid_vocoder(
                    np.zeros((1, 1024, 256), dtype=np.float32),
                    torch.zeros((1024, 256)), torch.zeros(runner.CHUNK_SAMPLES), settings)
            self.assertEqual(cpu_tiles, list(range(8)))

    def test_bridge_dry_run_passes_opt_in_directml_paths(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "audacity4-native" / "build") as folder:
            root = Path(folder)
            for name in ("audiosr/basic/ddpm.xml", "ffmpeg.exe", "source.wav",
                         "openvino.exe", "cpu.exe", "gpu.exe", "checkpoint.bin",
                         "generator.py", "ddpm.onnx", "ddpm.onnx.data"):
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()
            config = {
                "model_root": str(root), "ffmpeg_bin": str(root),
                "super_resolution": {
                    "enabled": True, "backend": "pytorch", "device": "CPU",
                    "openvino_python": str(root / "openvino.exe"),
                    "pytorch_python": str(root / "cpu.exe"),
                    "pytorch_checkpoint": str(root / "checkpoint.bin"),
                    "vocoder_tile_frames": 128, "vocoder_directml_primary": True,
                    "ddpm_directml_experimental": True,
                    "ddpm_directml_python": str(root / "gpu.exe"),
                    "ddpm_directml_model_dir": str(root),
                    "gpu_overlap_experimental": True,
                    "gpu_mel_helper_experimental": True,
                    "directml_python": str(root / "gpu.exe"),
                    "directml_generator_source": str(root / "generator.py"),
                },
            }
            output = io.StringIO()
            with patch.object(ov_bridge, "_python_status", return_value={"runnable": True}), \
                    patch.object(ov_bridge, "_physical_core_count", return_value=4), \
                    contextlib.redirect_stdout(output):
                result = ov_bridge.super_resolve(config, root / "source.wav",
                                                 root / "output.wav", False, True,
                                                 threads_override=6)
            self.assertEqual(result, 0)
            command = json.loads(output.getvalue())["command"]
            self.assertEqual(command[command.index("--vocoder-gpu-python") + 1],
                             str(root / "gpu.exe"))
            self.assertEqual(command[command.index("--vocoder-gpu-generator-source") + 1],
                             str(root / "generator.py"))
            self.assertIn("--experimental-gpu-overlap", command)
            self.assertIn("--experimental-gpu-mel-helper", command)
            self.assertEqual(command[command.index("--threads") + 1], "3")
            self.assertEqual(json.loads(output.getvalue())["cpu_thread_budget"],
                             {"requested": 6, "physical_cores": 4, "selected": 3})

    def test_bridge_missing_directml_runtime_keeps_cpu_fallback(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "audacity4-native" / "build") as folder:
            root = Path(folder)
            for name in ("audiosr/basic/ddpm.xml", "ffmpeg.exe", "source.wav",
                         "openvino.exe", "cpu.exe", "checkpoint.bin"):
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()
            config = {
                "model_root": str(root), "ffmpeg_bin": str(root),
                "super_resolution": {
                    "enabled": True, "backend": "pytorch", "device": "CPU",
                    "openvino_python": str(root / "openvino.exe"),
                    "pytorch_python": str(root / "cpu.exe"),
                    "pytorch_checkpoint": str(root / "checkpoint.bin"),
                    "vocoder_tile_frames": 128, "vocoder_directml_primary": True,
                    "directml_python": str(root / "missing-gpu.exe"),
                    "directml_generator_source": str(root / "missing-generator.py"),
                },
            }
            output = io.StringIO()
            with patch.object(ov_bridge, "_python_status", return_value={"runnable": True}), \
                    contextlib.redirect_stdout(output):
                result = ov_bridge.super_resolve(config, root / "source.wav",
                                                 root / "output.wav", False, True)
            self.assertEqual(result, 0)
            dry_run = json.loads(output.getvalue())
            self.assertEqual(dry_run["vocoder_gpu_fallback_reason"],
                             "missing-runtime-or-generator")
            command = dry_run["command"]
            self.assertNotIn("--vocoder-gpu-python", command)

    def test_vocoder_preflight_low_memory_is_recoverable(self):
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[1] / "audacity4-native" / "build"
        ) as folder:
            checkpoint = Path(folder) / "checkpoint.bin"
            checkpoint.touch()
            args = types.SimpleNamespace(checkpoint=checkpoint, inspect_only=True,
                                         work_dir=Path(folder), threads=1, min_free_gib=4)
            with patch.object(vocoder_probe, "_free_gib", return_value=3):
                self.assertEqual(vocoder_probe._supervise(args), 125)

    def test_vocoder_low_ram_waits_then_resumes_tile(self):
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parents[1] / "audacity4-native" / "build"
        ) as folder:
            progress = []
            settings = runner.HybridVocoderSettings(
                python=Path("unused"), checkpoint=Path("unused"), work_dir=Path(folder),
                threads=1, timeout_seconds=300, min_free_gib=4,
                min_running_free_gib=1.5, resume=False, tile_frames=128,
                progress=lambda *args, **kwargs: progress.append((args, kwargs)),
            )
            attempts = []

            class RecoveringWorker:
                def __init__(self, command, **_kwargs):
                    tile = Path(command[command.index("--output-npz") + 1])
                    attempts.append(float(command[command.index("--timeout-seconds") + 1]))
                    self.code = 125 if len(attempts) == 1 else 0
                    self.stdout = io.StringIO("stage=memory-stop\n" if self.code else "stage=complete\n")
                    if self.code == 0:
                        np.savez_compressed(tile, waveform=np.zeros((1, 1, 128 * 480), dtype=np.float32))

                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return None

                def wait(self):
                    return self.code

            with patch.object(runner.subprocess, "Popen", RecoveringWorker), \
                    patch.object(runner, "_available_physical_gib", side_effect=[3, 3, 6, 6]), \
                    patch.object(runner.time, "sleep", return_value=None):
                waveform = runner._render_hybrid_vocoder(
                    np.zeros((1, 1024, 256), dtype=np.float32),
                    torch.zeros((1024, 256)), torch.zeros(runner.CHUNK_SAMPLES), settings,
                )
            self.assertEqual(tuple(waveform.shape), (1, 1, runner.CHUNK_SAMPLES))
            self.assertEqual(attempts[:2], [900, 1800])
            self.assertTrue(any(value.get("memory_waiting") is True for _, value in progress))
            self.assertTrue(any(value.get("memory_waiting") is False for _, value in progress))
            self.assertEqual(sum(value.get("memory_wait_seconds", 0) for _, value in progress), 40)

    def test_vocoder_tile_timeouts_keep_doubling_until_success(self):
        self.assertEqual([runner._vocoder_timeout_for_attempt(300, True, i)
                          for i in range(5)], [900, 1800, 3600, 7200, 14400])
        self.assertEqual(runner._vocoder_timeout_for_attempt(300, False, 2), 300)
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "audacity4-native" / "build") as folder:
            work = Path(folder)
            settings = runner.HybridVocoderSettings(
                python=Path("unused"), checkpoint=Path("unused"), work_dir=work,
                threads=1, timeout_seconds=300, min_free_gib=4,
                min_running_free_gib=1.5, resume=False, tile_frames=128,
            )
            attempts = []

            class FakeWorker:
                def __init__(self, command, **_kwargs):
                    tile = Path(command[command.index("--output-npz") + 1])
                    timeout = float(command[command.index("--timeout-seconds") + 1])
                    attempts.append((tile.name, timeout))
                    self.code = 124 if len(attempts) <= 2 else 0
                    self.stdout = io.StringIO("stage=timeout\n" if self.code else "stage=complete\n")
                    if self.code == 0:
                        np.savez_compressed(tile, waveform=np.zeros((1, 1, 128 * 480), dtype=np.float32))

                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return None

                def wait(self):
                    return self.code

            with patch.object(runner.subprocess, "Popen", FakeWorker):
                waveform = runner._render_hybrid_vocoder(
                    np.zeros((1, 1024, 256), dtype=np.float32),
                    torch.zeros((1024, 256)), torch.zeros(runner.CHUNK_SAMPLES), settings,
                )
            self.assertEqual(tuple(waveform.shape), (1, 1, runner.CHUNK_SAMPLES))
            self.assertEqual(attempts[:3], [("vocoder_tile_000.npz", 900),
                                            ("vocoder_tile_000.npz", 1800),
                                            ("vocoder_tile_000.npz", 3600)])
            self.assertEqual(attempts[3], ("vocoder_tile_001.npz", 900))
            self.assertEqual(len(attempts), 10)

    def test_completed_hybrid_vocoder_skips_model_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stage = root / "chunk.after_ddim.npz"
            hybrid = root / "hybrid"
            hybrid.mkdir()
            np.savez(stage, samples=np.zeros((1, 16, 128, 32), dtype=np.float32),
                     lowpass_wave=np.zeros(runner.CHUNK_SAMPLES, dtype=np.float32),
                     lowpass_mel=np.zeros((1024, 256), dtype=np.float32))
            np.savez(hybrid / "vocoder.npz",
                     waveform=np.zeros((1, 1, runner.CHUNK_SAMPLES + 16), dtype=np.float32))
            settings = runner.HybridVocoderSettings(
                python=Path("unused"), checkpoint=Path("unused"), work_dir=hybrid,
                threads=2, timeout_seconds=1, min_free_gib=1,
                min_running_free_gib=1, resume=True,
            )
            with patch.object(runner, "_get_model", side_effect=AssertionError("model compiled")), \
                    patch.object(runner, "_postprocess_vocoder",
                                 side_effect=lambda generated, lowpass: generated):
                result = runner.enhance_chunk(
                    torch.zeros(16), {}, torch.zeros((256, 1025)), 1, 3.5, 42,
                    stage_checkpoint=stage, resume_stage=True, hybrid_vocoder=settings,
                )
            self.assertEqual(tuple(result.shape), (16,))

    def test_stereo_channels_overlap_and_resume_without_inference(self):
        # Exercise the actual runner orchestration, not just WAV encoding.
        # Identity inference makes channel swaps and crossfade seam errors visible.
        frames = runner.CHUNK_SAMPLES + 2_400
        left = torch.linspace(-0.3, 0.3, frames)
        right = torch.linspace(0.2, -0.2, frames)
        source = torch.stack((left, right))
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root = Path(folder)
            input_path, output_path = root / "input.wav", root / "output.wav"
            runner._write_pcm24(input_path, source)
            calls = []

            def identity_inference(segment, _models, _mel_basis, _steps,
                                   _guidance, seed, **kwargs):
                calls.append((seed, segment.numel(), kwargs["hybrid_vocoder"].work_dir.name))
                return segment.clone()

            argv = ["audio_sr_runner.py", str(input_path), str(output_path),
                    "--models", str(root), "--threads", "1", "--steps", "1",
                    "--vocoder-backend", "pytorch", "--vocoder-python", str(input_path),
                    "--vocoder-checkpoint", str(input_path), "--low-memory"]
            with patch.object(sys, "argv", argv), \
                    patch.object(runner, "load_mel_basis", return_value=torch.empty(0)), \
                    patch.object(runner, "compile_models", return_value={}), \
                    patch.object(runner, "enhance_chunk", side_effect=identity_inference):
                runner.main()

            self.assertEqual([seed for seed, _, _ in calls], [42, 43, 44, 45])
            self.assertEqual([name for _, _, name in calls], [
                "channel_00.chunk_00000.hybrid-vocoder",
                "channel_00.chunk_00001.hybrid-vocoder",
                "channel_01.chunk_00000.hybrid-vocoder",
                "channel_01.chunk_00001.hybrid-vocoder",
            ])
            restored = runner.load_audio(output_path, preserve_channels=True)
            self.assertEqual(tuple(restored.shape), tuple(source.shape))
            np.testing.assert_allclose(restored.numpy(), source.numpy(), atol=3e-7)

            with patch.object(sys, "argv", argv + ["--resume"]), \
                    patch.object(runner, "load_mel_basis", return_value=torch.empty(0)), \
                    patch.object(runner, "compile_models", return_value={}), \
                    patch.object(runner, "enhance_chunk", side_effect=AssertionError("recomputed")):
                runner.main()
            resumed = runner.load_audio(output_path, preserve_channels=True)
            np.testing.assert_allclose(resumed.numpy(), restored.numpy(), atol=1.3e-7)


class ConditioningTests(unittest.TestCase):
    def test_gpu_mel_helper_stops_for_job_after_worker_failure(self):
        class StoppedProcess:
            returncode = 125

            def poll(self):
                return self.returncode

        with tempfile.TemporaryDirectory() as folder:
            helper = runner.GPUMelHelper(
                runner.GPUPreload(StoppedProcess(), None, None), Path(folder))
            basis = torch.zeros((256, 1025), dtype=torch.float32)
            spec = torch.zeros((1025, 2), dtype=torch.float32)
            self.assertIsNone(helper.project(basis, spec))
            self.assertTrue(helper.disabled)
            self.assertIsNone(helper.project(basis, spec))

    def test_gpu_mel_helper_rejects_inaccurate_output_and_falls_back(self):
        class RunningProcess:
            def poll(self):
                return None

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "audacity4-native" / "build") as folder:
            root = Path(folder)
            runner._atomic_npz(root / "result_000000.npz",
                               mel=np.zeros((2, 256), dtype=np.float32))
            helper = runner.GPUMelHelper(
                runner.GPUPreload(RunningProcess(), None, None), root)
            basis = torch.zeros((256, 1025), dtype=torch.float32)
            spec = torch.zeros((1025, 2), dtype=torch.float32)
            with patch.object(runner, "_available_physical_gib", return_value=8.0), \
                    patch.object(runner, "_stop_vocoder_process_tree") as stop:
                self.assertIsNone(helper.project(basis, spec))
                stop.assert_called_once()
            self.assertTrue(helper.disabled)

    def test_resampling_rate_avoids_coprime_kernel(self):
        self.assertEqual(runner._conditioning_resample_rate(14_602), 30_000)
        self.assertEqual(runner._conditioning_resample_rate(1_000), 2_000)
        self.assertEqual(runner._conditioning_resample_rate(23_900), 48_000)


class DDIMProgressTests(unittest.TestCase):
    def test_directml_trial_fixture_is_resumable_but_rejects_changed_settings(self):
        cond = torch.full((1, 16, 128, 32), 0.1, dtype=torch.float32)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            stage = Path(folder) / "chunk.after_ddim.npz"
            settings = runner.ExperimentalDirectMLDDPM(
                python=Path("gpu-python"), model_dir=Path("model-dir"))

            class FakeWorker:
                returncode = 0

                def __init__(self, command, **_kwargs):
                    step_dir = Path(command[command.index("--step-dir") + 1])
                    step_dir.mkdir(parents=True, exist_ok=True)
                    np.save(step_dir / "step_002.npy",
                            np.zeros((1, 16, 128, 32), dtype=np.float32))
                    self.stdout = io.StringIO("stage=directml-ddim-step step=2/2\n")

                def poll(self):
                    return self.returncode

            def seeded():
                return torch.Generator(device="cpu").manual_seed(42)

            with patch.object(runner.subprocess, "Popen", side_effect=FakeWorker) as launch:
                first = runner._run_ddim_directml(cond, 2, 3.5, seeded(), stage, settings)
                second = runner._run_ddim_directml(cond, 2, 3.5, seeded(), stage, settings)
                self.assertEqual(launch.call_count, 2)
                self.assertTrue(torch.equal(first, second))
                with self.assertRaisesRegex(RuntimeError, "fixture differs"):
                    runner._run_ddim_directml(cond, 2, 4.0, seeded(), stage, settings)

    def test_interrupted_diffusion_resumes_exactly(self):
        cond = torch.full((1, 16, 128, 32), 0.1, dtype=torch.float32)

        def infer(_model, sample, _timestep, condition):
            return sample * 0.01 + condition * 0.02

        def seeded():
            return torch.Generator(device="cpu").manual_seed(42)

        for guidance in (1.0, 3.5):
            with self.subTest(guidance=guidance), \
                    tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
                progress = Path(folder) / "ddim.progress.npz"
                with patch.object(runner, "_infer_ddpm", side_effect=infer):
                    expected = runner._run_ddim(None, cond, 4, guidance, seeded())

                attempts = 0
                calls_per_step = 1 if guidance == 1.0 else 2

                def interrupt_after_two(*args):
                    nonlocal attempts
                    attempts += 1
                    if attempts == 2 * calls_per_step + 1:
                        raise KeyboardInterrupt("simulated interruption")
                    return infer(*args)

                with patch.object(runner, "_infer_ddpm", side_effect=interrupt_after_two):
                    with self.assertRaises(KeyboardInterrupt):
                        runner._run_ddim(None, cond, 4, guidance, seeded(),
                                         progress_checkpoint=progress)
                self.assertTrue(progress.is_file())
                with patch.object(runner, "_infer_ddpm", side_effect=infer) as resumed_infer:
                    actual = runner._run_ddim(None, cond, 4, guidance, seeded(),
                                              progress_checkpoint=progress, resume=True)
                self.assertEqual(resumed_infer.call_count, 2 * calls_per_step)
                self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
