"""CPU-only tests for grouped GPU checkpoint promotion and fallback."""

from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
import unittest

import numpy as np


def _load_runner_functions() -> dict:
    # The production runner imports OpenVINO at module load; extract these
    # pure orchestration functions so the tests need no model runtime or GPU.
    source = Path(__file__).resolve().parents[1] / "effects" / "audio_sr" / "audio_sr_runner.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    names = {"_atomic_npz", "_precompute_grouped_gpu_tail", "_short_tail_window",
             "_stage_reuse_prefix"}
    selected = [node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(selected) == len(names)
    namespace = {"Path": Path, "np": np, "os": os, "HOP": 480,
                 "time": SimpleNamespace(sleep=lambda _seconds: None),
                 "SHORT_CHUNK_SAMPLES": 512 * 480,
                 "TAIL_CHUNK_SAMPLES": 256 * 480,
                 "TAIL128_CHUNK_SAMPLES": 128 * 480,
                 "__file__": str(source),
                 "awake_seconds": time.monotonic,
                 }
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"), namespace)
    return namespace


class GroupedTailTests(unittest.TestCase):
    def test_short_tail_selects_128_only_when_remainder_fits(self):
        functions = _load_runner_functions()
        choose = functions["_short_tail_window"]
        samples = 512 * 480
        self.assertEqual(choose(samples, 1000, 1000 + 128 * 480, True, 128), 128 * 480)
        self.assertEqual(choose(samples, 1000, 1000 + 129 * 480, True, 128), 256 * 480)
        self.assertEqual(choose(samples, 1000, 1000 + 128 * 480, True, 256), 256 * 480)
        self.assertEqual(choose(samples, 1000, 1000 + 128 * 480, False, 128), samples)
        prefix = functions["_stage_reuse_prefix"]
        self.assertEqual(prefix(0, 2, 1, 128), "chunk_00002.tail128")
        self.assertEqual(prefix(0, 2, 1, 256), "chunk_00002.tail256")

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(
            prefix="audiosr-grouped-test-", dir=Path(__file__).parent)
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.namespace = _load_runner_functions()
        self.paths = set()
        for index in range(2):
            path = self.work / f"chunk_{index:05d}.after_ddim.npz"
            self.namespace["_atomic_npz"](
                path,
                samples=np.zeros((1, 16, 64, 32), dtype=np.float32),
                lowpass_mel=np.zeros((512, 256), dtype=np.float32),
                lowpass_wave=np.zeros((512 * 480,), dtype=np.float32),
            )
            self.paths.add(path)
        self.args = SimpleNamespace(
            resume=False,
            experimental_grouped_gpu_tail_windows=2,
            experimental_gpu_vae_python=Path("gpu-python"),
            vocoder_gpu_python=Path("gpu-python"),
            vocoder_python=Path("cpu-python"),
            vocoder_checkpoint=Path("weights"),
            vocoder_gpu_generator_source=Path("generator"),
        )

    def _fake_worker(self, command, **_kwargs):
        output = Path(command[command.index("--output-dir") + 1])
        sources = (command[command.index("--latent-inputs") + 1:command.index("--output-dir")]
                   if "--latent-inputs" in command else
                   command[command.index("--work-dirs") + 1:command.index("--output-dir")])
        if "audio_sr_vae_window_reuse_trial.py" in command[1]:
            for local in range(len(sources)):
                self.namespace["_atomic_npz"](
                    output / f"decoded_{local:02d}.npz",
                    decoded=np.full((1, 512, 256), local, dtype=np.float32))
        else:
            for local in range(len(sources)):
                for tile in range(4):
                    self.namespace["_atomic_npz"](
                        output / f"window_{local:02d}" / f"vocoder_tile_{tile:03d}.npz",
                        waveform=np.full((1, 1, 128 * 480), local * 4 + tile,
                                         dtype=np.float32))

    def _add_windows(self, count):
        for index in range(2, count):
            path = self.work / f"chunk_{index:05d}.after_ddim.npz"
            self.namespace["_atomic_npz"](
                path, samples=np.zeros((1, 16, 64, 32), dtype=np.float32),
                lowpass_mel=np.zeros((512, 256), dtype=np.float32),
                lowpass_wave=np.zeros((512 * 480,), dtype=np.float32))
            self.paths.add(path)

    def test_success_commits_validated_waveform_last(self):
        self.namespace["_run_stage_reuse_worker"] = self._fake_worker
        completed, seconds = self.namespace["_precompute_grouped_gpu_tail"](
            self.work, self.paths, self.args, 1, [0, 512 * 480 - 4800], 512 * 480)
        self.assertEqual(completed, self.paths)
        self.assertGreaterEqual(seconds, 0)
        for index in range(2):
            hybrid = self.work / f"chunk_{index:05d}.hybrid-vocoder"
            with np.load(hybrid / "vocoder.npz", allow_pickle=False) as saved:
                waveform = saved["waveform"]
            self.assertEqual(waveform.shape, (1, 1, 512 * 480))
            self.assertEqual(float(waveform[0, 0, -1]), index * 4 + 3)
            self.assertTrue((hybrid / "decoded.npz").is_file())
            self.assertTrue((hybrid / "prepared.npz").is_file())
            self.assertTrue((hybrid / "vocoder_tile_000.npz").is_file())

    def test_failed_vocoder_does_not_publish_checkpoints(self):
        def fail_vocoder(command, **kwargs):
            if "audio_sr_vocoder_window_reuse_trial.py" in command[1]:
                raise RuntimeError("simulated GPU worker failure")
            self._fake_worker(command, **kwargs)

        self.namespace["_run_stage_reuse_worker"] = fail_vocoder
        completed, _ = self.namespace["_precompute_grouped_gpu_tail"](
            self.work, self.paths, self.args, 1, [0, 512 * 480 - 4800], 512 * 480)
        self.assertFalse(completed)
        self.assertFalse((self.work / "chunk_00000.hybrid-vocoder" / "vocoder.npz").exists())

    def test_small_lowpass_length_drift_is_normalized(self):
        first = self.work / "chunk_00000.after_ddim.npz"
        self.namespace["_atomic_npz"](
            first,
            samples=np.zeros((1, 16, 64, 32), dtype=np.float32),
            lowpass_mel=np.zeros((512, 256), dtype=np.float32),
            lowpass_wave=np.zeros((512 * 480 - 3,), dtype=np.float32),
        )
        self.namespace["_run_stage_reuse_worker"] = self._fake_worker
        completed, _ = self.namespace["_precompute_grouped_gpu_tail"](
            self.work, self.paths, self.args, 1, [0, 512 * 480 - 4800], 512 * 480)
        self.assertEqual(completed, self.paths)
        with np.load(self.work / "chunk_00000.hybrid-vocoder" / "prepared.npz",
                     allow_pickle=False) as saved:
            self.assertEqual(saved["lowpass_wave"].shape, (512 * 480,))

    def test_invalid_tile_never_commits_waveform(self):
        def bad_tile(command, **kwargs):
            self._fake_worker(command, **kwargs)
            if "audio_sr_vocoder_window_reuse_trial.py" in command[1]:
                output = Path(command[command.index("--output-dir") + 1])
                self.namespace["_atomic_npz"](
                    output / "window_01" / "vocoder_tile_003.npz",
                    waveform=np.full((1, 1, 128 * 480), np.nan, dtype=np.float32))

        self.namespace["_run_stage_reuse_worker"] = bad_tile
        completed, _ = self.namespace["_precompute_grouped_gpu_tail"](
            self.work, self.paths, self.args, 1, [0, 512 * 480 - 4800], 512 * 480)
        self.assertFalse(completed)
        self.assertFalse((self.work / "chunk_00000.hybrid-vocoder" / "vocoder.npz").exists())

    def test_resume_does_not_relaunch_groups(self):
        self.args.resume = True
        self.namespace["_run_stage_reuse_worker"] = lambda *_a, **_k: self.fail("worker started")
        completed, seconds = self.namespace["_precompute_grouped_gpu_tail"](
            self.work, self.paths, self.args, 1, [0, 512 * 480 - 4800], 512 * 480)
        self.assertFalse(completed)
        self.assertEqual(seconds, 0)

    def test_four_window_allocation_retry_uses_fresh_worker(self):
        self.args.experimental_grouped_gpu_tail_windows = 4
        for index in (2, 3):
            path = self.work / f"chunk_{index:05d}.after_ddim.npz"
            self.namespace["_atomic_npz"](
                path, samples=np.zeros((1, 16, 64, 32), dtype=np.float32),
                lowpass_mel=np.zeros((512, 256), dtype=np.float32),
                lowpass_wave=np.zeros((512 * 480,), dtype=np.float32))
            self.paths.add(path)
        attempts = []

        def oom_once(command, **kwargs):
            if "audio_sr_vocoder_window_reuse_trial.py" in command[1]:
                attempts.append(Path(command[command.index("--output-dir") + 1]))
                if len(attempts) == 1:
                    raise RuntimeError("Could not allocate tensor with 17697792 bytes. "
                                       "There is not enough GPU video memory available!")
            self._fake_worker(command, **kwargs)

        self.namespace["_run_stage_reuse_worker"] = oom_once
        completed, _ = self.namespace["_precompute_grouped_gpu_tail"](
            self.work, self.paths, self.args, 1, list(range(4)), 512 * 480)
        self.assertEqual(completed, self.paths)
        self.assertEqual(len(attempts), 2)
        self.assertNotEqual(attempts[0], attempts[1])

    def test_four_window_failure_splits_into_pairs(self):
        self.args.experimental_grouped_gpu_tail_windows = 4
        for index in (2, 3):
            path = self.work / f"chunk_{index:05d}.after_ddim.npz"
            self.namespace["_atomic_npz"](
                path, samples=np.zeros((1, 16, 64, 32), dtype=np.float32),
                lowpass_mel=np.zeros((512, 256), dtype=np.float32),
                lowpass_wave=np.zeros((512 * 480,), dtype=np.float32))
            self.paths.add(path)
        attempted_sizes = []

        def fail_four(command, **kwargs):
            if "audio_sr_vocoder_window_reuse_trial.py" in command[1]:
                count = command.index("--output-dir") - command.index("--work-dirs") - 1
                attempted_sizes.append(count)
                if count == 4:
                    raise RuntimeError("Could not allocate tensor with 17697792 bytes")
            self._fake_worker(command, **kwargs)

        self.namespace["_run_stage_reuse_worker"] = fail_four
        completed, _ = self.namespace["_precompute_grouped_gpu_tail"](
            self.work, self.paths, self.args, 1, list(range(4)), 512 * 480)
        self.assertEqual(completed, self.paths)
        self.assertEqual(attempted_sizes, [4, 4, 2, 2])

    def test_twelve_window_allocation_splits_to_fresh_eight_and_four(self):
        self._add_windows(12)
        self.args.experimental_grouped_gpu_tail_windows = 12
        attempted_sizes = []

        def fail_twelve(command, **kwargs):
            if "audio_sr_vocoder_window_reuse_trial.py" in command[1]:
                count = command.index("--output-dir") - command.index("--work-dirs") - 1
                attempted_sizes.append(count)
                if count == 12:
                    self.assertFalse(list(self.work.glob(
                        "chunk_*.hybrid-vocoder/vocoder.npz")))
                    raise RuntimeError("Could not allocate tensor with 23596032 bytes")
            self._fake_worker(command, **kwargs)

        self.namespace["_run_stage_reuse_worker"] = fail_twelve
        completed, _ = self.namespace["_precompute_grouped_gpu_tail"](
            self.work, self.paths, self.args, 1, list(range(12)), 512 * 480)
        self.assertEqual(completed, self.paths)
        self.assertEqual(attempted_sizes, [12, 8, 4])
        self.assertEqual(len(list(self.work.glob("chunk_*.hybrid-vocoder/vocoder.npz"))), 12)

    def test_eight_window_allocation_splits_to_fresh_fours(self):
        self._add_windows(8)
        self.args.experimental_grouped_gpu_tail_windows = 8
        attempted_sizes = []

        def fail_eight(command, **kwargs):
            if "audio_sr_vocoder_window_reuse_trial.py" in command[1]:
                count = command.index("--output-dir") - command.index("--work-dirs") - 1
                attempted_sizes.append(count)
                if count == 8:
                    raise RuntimeError("GPU local budget guard: usage=3500000000 budget=3600000000")
            self._fake_worker(command, **kwargs)

        self.namespace["_run_stage_reuse_worker"] = fail_eight
        completed, _ = self.namespace["_precompute_grouped_gpu_tail"](
            self.work, self.paths, self.args, 1, list(range(8)), 512 * 480)
        self.assertEqual(completed, self.paths)
        self.assertEqual(attempted_sizes, [8, 4, 4])

    def test_twelve_window_nonallocation_failure_does_not_retry(self):
        self._add_windows(12)
        self.args.experimental_grouped_gpu_tail_windows = 12
        vocoder_calls = []

        def fail_invalid(command, **kwargs):
            if "audio_sr_vocoder_window_reuse_trial.py" in command[1]:
                vocoder_calls.append(command)
                raise ValueError("Invalid grouped output tensor")
            self._fake_worker(command, **kwargs)

        self.namespace["_run_stage_reuse_worker"] = fail_invalid
        completed, _ = self.namespace["_precompute_grouped_gpu_tail"](
            self.work, self.paths, self.args, 1, list(range(12)), 512 * 480)
        self.assertFalse(completed)
        self.assertEqual(len(vocoder_calls), 1)
        self.assertFalse(list(self.work.glob("chunk_*.hybrid-vocoder/vocoder.npz")))


if __name__ == "__main__":
    unittest.main()
