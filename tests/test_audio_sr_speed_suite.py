"""CPU-only checks for isolated cache and four-window scheduling."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from audio_sr_stage_cache_trial import CacheTrial
from audio_sr_vocoder_window_reuse_trial import _GpuForwardSampler, _record_allocation
from audio_sr_vocoder_group_size_trial import _phase as group_size_phase


class StageCacheTests(unittest.TestCase):
    def test_exact_key_hit_and_divergent_output(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            cache = CacheTrial(Path(directory) / "values", 1024 * 1024)
            x = {"input": np.asarray([1.0, 2.0], dtype=np.float32)}
            y = {"result": np.asarray([3.0], dtype=np.float32)}
            cache.record(0, "example", "window_0", "model-v1", x, y)
            cache.record(1, "example", "window_0", "model-v1", x, y)
            cache.record(1, "example", "window_0", "model-v1", x,
                         {"result": np.asarray([4.0], dtype=np.float32)})
            cache.record(1, "example", "window_0", "model-v1",
                         {"input": np.asarray([1.0, 3.0], dtype=np.float32)}, y)
            self.assertFalse(cache.records[0]["hit"])
            self.assertTrue(cache.records[1]["hit"])
            self.assertTrue(cache.records[1]["exact_output"])
            self.assertTrue(cache.records[2]["hit"])
            self.assertFalse(cache.records[2]["exact_output"])
            self.assertFalse(cache.records[3]["hit"])


class FourWindowScheduleTests(unittest.TestCase):
    def test_grouped_one_model_then_paired_control(self):
        source = Path(__file__).resolve().parents[1] / "experiments" / "audio_sr" / "audio_sr_grouped_gpu_pipeline_trial.py"
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in {"_grouped", "_paired"}]
        self.assertEqual(len(functions), 2)
        calls = []

        def vae(_args, label, indexes, output):
            calls.append(("vae", label, tuple(indexes)))
            return {"label": label}

        def vocoder(_args, label, indexes, _work_dirs, output):
            calls.append(("vocoder", label, tuple(indexes)))
            return {"label": label}

        namespace = {"_vae": vae, "_vocoder": vocoder,
                     "_prepare_handoff": lambda _args, indexes, _output, _phase: indexes,
                     "time": __import__("time")}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"),
             namespace)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            args = SimpleNamespace(output_dir=Path(directory), latent_inputs=[0, 1, 2, 3])
            namespace["_grouped"](args)
            namespace["_paired"](args)
        self.assertEqual(calls, [
            ("vae", "grouped_vae", (0, 1, 2, 3)),
            ("vocoder", "grouped_vocoder", (0, 1, 2, 3)),
            ("vae", "paired_vae_pair_0_1", (0, 1)),
            ("vocoder", "paired_vocoder_pair_0_1", (0, 1)),
            ("vae", "paired_vae_pair_2_3", (2, 3)),
            ("vocoder", "paired_vocoder_pair_2_3", (2, 3)),
        ])


class GpuAllocationDiagnosticTests(unittest.TestCase):
    def test_sampler_and_failure_trace_without_gpu(self):
        sample = {"local_process_usage_bytes": 200,
                  "local_budget_bytes": 1000,
                  "nonlocal_process_usage_bytes": 50}
        with patch("audio_sr_gpu_memory.query_video_memory", return_value=sample):
            sampler = _GpuForwardSampler(0, 50)
            sampler.start()
            time.sleep(0.07)
            result = sampler.finish()
        self.assertGreaterEqual(len(result["samples"]), 1)
        self.assertEqual(result["peak_local_usage_bytes"], 200)
        self.assertEqual(result["minimum_local_headroom_bytes"], 800)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            args = SimpleNamespace(output_dir=Path(directory))
            _record_allocation(args, {"status": "forward_failed", **result})
            trace = (Path(directory) / "gpu_allocation_trace.jsonl").read_text()
            self.assertIn('"status":"forward_failed"', trace)


class GroupSizeRetryTests(unittest.TestCase):
    def test_only_allocation_failure_gets_one_fresh_worker_retry(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            args = SimpleNamespace(output_dir=root, min_start_free_gib=5.0,
                                   retry_cooldown_seconds=10.0)
            report = {"phases": []}
            failed = {"passed": False, "gpu_allocation_error": True,
                      "wall_seconds": 40.0, "log": "first.log"}
            passed = {"passed": True, "gpu_allocation_error": False,
                      "wall_seconds": 100.0, "log": "second.log"}
            with patch("audio_sr_vocoder_group_size_trial._attempt",
                       side_effect=[failed, passed]) as attempt, patch(
                       "audio_sr_vocoder_group_size_trial.memory_snapshot",
                       return_value={"available_physical_gib": 7.0}), patch(
                       "audio_sr_vocoder_group_size_trial.query_video_memory",
                       return_value={"local_budget_bytes": 3 * 1024**3}), patch(
                       "audio_sr_vocoder_group_size_trial.time.sleep") as pause:
                phase = group_size_phase(args, report, root / "report.json",
                                         "group_a", [0, 1, 2, 3])
            self.assertEqual(attempt.call_count, 2)
            pause.assert_called_once_with(10.0)
            self.assertTrue(phase["passed"])
            self.assertEqual(phase["effective_seconds"], 150.0)
            self.assertEqual(phase["successful_worker_seconds"], 100.0)

    def test_other_failure_stops_without_retry(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            args = SimpleNamespace(output_dir=root, min_start_free_gib=5.0,
                                   retry_cooldown_seconds=10.0)
            report = {"phases": []}
            failed = {"passed": False, "gpu_allocation_error": False,
                      "wall_seconds": 40.0, "log": "first.log"}
            with patch("audio_sr_vocoder_group_size_trial._attempt",
                       return_value=failed) as attempt:
                with self.assertRaises(RuntimeError):
                    group_size_phase(args, report, root / "report.json",
                                     "group_a", [0, 1, 2, 3])
            self.assertEqual(attempt.call_count, 1)


if __name__ == "__main__":
    unittest.main()
