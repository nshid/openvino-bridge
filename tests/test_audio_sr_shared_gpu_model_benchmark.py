from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import audio_sr_shared_gpu_model_benchmark as benchmark


class SharedModelBenchmarkTests(unittest.TestCase):
    def test_two_threads_use_one_worker_process_and_explicit_risk_flag(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(
                output_dir=root, work_dir=root / "source",
                gpu_python=root / "gpu-python.exe",
                checkpoint=root / "checkpoint.bin",
                generator_source=root / "models.py",
                adapter_index=0, timeout_seconds=30,
                benchmark_tiles=4,
                min_running_free_gib=3.5,
            )
            process = Mock(returncode=0)
            process.poll.return_value = 0
            handle = Mock()
            with (patch.object(benchmark, "_free_gib", return_value=9.0),
                  patch.object(benchmark, "_launch", return_value=(process, handle, 0.0)) as launch,
                  patch.object(benchmark, "_read_waveform", return_value=object()),
                  patch.object(benchmark, "_compare", return_value={"rmse": 0.0, "correlation": 1.0}),
                  patch.object(benchmark, "_stop_tree")):
                benchmark._phase(args, "shared_parallel", 2)
            command = launch.call_args.args[0]
            self.assertEqual(command.count("--checkpoint"), 1)
            self.assertEqual(command[command.index("--shared-model-threads") + 1], "2")
            self.assertIn("--confirm-shared-model-risk", command)
            self.assertNotIn("--production-tile-output", command)

    def test_one_thread_keeps_existing_worker_default(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(
                output_dir=root, work_dir=root / "source",
                gpu_python=root / "gpu-python.exe",
                checkpoint=root / "checkpoint.bin",
                generator_source=root / "models.py",
                adapter_index=0, timeout_seconds=30,
                benchmark_tiles=4,
                min_running_free_gib=3.5,
            )
            process = Mock(returncode=0)
            process.poll.return_value = 0
            with (patch.object(benchmark, "_free_gib", return_value=9.0),
                  patch.object(benchmark, "_launch", return_value=(process, Mock(), 0.0)) as launch,
                  patch.object(benchmark, "_read_waveform", return_value=object()),
                  patch.object(benchmark, "_compare", return_value={"rmse": 0.0, "correlation": 1.0}),
                  patch.object(benchmark, "_stop_tree")):
                benchmark._phase(args, "baseline_cold", 1)
            self.assertNotIn("--shared-model-threads", launch.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
