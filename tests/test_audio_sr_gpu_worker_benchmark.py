"""CPU-only tests for the isolated GPU-worker benchmark controller."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import audio_sr_gpu_worker_benchmark as benchmark


class GpuWorkerBenchmarkTests(unittest.TestCase):
    def test_requires_explicit_confirmations_before_any_file_checks(self):
        args = SimpleNamespace(confirm_job_stopped=False, confirm_gpu_risk=False)
        with self.assertRaisesRegex(ValueError, "confirmation flags"):
            benchmark._validate(args)

    def test_worker_command_keeps_one_cpu_host_thread(self):
        args = SimpleNamespace(gpu_python=Path("gpu-python"),
                               checkpoint=Path("checkpoint"),
                               generator_source=Path("models.py"),
                               work_dir=Path("source"), timeout_seconds=180,
                               min_running_free_gib=3.5, adapter_index=None)
        command = benchmark._command(args, (128, 384), Path("output"))
        self.assertEqual(command[command.index("--threads") + 1], "1")
        starts = command.index("--tile-starts")
        self.assertEqual(command[starts + 1:starts + 3], ["128", "384"])
        self.assertEqual(command[starts + 3], "--tile-output-dir")

    def test_explicit_adapter_is_forwarded_to_worker(self):
        args = SimpleNamespace(gpu_python=Path("gpu-python"),
                               checkpoint=Path("checkpoint"),
                               generator_source=Path("models.py"),
                               work_dir=Path("source"), timeout_seconds=180,
                               min_running_free_gib=3.5, adapter_index=1)
        command = benchmark._command(args, (128,), Path("output"))
        self.assertEqual(command[-2:], ["--directml-device-index", "1"])

    def test_uses_fastest_single_worker_phase_for_decision(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output_dir=Path(directory) / "trial",
                                   work_dir=Path(directory) / "source",
                                   adapter_index=None, min_running_free_gib=3.5)
            times = {"baseline_cold": 90.0, "parallel": 65.0,
                     "baseline_warm": 70.0}

            def phase(_args, workers, label):
                self.assertEqual(workers, 2 if label == "parallel" else 1)
                return {"wall_seconds": times[label],
                        "initial_free_ram_gib": 10.0,
                        "minimum_free_ram_gib": 9.0}

            with patch.object(benchmark, "_validate"), patch.object(
                    benchmark, "_phase", side_effect=phase), patch.object(
                    benchmark, "_free_gib", return_value=10.0):
                self.assertEqual(benchmark.run(args), 0)
            import json
            report = json.loads((args.output_dir / "report.json").read_text())
            self.assertAlmostEqual(report["speedup_2_vs_1"], 70 / 65, places=3)
            self.assertFalse(report["meaningful_vocoder_speedup"])

    def test_second_worker_is_skipped_when_measured_ram_draw_is_too_large(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output_dir=Path(directory) / "trial",
                                   work_dir=Path(directory) / "source",
                                   adapter_index=None, min_running_free_gib=3.5)

            def phase(_args, workers, label):
                self.assertEqual((workers, label), (1, "baseline_cold"))
                return {"wall_seconds": 154.3,
                        "initial_free_ram_gib": 8.57,
                        "minimum_free_ram_gib": 5.9}

            with patch.object(benchmark, "_validate"), patch.object(
                    benchmark, "_phase", side_effect=phase), patch.object(
                    benchmark, "_free_gib", return_value=8.45):
                self.assertEqual(benchmark.run(args), 0)
            import json
            report = json.loads((args.output_dir / "report.json").read_text())
            self.assertEqual(report["status"], "skipped_unsafe_two_workers")
            self.assertLess(report["two_worker_admission"]["projected_free_ram_gib"], 3.5)


if __name__ == "__main__":
    unittest.main()
