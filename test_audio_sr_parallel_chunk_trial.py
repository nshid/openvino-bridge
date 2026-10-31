"""Static checks for full-chunk CPU/GPU tile scheduling; never invoke GPU."""

from argparse import Namespace
from pathlib import Path
import unittest

import audio_sr_parallel_chunk_trial as trial


class ParallelChunkTrialTests(unittest.TestCase):
    def test_assignment_covers_eight_distinct_tiles(self):
        self.assertEqual(trial.TILE_STARTS, (0, 128, 256, 384, 512, 640, 768, 896))
        self.assertEqual(trial.TILE_SAMPLES * 8, 491520)

    def test_commands_use_one_cpu_tile_and_seven_gpu_tiles(self):
        args = Namespace(cpu_python=Path("C:/cpu/python.exe"),
                         gpu_python=Path("C:/gpu/python.exe"),
                         checkpoint=Path("C:/model/pytorch_model.bin"),
                         generator_source=Path("C:/model/models.py"),
                         work_dir=Path("C:/source"), output_dir=Path("C:/trial"),
                         threads=1, timeout_seconds=600,
                         min_free_gib=4, min_running_free_gib=1.5)
        cpu = trial._command(args, "cpu")
        gpu = trial._command(args, "directml")
        self.assertEqual(cpu[0], str(args.cpu_python))
        self.assertEqual(gpu[0], str(args.gpu_python))
        self.assertEqual(cpu[cpu.index("--tile-starts") + 1:cpu.index("--tile-output-dir")],
                         ["0"])
        self.assertEqual(gpu[gpu.index("--tile-starts") + 1:gpu.index("--tile-output-dir")],
                         ["128", "256", "384", "512", "640", "768", "896"])
        self.assertNotIn("--generator-source", cpu)
        self.assertIn("--generator-source", gpu)


if __name__ == "__main__":
    unittest.main()
