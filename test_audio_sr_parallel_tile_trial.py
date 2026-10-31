"""CPU-only checks for the isolated GPU trial's safety and command layout."""

from argparse import Namespace
from pathlib import Path
import unittest

import audio_sr_hybrid_vocoder_probe as vocoder
import audio_sr_directml_ops_probe as ops_probe
import audio_sr_parallel_tile_trial as trial


class ParallelTileTrialTests(unittest.TestCase):
    def test_containment_rejects_output_inside_source(self):
        source = Path("C:/AudioSR/production/chunk.hybrid-vocoder")
        output = source / "trial"
        self.assertTrue(trial._contained(output, source))
        self.assertFalse(trial._contained(source, output))

    def test_gpu_and_cpu_commands_use_distinct_interpreters_and_tiles(self):
        args = Namespace(cpu_python=Path("C:/cpu/python.exe"),
                         gpu_python=Path("C:/gpu/python.exe"),
                         checkpoint=Path("C:/model/pytorch_model.bin"),
                         generator_source=Path("C:/model/models.py"),
                         work_dir=Path("C:/input"), threads=1,
                         min_free_gib=4, min_running_free_gib=1.5)
        cpu = trial._command(args, "cpu", 0, 128, 64, Path("C:/out/cpu.npz"), 600)
        gpu = trial._command(args, "directml", 128, 128, 64,
                             Path("C:/out/gpu.npz"), 600)
        self.assertEqual(cpu[0], str(args.cpu_python))
        self.assertEqual(gpu[0], str(args.gpu_python))
        self.assertEqual(cpu[cpu.index("--tile-start") + 1], "0")
        self.assertEqual(gpu[gpu.index("--tile-start") + 1], "128")
        self.assertNotIn("--generator-source", cpu)
        self.assertIn("--generator-source", gpu)

    def test_waveform_comparison(self):
        import numpy as np

        reference = np.array([[[0.0, 0.5, -0.5]]], dtype=np.float32)
        measured = trial._compare(reference, reference)
        self.assertEqual(measured["rmse"], 0.0)
        self.assertEqual(measured["max_abs_difference"], 0.0)
        self.assertAlmostEqual(measured["correlation"], 1.0)

    def test_directml_context_uses_no_grad_without_inference_tensors(self):
        import torch

        with vocoder._inference_context(torch, "directml"):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(torch.is_inference_mode_enabled())
            self.assertFalse(torch.ones(1).is_inference())
        with vocoder._inference_context(torch, "cpu"):
            self.assertFalse(torch.is_grad_enabled())
            self.assertTrue(torch.is_inference_mode_enabled())

    def test_operator_cases_have_expected_small_shapes_on_cpu(self):
        import torch

        for name, expected in (("conv1d_tiny", (1, 32, 16)),
                               ("conv1d_dilated", (1, 16, 96)),
                               ("conv_transpose1d", (1, 8, 96)),
                               ("residual_pair", (1, 16, 96))):
            x, function, module = ops_probe._make_case(torch, name)
            with torch.no_grad():
                output = module(x) if module is not None else function(x)
            self.assertEqual(tuple(output.shape), expected, name)


if __name__ == "__main__":
    unittest.main()
