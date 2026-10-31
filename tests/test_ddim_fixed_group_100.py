"""CPU-only saved-fixture gate for the 100-step FP32 fixed-shape A/B."""

import json
from pathlib import Path
import tempfile
import sys
import types
import unittest

import numpy as np

sys.modules.setdefault("openvino", types.ModuleType("openvino"))
groupnorm_stub = types.ModuleType("patch_audiosr_groupnorm")
groupnorm_stub.replace_groupnorm = lambda model: model
sys.modules.setdefault("patch_audiosr_groupnorm", groupnorm_stub)

from audio_sr_ddim_fixed_group_trial import _sources, _generated_100_sources


class FixedGroup100Tests(unittest.TestCase):
    def test_requires_completed_100_step_stereo_fixtures(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "run.json").write_text(json.dumps({
                "ddpm_backend": "directml-fp32-experimental-v1",
                "steps": 100, "channels": 2,
            }), encoding="utf-8")
            group = root / "stage-reuse-512-four"
            for index in range(4):
                folder = group / f"channel_00_chunk_{index:05d}"
                (folder / "steps").mkdir(parents=True)
                np.savez(folder / "ddim_fixture.npz",
                         cond=np.zeros((1, 16, 64, 32), dtype=np.float32),
                         times=np.arange(100, dtype=np.int64))
                np.save(folder / "steps" / "step_100.npy",
                        np.zeros((1, 16, 64, 32), dtype=np.float32))
            self.assertEqual(len(_sources(root, "fp32", 100)), 4)
            with self.assertRaisesRegex(ValueError, "50-step"):
                _sources(root, "fp32", 50)

    def test_generates_100_step_fixture_from_saved_50_step_condition(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "trial-output") as temporary:
            root = Path(temporary)
            saved_job = root / "saved_job"
            saved_job.mkdir()
            (saved_job / "run.json").write_text(json.dumps({
                "ddpm_backend": "directml-fp32-experimental-v1",
                "steps": 50, "channels": 2, "seed": 42, "guidance": 3.5,
            }), encoding="utf-8")
            group = saved_job / "stage-reuse-512-four"
            for index in range(4):
                folder = group / f"channel_00_chunk_{index:05d}"
                (folder / "steps").mkdir(parents=True)
                np.savez(folder / "ddim_fixture.npz",
                         cond=np.full((1, 16, 64, 32), index, dtype=np.float32),
                         times=np.arange(50, dtype=np.int64))
                np.save(folder / "steps" / "step_050.npy",
                        np.zeros((1, 16, 64, 32), dtype=np.float32))
            output = root / "trial"
            output.mkdir()
            generated = _generated_100_sources(saved_job, output)
            self.assertEqual(len(generated), 4)
            for index, source in enumerate(generated):
                with np.load(source["fixture"], allow_pickle=False) as data:
                    self.assertEqual(len(data["times"]), 100)
                    self.assertEqual(data["noises"].shape, (100, 1, 16, 64, 32))
                    self.assertTrue(np.all(data["cond"] == index))


if __name__ == "__main__":
    unittest.main()
