"""CPU-only orchestration checks; never invokes a DirectML session."""

import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

import audio_sr_long_stage_reuse_trial as trial


class LongReuseTests(unittest.TestCase):
    def test_twelve_fixtures_four_vs_twelve(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "source"
            work.mkdir()
            for group in range(3):
                folder = work / f"stage-reuse-512-{group}"
                folder.mkdir()
                items = []
                for index in range(4):
                    fixture = folder / f"fixture-{index}.npz"
                    np.savez(fixture, value=np.array([group, index]))
                    items.append({"fixture": str(fixture)})
                (folder / "conditioner-batch.json").write_text(
                    json.dumps({"stage": "conditioner", "items": items}), encoding="utf-8")

            def fake_run(command, **_kwargs):
                manifest = Path(command[command.index("--batch-manifest") + 1])
                for item in json.loads(manifest.read_text(encoding="utf-8"))["items"]:
                    output = Path(item["output"])
                    output.parent.mkdir(parents=True)
                    with np.load(item["fixture"], allow_pickle=False) as fixture:
                        np.save(output, fixture["value"].astype(np.float32))
                return argparse.Namespace(returncode=0)

            args = argparse.Namespace(
                work_dir=work, output_dir=root / "trial", onnx_python=root / "python",
                conditioner_model=root / "model", ddpm_dir=root / "ddpm",
                max_windows=12, stages=["conditioner"], min_free_gib=4.0,
                timeout_seconds=60, allow_short_tail=False)
            with mock.patch.object(trial.subprocess, "run", side_effect=fake_run) as launch:
                report = trial.run(args)
            self.assertEqual(report["status"], "measured")
            self.assertEqual(launch.call_count, 4)
            comparisons = report["stages"]["conditioner"]["comparison"]
            self.assertEqual(len(comparisons), 12)
            self.assertTrue(all(row["exact"] for row in comparisons))


if __name__ == "__main__":
    unittest.main()
