import json
from pathlib import Path
import tempfile
import unittest

from audio_sr_eta_history import MAX_JOBS, record_success


class EtaHistoryTest(unittest.TestCase):
    def test_rotates_and_records_metadata_only(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root = Path(folder)
            work = root / "work"
            work.mkdir()
            (work / "run.json").write_text(json.dumps({
                "samples": 493438, "sample_rate": 48000, "channels": 2,
                "chunk_samples": 245760, "overlap_samples": 4800,
                "steps": 50, "threads": 1,
                "ddpm_backend": "directml-fp32-experimental-v1",
                "grouped_gpu_tail_policy": "vae-vocoder-sequential-pairs-v1",
                "input": "private-input.wav", "seed": 42,
            }), encoding="utf-8")
            history = root / "history.json"
            for index in range(MAX_JOBS + 3):
                row = record_success(history, work, 659 + index, 4, 4)
            data = json.loads(history.read_text(encoding="utf-8"))
            self.assertEqual(len(data["jobs"]), MAX_JOBS)
            self.assertEqual(row["windows"], 6)
            self.assertEqual(row["precision"], "fp32")
            self.assertEqual(row["grouped_windows"], 4)
            self.assertFalse(row["degraded"])
            self.assertEqual(data["jobs"][0]["elapsed_seconds"], 662)
            self.assertNotIn("private-input.wav", history.read_text(encoding="utf-8"))
            (root / "process-1.log").write_bytes(b"stage=vocoder-cpu-fallback tile=1/4\n")
            self.assertTrue(record_success(history, work, 700, 4)["degraded"])

    def test_rejects_invalid_duration(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            with self.assertRaises(ValueError):
                record_success(Path(folder) / "history.json", Path(folder), 0)


if __name__ == "__main__":
    unittest.main()
