import tempfile
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "legacy" / "nyquist-queue"))
import queue_worker


class QueueWorkerTests(unittest.TestCase):
    def test_paths_and_marker(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            wav = folder / "job.wav"
            wav.write_bytes(b"RIFF" + b"\0" * 4 + b"WAVE" + b"\0" * 40)
            marker = folder / "job.wav.ready"
            marker.write_text("audiosr-queue-v1\n", encoding="ascii")
            self.assertEqual(queue_worker.queued_jobs(folder), [marker])
            source, output = queue_worker.job_paths(marker, folder / "out", 50)
            self.assertEqual(source, wav)
            self.assertEqual(output.name, "job.AudioSR-50step.wav")
            queue_worker.check_source(source, marker)

    def test_rejects_bad_marker(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            wav = folder / "job.wav"
            wav.write_bytes(b"RIFF" + b"\0" * 4 + b"WAVE" + b"\0" * 40)
            marker = folder / "job.wav.ready"
            marker.write_text("wrong", encoding="ascii")
            with self.assertRaises(ValueError):
                queue_worker.check_source(wav, marker)


if __name__ == "__main__":
    unittest.main()
