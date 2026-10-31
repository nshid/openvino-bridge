"""Tests for conservative AudioSR temp-job expiry; only synthetic jobs."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import job_expiry


class JobExpiryTests(unittest.TestCase):
    def test_only_old_idle_owned_jobs_are_removed(self):
        build = Path(__file__).resolve().parents[1] / "audacity4-native" / "build"
        with tempfile.TemporaryDirectory(dir=build) as temporary:
            root = Path(temporary) / "OpenVINOBridge"
            root.mkdir()
            now = time.time()
            old = now - 40 * 86400

            def job(name, *, output=False, unknown=False, recent_log=False):
                folder = root / name
                folder.mkdir()
                (folder / "input.wav").write_bytes(b"test")
                work = folder / "output.wav.audiosr-work"
                work.mkdir()
                (work / "run.json").write_text("{}", encoding="utf-8")
                log = folder / "process-123.log"
                log.write_text("progress", encoding="utf-8")
                if output:
                    (folder / "output.wav").write_bytes(b"done")
                if unknown:
                    (folder / "personal.txt").write_text("keep", encoding="utf-8")
                for path in work.iterdir():
                    os.utime(path, (old, old))
                os.utime(work, (old, old))
                for path in folder.iterdir():
                    if path.is_file():
                        os.utime(path, (old, old))
                os.utime(folder, (old, old))
                if recent_log:
                    os.utime(log, (now, now))
                return folder

            stale = job("job-1-1-1")
            active = job("job-2-2-2")
            completed = job("job-3-3-3", output=True)
            personal = job("job-4-4-4", unknown=True)
            recent = job("job-5-5-5", recent_log=True)
            kept = job("job-6-6-6")
            active_completed = job("job-7-7-7", output=True)
            with job_expiry.job_lock(active) as acquired, \
                    job_expiry.job_lock(active_completed) as completed_acquired:
                self.assertTrue(acquired)
                self.assertTrue(completed_acquired)
                removed = job_expiry.prune_expired_jobs(root, 30, keep=kept, now=now)
            self.assertCountEqual(removed, [stale, completed])
            self.assertFalse(stale.exists())
            self.assertFalse(completed.exists())
            for folder in (active, active_completed, personal, recent, kept):
                self.assertTrue(folder.exists(), folder.name)

    def test_only_expected_plugin_layout_enables_cleanup(self):
        build = Path(__file__).resolve().parents[1] / "audacity4-native" / "build"
        with tempfile.TemporaryDirectory(dir=build) as temporary:
            root = Path(temporary) / "OpenVINOBridge"
            folder = root / "job-1-2-3"
            folder.mkdir(parents=True)
            with patch.object(job_expiry.tempfile, "gettempdir", return_value=temporary):
                self.assertEqual(job_expiry.plugin_job_root(folder / "output.wav"), root)
                configured = Path(temporary) / "audacity4-jobs"
                custom_job = configured / "job-4-5-6"
                custom_job.mkdir(parents=True)
                self.assertEqual(job_expiry.plugin_job_root(
                    custom_job / "output.wav", str(configured)), configured)
                self.assertIsNone(job_expiry.plugin_job_root(
                    folder / "output.wav", str(configured)))
                self.assertIsNone(job_expiry.plugin_job_root(folder / "other.wav"))
                self.assertIsNone(job_expiry.plugin_job_root(root / "unrelated" / "output.wav"))


if __name__ == "__main__":
    unittest.main()
