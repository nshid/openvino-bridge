"""Fast checks for WSL offload staging and path safety."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from wsl_windows_offload import _stage_dir, _windows_path


class OffloadStagingTests(unittest.TestCase):
    def test_success_removes_stage_and_failure_keeps_it(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with _stage_dir(root) as success:
                (success / ".completed").write_text("ok")
            self.assertFalse(success.exists())
            with _stage_dir(root) as failure:
                (failure / "process.log").write_text("worker failed")
            self.assertTrue((failure / "process.log").is_file())

    def test_network_paths_are_rejected(self):
        with patch("wsl_windows_offload.subprocess.run") as run:
            run.return_value.stdout = "\\\\wsl.localhost\\Ubuntu\\file\n"
            with self.assertRaises(ValueError):
                _windows_path(Path("/mnt/c/file"))


if __name__ == "__main__":
    unittest.main()
