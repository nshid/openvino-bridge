"""Check the Linux DML CLI dispatch without model inference."""

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import ov_bridge


class LinuxDmlRouteTests(unittest.TestCase):
    def test_basic_dry_run_selects_bounded_worker(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            root = Path(temporary)
            source = root / "input.wav"
            source.write_bytes(b"fixture")
            checkpoint = root / "basic.ckpt"
            checkpoint.write_bytes(b"fixture")
            ffmpeg = root / "ffmpeg"
            ffmpeg.write_bytes(b"fixture")
            config = {"model_root": str(root), "ffmpeg_bin": str(root),
                      "super_resolution": {"enabled": True,
                                           "backend": "upstream-pytorch", "device": "DML",
                                           "pytorch_python": str(root / "python"),
                                           "pytorch_checkpoint": str(checkpoint),
                                           "window_seconds": "10.24"}}
            captured = io.StringIO()
            with patch.object(ov_bridge, "os", SimpleNamespace(name="posix")), \
                 patch.object(ov_bridge, "_python_status", return_value={"runnable": True}), \
                 redirect_stdout(captured):
                code = ov_bridge.super_resolve(config, source, root / "output.wav",
                                               resume=False, dry_run=True)
            self.assertEqual(code, 0)
            command = json.loads(captured.getvalue())["command"]
            self.assertTrue(command[1].endswith("linux_dml_backend.py"))
            self.assertEqual(command[command.index("--window-seconds") + 1], "1.28")
            self.assertIn(str(checkpoint), command)
            self.assertEqual(command[command.index("--precision") + 1], "fp32")
            self.assertEqual(command[command.index("--vocoder-tiles-per-worker") + 1], "2")
            self.assertNotIn("--cross-channel-group", command)
            config["super_resolution"]["cross_channel_group_experimental"] = True
            captured = io.StringIO()
            with patch.object(ov_bridge, "os", SimpleNamespace(name="posix")), \
                 patch.object(ov_bridge, "_python_status", return_value={"runnable": True}), \
                 redirect_stdout(captured):
                code = ov_bridge.super_resolve(config, source, root / "grouped.wav",
                                               resume=False, dry_run=True)
            self.assertEqual(code, 0)
            self.assertIn("--cross-channel-group",
                          json.loads(captured.getvalue())["command"])
            captured = io.StringIO()
            with patch.object(ov_bridge, "os", SimpleNamespace(name="posix")), \
                 patch.object(ov_bridge, "_python_status", return_value={"runnable": True}), \
                 redirect_stdout(captured):
                code = ov_bridge.super_resolve(config, source, root / "fp16.wav",
                                               resume=False, dry_run=True,
                                               precision_override="fp16")
            self.assertEqual(code, 0)
            output = captured.getvalue()
            command = json.loads(output[output.index("{"):])["command"]
            self.assertEqual(command[command.index("--precision") + 1], "fp16")
            config["super_resolution"]["vocoder_tiles_per_worker"] = 1
            captured = io.StringIO()
            with patch.object(ov_bridge, "os", SimpleNamespace(name="posix")), \
                 patch.object(ov_bridge, "_python_status", return_value={"runnable": True}), \
                 redirect_stdout(captured):
                code = ov_bridge.super_resolve(config, source, root / "one-tile.wav",
                                               resume=False, dry_run=True)
            self.assertEqual(code, 0)
            command = json.loads(captured.getvalue())["command"]
            self.assertEqual(command[command.index("--vocoder-tiles-per-worker") + 1], "1")


if __name__ == "__main__":
    unittest.main()
