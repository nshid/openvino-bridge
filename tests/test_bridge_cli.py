"""Fast command-supervision checks; no OpenVINO model inference."""

import sys
import os
import io
from pathlib import Path
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import ov_bridge
from awake_clock import seconds as awake_seconds
from ov_bridge import _run_monitored, _run_with_recovery


class MonitorTests(unittest.TestCase):
    def test_awake_clock_advances_while_running(self):
        before = awake_seconds()
        time.sleep(0.05)
        self.assertGreater(awake_seconds(), before)

    def test_sleep_gap_does_not_exhaust_stall_or_chunk_deadline(self):
        script = ("import time; "
                  "print('channel=1/1 chunk=1/1 status=starting', flush=True); "
                  "[(time.sleep(0.12), print('DDIM step', flush=True)) for _ in range(5)]; "
                  "print('channel=1/1 chunk=1/1 status=checkpointed', flush=True)")
        started = time.monotonic()

        def simulated_wall_clock():
            now = time.monotonic()
            return now + (1500.0 if now - started > 0.2 else 0.0)

        output = io.StringIO()
        with patch.object(ov_bridge, "_wall_seconds", side_effect=simulated_wall_clock):
            with redirect_stdout(output):
                result = _run_monitored([sys.executable, "-c", script],
                                        heartbeat_seconds=0.05, stall_seconds=0.4,
                                        chunk_timeout_seconds=1.0)
        self.assertEqual(result, 0)
        self.assertIn("bridge=resume-detected suspended_seconds=1500", output.getvalue())

    def test_true_stall_relaunches_from_checkpoint_without_ending_effect(self):
        build = Path(__file__).resolve().parents[1] / "audacity4-native" / "build"
        with tempfile.TemporaryDirectory(dir=build) as directory:
            output = Path(directory) / "output.wav"
            manifest = output.with_name(output.name + ".audiosr-work") / "run.json"
            manifest.parent.mkdir()
            manifest.write_text("{}", encoding="utf-8")
            with patch.object(ov_bridge, "_run_monitored", side_effect=[125, 126, 0]) as monitored:
                with patch.object(ov_bridge.time, "sleep"):
                    result = _run_with_recovery(["python", "runner.py"], output, {}, None, 100)
            self.assertEqual(result, 0)
            self.assertEqual(monitored.call_count, 3)
            calls = monitored.call_args_list
            self.assertNotIn("--resume", calls[0].args[0])
            self.assertIn("--resume", calls[1].args[0])
            self.assertIn("--resume", calls[2].args[0])
            self.assertEqual([call.kwargs["stall_seconds"] for call in calls],
                             [900, 1800, 3600])
            self.assertEqual([call.kwargs["chunk_timeout_seconds"] for call in calls],
                             [100, 200, 400])

    def test_successful_child(self):
        result = _run_monitored([sys.executable, "-c", "print('ready')"],
                                timeout_seconds=10, heartbeat_seconds=1)
        self.assertEqual(result, 0)

    def test_timeout_stops_child(self):
        result = _run_monitored([sys.executable, "-c", "import time; time.sleep(10)"],
                                timeout_seconds=0.3, heartbeat_seconds=0.1)
        self.assertEqual(result, 124)

    def test_stall_stops_child_despite_heartbeats(self):
        result = _run_monitored([sys.executable, "-c", "import time; time.sleep(10)"],
                                timeout_seconds=10, heartbeat_seconds=0.1,
                                stall_seconds=0.3)
        self.assertEqual(result, 125)

    def test_child_output_resets_stall_clock(self):
        script = ("import time; "
                  "[(print('working', flush=True), time.sleep(0.5)) for _ in range(4)]")
        result = _run_monitored([sys.executable, "-c", script],
                                timeout_seconds=10, heartbeat_seconds=0.1,
                                stall_seconds=3)
        self.assertEqual(result, 0)

    def test_chunk_timeout_stops_busy_child_without_global_deadline(self):
        script = ("import time; print('channel=1/1 chunk=1/1 status=starting', flush=True); "
                  "[(print('DDIM step', flush=True), time.sleep(0.2)) for _ in range(20)]")
        result = _run_monitored([sys.executable, "-c", script],
                                heartbeat_seconds=0.1, stall_seconds=3,
                                chunk_timeout_seconds=0.6)
        self.assertEqual(result, 126)

    def test_vocoder_heartbeats_extend_chunk_deadline(self):
        script = ("import time; print('channel=1/1 chunk=1/1 status=starting', flush=True); "
                  "[(print('hybrid-vocoder heartbeat free_gib=6', flush=True), time.sleep(0.1)) "
                  "for _ in range(12)]; "
                  "print('channel=1/1 chunk=1/1 status=checkpointed', flush=True)")
        result = _run_monitored([sys.executable, "-c", script],
                                timeout_seconds=5, heartbeat_seconds=0.05,
                                stall_seconds=3, chunk_timeout_seconds=0.3)
        self.assertEqual(result, 0)

    def test_chunk_deadline_resets_after_checkpoint(self):
        script = ("import time; "
                  "print('channel=1/1 chunk=1/2 status=starting', flush=True); "
                  "time.sleep(0.6); "
                  "print('channel=1/1 chunk=1/2 status=checkpointed', flush=True); "
                  "print('channel=1/1 chunk=2/2 status=starting', flush=True); "
                  "time.sleep(0.6); "
                  "print('channel=1/1 chunk=2/2 status=checkpointed', flush=True)")
        result = _run_monitored([sys.executable, "-c", script],
                                heartbeat_seconds=0.1, stall_seconds=3,
                                chunk_timeout_seconds=1.1)
        self.assertEqual(result, 0)

    def test_upstream_completed_window_resets_chunk_deadline(self):
        script = ("import time; "
                  "print('channel=1/1 chunk=1/2 status=starting', flush=True); "
                  "time.sleep(0.2); "
                  "print('channel=1/1 chunk=1/2 status=completed', flush=True); "
                  "time.sleep(0.4); "
                  "print('channel=1/1 chunk=2/2 status=starting', flush=True); "
                  "time.sleep(0.2); "
                  "print('channel=1/1 chunk=2/2 status=completed', flush=True)")
        result = _run_monitored([sys.executable, "-c", script],
                                heartbeat_seconds=0.1, stall_seconds=2,
                                chunk_timeout_seconds=0.5)
        self.assertEqual(result, 0)

    def test_child_receives_environment(self):
        environment = os.environ.copy()
        environment["BRIDGE_TEST_MARKER"] = "present"
        result = _run_monitored(
            [sys.executable, "-c",
             "import os,sys; sys.exit(0 if os.environ.get('BRIDGE_TEST_MARKER') == 'present' else 7)"],
            timeout_seconds=10, environment=environment,
        )
        self.assertEqual(result, 0)


if __name__ == "__main__":
    unittest.main()
