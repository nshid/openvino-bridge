"""No model inference; verify host sleep requests follow the job lifetime."""

import io
from contextlib import contextmanager
import unittest
from unittest.mock import patch

import job_sleep_guard as guard
import ov_bridge


class FakeHolder:
    def __init__(self, response="POWER_ACQUIRED", exit_code=0):
        self.stdin = io.StringIO()
        self.stdout = io.StringIO(response + "\n")
        self.stderr = io.StringIO()
        self.returncode = exit_code
        self.killed = False

    def wait(self, timeout=None):
        self.returncode = 0
        return 0

    def kill(self):
        self.killed = True


class SleepGuardTests(unittest.TestCase):
    def test_disabled_does_not_start_holder(self):
        with patch.object(guard.subprocess, "Popen") as start:
            with guard.hold_job_awake("job-test", False, 12):
                pass
            start.assert_not_called()

    def test_wsl_holder_closes_on_success_and_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                holder = FakeHolder()
                with patch.object(guard, "_host_kind", return_value="wsl"), \
                     patch.object(guard.subprocess, "Popen", return_value=holder) as start, \
                     patch.object(guard, "_power_plan", return_value="Balanced"):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "worker failed"):
                            with guard.hold_job_awake("job-test", True, 12):
                                raise RuntimeError("worker failed")
                    else:
                        with guard.hold_job_awake("job-test", True, 12):
                            self.assertFalse(holder.stdin.closed)
                    self.assertTrue(holder.stdin.closed)
                    self.assertTrue(start.call_args.args[0][0].endswith("powershell.exe"))

    def test_failed_acquisition_stops_holder(self):
        holder = FakeHolder("POWER_ERROR")
        with patch.object(guard, "_host_kind", return_value="wsl"), \
             patch.object(guard.subprocess, "Popen", return_value=holder):
            with self.assertRaisesRegex(RuntimeError, "POWER_ERROR"):
                with guard.hold_job_awake("job-test", True, 12):
                    self.fail("job started without a power request")
        self.assertTrue(holder.stdin.closed)

    def test_wsl_holder_can_start_after_earlier_poll_intervals(self):
        holder = FakeHolder()
        with patch.object(guard, "_host_kind", return_value="wsl"), \
             patch.object(guard.subprocess, "Popen", return_value=holder), \
             patch.object(guard, "_power_plan", return_value="Balanced"), \
             patch.object(guard.queue.Queue, "get",
                          side_effect=[guard.queue.Empty, guard.queue.Empty,
                                       "POWER_ACQUIRED"]) as read, \
             patch.object(guard, "_log") as log:
            with guard.hold_job_awake("job-test", True, 12):
                self.assertFalse(holder.stdin.closed)
        self.assertEqual(read.call_count, 3)
        self.assertTrue(holder.stdin.closed)
        self.assertEqual(sum(call.args[0] == "startup_wait" for call in log.call_args_list), 2)

    def test_cli_passes_configured_limit_to_supervisor(self):
        calls = []

        @contextmanager
        def fake_guard(job_id, enabled, hours, outcome):
            calls.append((job_id, enabled, hours))
            yield

        argv = ["ov_bridge.py", "--config", "unused.json", "super-resolve",
                "--input", "input.wav", "--output", "job-1/output.wav"]
        config = {"super_resolution": {"prevent_sleep_during_job": True,
                                          "max_job_duration_hours": 3}}
        with patch.object(ov_bridge, "load_config", return_value=config), \
             patch.object(ov_bridge, "hold_job_awake", fake_guard), \
             patch.object(ov_bridge, "super_resolve", return_value=0) as run, \
             patch.object(ov_bridge.sys, "argv", argv):
            self.assertEqual(ov_bridge.main(), 0)
        self.assertEqual(calls, [("job-1", True, 3)])
        self.assertEqual(run.call_args.args[7], 3 * 3600)

    def test_cli_checkbox_can_disable_sleep_guard_for_one_job(self):
        selected = []

        @contextmanager
        def fake_guard(_job_id, enabled, _hours, _outcome):
            selected.append(enabled)
            yield

        argv = ["ov_bridge.py", "--config", "unused.json", "super-resolve",
                "--input", "input.wav", "--output", "job-2/output.wav",
                "--prevent-sleep-during-job", "off"]
        config = {"super_resolution": {"prevent_sleep_during_job": True,
                                          "max_job_duration_hours": 12}}
        with patch.object(ov_bridge, "load_config", return_value=config), \
             patch.object(ov_bridge, "hold_job_awake", fake_guard), \
             patch.object(ov_bridge, "super_resolve", return_value=0), \
             patch.object(ov_bridge.sys, "argv", argv):
            self.assertEqual(ov_bridge.main(), 0)
        self.assertEqual(selected, [False])


if __name__ == "__main__":
    unittest.main()
