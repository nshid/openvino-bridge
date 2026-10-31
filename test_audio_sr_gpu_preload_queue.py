"""CPU-only checks for measured GPU preload admission and queue ordering."""

import json
from pathlib import Path
import tempfile
import unittest

from audio_sr_gpu_preload_queue import GPUPreloadQueue, overlap_admission


class GPUPreloadQueueTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.profile_path = Path(self.scratch.name) / "profile.json"
        self.checkpoint_size = 6_000_000_000
        self.ready = {
            "checkpoint_size": self.checkpoint_size,
            "host_memory": {"available_physical_gib": 10.0,
                            "available_commit_gib": 20.0},
            "gpu_memory": {"scope": "process_budget_and_usage_not_global_free_vram",
                           "adapter_name": "Radeon RX550",
                           "local_budget_bytes": 8_000_000_000,
                           "local_process_usage_bytes": 1_000_000_000},
        }
        self.profile = {
            "schema": 1, "checkpoint_size": self.checkpoint_size,
            "after_tile": True, "adapter_name": "Radeon RX550",
            "local_budget_bytes": 8_000_000_000,
            "local_process_max_sampled_bytes": 2_000_000_000,
            "local_model_ready_bytes": 700_000_000,
            "host_ram_draw_gib": 1.0,
        }

    def test_missing_profile_defers_without_starting(self):
        queue = GPUPreloadQueue(self.profile_path, self.checkpoint_size)
        started = []
        queue.submit("vocoder", 20, lambda: started.append(True))
        self.assertIsNone(queue.try_start(self.ready))
        self.assertEqual(started, [])
        self.assertEqual(queue.last_reason, "no-valid-prior-vocoder-profile")

    def test_completed_profile_admits_priority_order(self):
        self.profile_path.write_text(json.dumps(self.profile), encoding="utf-8")
        queue = GPUPreloadQueue(self.profile_path, self.checkpoint_size)
        started = []
        queue.submit("low", 20, lambda: started.append("low") or "low")
        queue.submit("high", 10, lambda: started.append("high") or "high")
        self.assertEqual(queue.try_start(self.ready), "high")
        self.assertEqual(queue.try_start(self.ready), "low")
        self.assertEqual(started, ["high", "low"])

    def test_incomplete_or_mismatched_profile_defers(self):
        self.profile["after_tile"] = False
        self.assertFalse(overlap_admission(self.ready, self.profile,
                                           self.checkpoint_size)[0])
        self.profile["after_tile"] = True
        self.profile["adapter_name"] = "Other GPU"
        self.assertEqual(overlap_admission(self.ready, self.profile,
                                           self.checkpoint_size)[1], "adapter-mismatch")

    def test_old_profile_without_model_load_measurement_defers(self):
        del self.profile["local_model_ready_bytes"]
        self.assertEqual(overlap_admission(self.ready, self.profile,
                                           self.checkpoint_size)[1],
                         "missing-vocoder-model-ready-measurement")

    def test_rx550_model_load_can_overlap_but_tile_peak_cannot(self):
        self.ready["gpu_memory"].update(local_budget_bytes=3_601_555_047,
                                        local_process_usage_bytes=537_788_416)
        self.ready["host_memory"]["available_physical_gib"] = 7.2
        self.profile.update(local_budget_bytes=3_601_555_047,
                            local_model_ready_bytes=1_074_659_328,
                            local_process_max_sampled_bytes=3_288_924_160)
        self.assertEqual(overlap_admission(self.ready, self.profile,
                                           self.checkpoint_size),
                         (True, "measured-headroom"))

    def test_low_ram_and_gpu_budget_defer(self):
        self.ready["host_memory"]["available_physical_gib"] = 5.0
        self.assertEqual(overlap_admission(self.ready, self.profile,
                                           self.checkpoint_size)[1], "insufficient-system-ram")
        self.ready["host_memory"]["available_physical_gib"] = 10.0
        self.ready["gpu_memory"]["local_budget_bytes"] = 2_500_000_000
        self.assertEqual(overlap_admission(self.ready, self.profile,
                                           self.checkpoint_size)[1], "insufficient-gpu-budget")


if __name__ == "__main__":
    unittest.main()
