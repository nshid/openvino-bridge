"""Check graph dependencies and resource limits without loading AudioSR."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys
import threading
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "effects/audio_sr"))
from bounded_stage_graph import execute, plan


class GraphTests(unittest.TestCase):
    def test_cpu_prefetch_overlaps_gpu_but_gpu_stays_serial(self) -> None:
        active = defaultdict(int)
        events = []
        lock = threading.Lock()

        def run(group: int, stage: str) -> None:
            resource = "cpu" if stage in ("prepare", "mel", "finish") else "gpu"
            with lock:
                active[resource] += 1
                self.assertLessEqual(active[resource], 1)
                events.append(("start", group, stage))
            time.sleep(.005 if stage != "diffuse" else .04)
            with lock:
                events.append(("end", group, stage))
                active[resource] -= 1

        execute(plan(3), run)
        self.assertLess(events.index(("start", 1, "prepare")),
                        events.index(("end", 0, "diffuse")))
        self.assertLess(events.index(("end", 0, "finish")),
                        events.index(("start", 1, "condition")))
        self.assertLess(events.index(("end", 1, "condition")),
                        events.index(("start", 2, "prepare")))

    def test_failure_stops_future_groups(self) -> None:
        seen = []

        def run(group: int, stage: str) -> None:
            seen.append((group, stage))
            if group == 0 and stage == "diffuse":
                raise RuntimeError("worker failed")

        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            execute(plan(3), run)
        self.assertNotIn((1, "condition"), seen)
        self.assertNotIn((2, "prepare"), seen)


if __name__ == "__main__":
    unittest.main()
