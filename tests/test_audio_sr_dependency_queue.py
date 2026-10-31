import tempfile
import unittest
from pathlib import Path

from audio_sr_dependency_queue import DependencyQueue, Task


class DependencyQueueTests(unittest.TestCase):
    def test_dependencies_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            order = []

            def make(name, requires):
                checkpoint = root / name

                def action():
                    order.append(name)
                    checkpoint.write_text(name, encoding="utf-8")

                return Task(name, requires, "cpu", action, checkpoint,
                            lambda path: path.is_file() and path.read_text(encoding="utf-8") == name)

            tasks = [make("decode", ("diffusion",)), make("diffusion", ("input",)),
                     make("input", ())]
            queue = DependencyQueue(tasks, lambda: 8.0)
            self.assertEqual(queue.run(), {"input", "diffusion", "decode"})
            self.assertEqual(order, ["input", "diffusion", "decode"])
            queue.run()
            self.assertEqual(order, ["input", "diffusion", "decode"])

    def test_gpu_failure_uses_cpu_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "tile.npz"
            events = []

            def gpu():
                raise RuntimeError("driver unavailable")

            def cpu():
                checkpoint.write_bytes(b"valid")

            task = Task("tile", (), "gpu", gpu, checkpoint,
                        lambda path: path.is_file() and path.read_bytes() == b"valid",
                        cpu_fallback=cpu)
            queue = DependencyQueue([task], lambda: 8.0, report=events.append)
            self.assertEqual(queue.run(), {"tile"})
            self.assertEqual([event.state for event in events],
                             ["started", "cpu-fallback", "started", "completed"])

    def test_paging_admission_requires_commit_headroom(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "stage"
            events = []
            task = Task("stage", (), "cpu", lambda: checkpoint.write_bytes(b"ok"),
                        checkpoint, lambda path: path.is_file(), reserve_ram_gib=1.0)
            queue = DependencyQueue([task], lambda: 2.0,
                                    available_commit_gib=lambda: 10.0,
                                    allow_paging=True, report=events.append)
            self.assertEqual(queue.run(), {"stage"})
            self.assertIn("paging-admission", [event.state for event in events])


if __name__ == "__main__":
    unittest.main()
