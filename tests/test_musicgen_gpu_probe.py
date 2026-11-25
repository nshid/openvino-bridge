"""Exercise DirectML adapter selection without opening a GPU session."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

from probe_musicgen_gpu import directml


class FakeSession:
    def __init__(self, folder: Path, device_id: int, node_provider: str = "DmlExecutionProvider") -> None:
        self.folder = folder
        self.device_id = device_id
        self.node_provider = node_provider

    def get_providers(self):
        return ["CPUExecutionProvider"] if self.device_id == 0 else [
            "DmlExecutionProvider", "CPUExecutionProvider"]

    def get_inputs(self):
        return [types.SimpleNamespace(name="hidden_states")]

    def run(self, _, inputs):
        return [inputs["hidden_states"]]

    def end_profiling(self):
        path = self.folder / f"profile-{self.device_id}.json"
        path.write_text(json.dumps([{
            "cat": "Node", "args": {"provider": self.node_provider}
        }]), encoding="utf-8")
        return str(path)


class MusicGenGpuProbeTest(unittest.TestCase):
    def test_rejects_cpu_fallback_then_accepts_real_dml_node(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            sample = np.array([[1.0, 2.0]], dtype=np.float32)
            np.savez(folder / "lm_reference.npz", sample=sample, expected=sample)
            selected = []

            def session_factory(_, sess_options, providers):
                device_id = providers[0][1]["device_id"]
                selected.append(device_id)
                return FakeSession(folder, device_id)

            fake_ort = types.SimpleNamespace(
                SessionOptions=lambda: types.SimpleNamespace(),
                ExecutionMode=types.SimpleNamespace(ORT_SEQUENTIAL=0),
                InferenceSession=session_factory,
            )
            output = io.StringIO()
            with patch.dict(sys.modules, {"onnxruntime": fake_ort}), \
                    contextlib.redirect_stdout(output):
                directml(folder, [0, 1])

            lines = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual(selected, [0, 1])
            self.assertEqual(lines[0]["stage"], "directml-adapter-rejected")
            self.assertEqual(lines[1]["stage"], "directml")
            self.assertEqual(lines[1]["device_id"], 1)
            self.assertEqual(lines[1]["node_providers"], {"DmlExecutionProvider": 1})

    def test_rejects_dml_session_with_cpu_only_nodes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            sample = np.array([[1.0]], dtype=np.float32)
            np.savez(folder / "lm_reference.npz", sample=sample, expected=sample)
            fake_ort = types.SimpleNamespace(
                SessionOptions=lambda: types.SimpleNamespace(),
                ExecutionMode=types.SimpleNamespace(ORT_SEQUENTIAL=0),
                InferenceSession=lambda *args, **kwargs: FakeSession(
                    folder, 1, node_provider="CPUExecutionProvider"),
            )
            with patch.dict(sys.modules, {"onnxruntime": fake_ort}), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "No candidate adapter"):
                    directml(folder, [1])


if __name__ == "__main__":
    unittest.main()
