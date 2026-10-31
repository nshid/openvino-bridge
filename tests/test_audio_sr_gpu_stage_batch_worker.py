"""CPU-only orchestration checks for bounded sequential GPU model reuse."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import audio_sr_gpu_stage_batch_worker as batch_worker


class _Session:
    def __init__(self, profile: Path):
        self.profile = profile
        self.ended = 0

    def end_profiling(self):
        self.ended += 1
        self.profile.write_text(json.dumps([
            {"cat": "Node", "args": {"provider": "DmlExecutionProvider"}}
        ]), encoding="utf-8")
        return str(self.profile)

    def get_providers(self):
        return ["DmlExecutionProvider", "CPUExecutionProvider"]


class BatchWorkerTests(unittest.TestCase):
    def _exercise(self, stage: str, fast: bool = False, count: int = 3,
                  max_items: int = 4):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entries = [{"fixture": str(root / f"input-{i}.npz"),
                        "output": str(root / f"output-{i}.npy"),
                        "step_dir": str(root / f"steps-{i}")}
                       for i in range(count)]
            manifest = root / "batch.json"
            manifest.write_text(json.dumps({"stage": stage, "items": entries}),
                                encoding="utf-8")
            args = argparse.Namespace(stage=stage, batch_manifest=manifest,
                                      model=root / "model", precision="fp32",
                                      min_free_gib=4.0, allow_short_tail=False,
                                      confirm_gpu_risk=True, fast_unprofiled=fast,
                                      experimental_max_items=max_items)
            session = _Session(root / "profile.json")
            bundle = ((session, "DmlExecutionProvider", 0, None) if stage == "conditioner"
                      else (session, 1.0, "model-hash"))
            calls = []
            fake = types.ModuleType("audio_sr_directml_" +
                                    ("conditioner" if stage == "conditioner" else "ddim") +
                                    "_worker")
            fake._open_session = mock.Mock(return_value=bundle)
            if stage == "conditioner":
                fake.MODEL_SHA256 = "hash"
                fake._sha256 = mock.Mock(return_value="hash")

            def invoke(current, session_bundle=None, finish_profile=True, **kwargs):
                calls.append((current, session_bundle, finish_profile, kwargs))

            fake.run = invoke
            gpu_samples = [{"adapter_name": "RX550", "local_process_usage_bytes": 0},
                           {"adapter_name": "RX550", "local_process_usage_bytes": 128 * 1024**2},
                           {"adapter_name": "RX550", "local_process_usage_bytes": 128 * 1024**2}]
            with mock.patch.dict(sys.modules, {fake.__name__: fake}), \
                 mock.patch("audio_sr_hybrid_vocoder_probe._free_gib", return_value=8.0), \
                 mock.patch("audio_sr_gpu_memory.query_video_memory", side_effect=gpu_samples):
                batch_worker.run(args)
            self.assertEqual(fake._open_session.call_count, 1)
            self.assertEqual(fake._open_session.call_args.kwargs["profile_enabled"], not fast)
            self.assertEqual(len(calls), count)
            self.assertTrue(all(call[1] is bundle and call[2] is False
                                for call in calls))
            self.assertEqual(session.ended, 0 if fast else 1)
            if stage == "conditioner":
                self.assertTrue(all(call[3]["model_verified"] for call in calls))

    def test_conditioner_reuses_one_session(self):
        self._exercise("conditioner")

    def test_ddim_reuses_one_session(self):
        self._exercise("ddim")

    def test_fast_conditioner_skips_trace(self):
        self._exercise("conditioner", fast=True)

    def test_fast_ddim_skips_trace(self):
        self._exercise("ddim", fast=True)

    def test_isolated_twelve_window_option(self):
        self._exercise("conditioner", fast=True, count=12, max_items=12)

    def test_production_default_rejects_long_batch(self):
        with self.assertRaisesRegex(ValueError, "2-4 matching fixtures"):
            self._exercise("conditioner", count=12)


if __name__ == "__main__":
    unittest.main()
