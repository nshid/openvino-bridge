"""Check DirectML startup order and the external session watchdog."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import types
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from effects.music_generation import musicgen_dml_decoder, musicgen_mono_worker
from ov_bridge import _run_monitored


def test_gpu_session_precedes_cpu_models():
    events = []

    def fake_session(*_args):
        events.append("dml-session")
        return object()

    def fake_core():
        events.append("cpu-models")
        raise RuntimeError("stop after startup ordering check")

    args = argparse.Namespace(channels=2, decode_only=None, prompt="warm piano",
                              tokens=50, top_k=250, guidance=3.0,
                              decoder_backend="directml", decoder_onnx=Path("unused.onnx"),
                              device_id=0, tokenizer_package_dir=None,
                              model_root=Path("unused"))
    with patch.object(musicgen_dml_decoder, "DirectMLDecoder", fake_session), \
            patch.object(musicgen_mono_worker.ov, "Core", fake_core), \
            patch.dict(sys.modules, {"openvino_tokenizers": types.ModuleType("openvino_tokenizers")}):
        try:
            musicgen_mono_worker.generate(args)
        except RuntimeError as error:
            assert str(error) == "stop after startup ordering check"
        else:
            raise AssertionError("CPU model boundary was not reached")
    assert events == ["dml-session", "cpu-models"], events


def test_session_watchdog():
    stuck = "import time; print('stage=dml-decoder-session-create', flush=True); time.sleep(10)"
    code = _run_monitored([sys.executable, "-c", stuck], timeout_seconds=5,
                          heartbeat_seconds=0.2, stall_seconds=5,
                          session_timeout_seconds=0.5)
    assert code == 124, code
    ready = ("print('stage=dml-decoder-session-create', flush=True); "
             "print('stage=dml-decoder-session-ready', flush=True)")
    code = _run_monitored([sys.executable, "-c", ready], timeout_seconds=5,
                          heartbeat_seconds=0.2, stall_seconds=5,
                          session_timeout_seconds=0.5)
    assert code == 0, code


if __name__ == "__main__":
    test_gpu_session_precedes_cpu_models()
    test_session_watchdog()
    print("DirectML startup ordering and session watchdog: OK")
