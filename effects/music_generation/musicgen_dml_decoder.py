"""Experimental DirectML decoder adapter for bounded MusicGen generation trials.

The adapter keeps the existing CPU prompt, embedding, sampling and EnCodec
stages. A DirectML session handles only the fixed one-token decoder graph.
It intentionally refuses ONNX Runtime's automatic CPU provider fallback.
"""

from __future__ import annotations

import contextlib
import io
import re
import sys
import time
from pathlib import Path

import numpy as np


class _Tensor:
    def __init__(self, data: np.ndarray):
        self.data = data


class DirectMLDecoder:
    def __init__(self, model_path: Path, device_id: int = 0):
        import onnxruntime as ort

        if not model_path.is_file():
            raise FileNotFoundError(f"DirectML decoder ONNX model is missing: {model_path}")
        options = ort.SessionOptions()
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # The graph-fusion path caused a reproducible DXGI device reset when
        # creating this decoder session on the tested adapter.
        options.add_session_config_entry("ep.dml.disable_graph_fusion", "1")
        captured = io.StringIO()
        started = time.monotonic()
        print("stage=dml-decoder-session-create fusion=disabled", flush=True)
        try:
            with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
                session = ort.InferenceSession(
                    str(model_path), sess_options=options,
                    providers=[("DmlExecutionProvider", {"device_id": device_id})])
        except Exception as error:
            self._log_error("session-create", captured.getvalue() + str(error))
            raise
        message = captured.getvalue()
        if message:
            self._log_error("session-create", message)
        if "DmlExecutionProvider" not in session.get_providers():
            raise RuntimeError("DirectML decoder session fell back to CPU; refusing GPU result")
        session.disable_fallback()
        self.session = session
        self.inputs = {}
        for meta in session.get_inputs():
            if meta.type != "tensor(float)" or not all(isinstance(dim, int) and dim > 0
                                                       for dim in meta.shape):
                raise ValueError(f"Unexpected DirectML decoder input: {meta.name} {meta.type} {meta.shape}")
            self.inputs[meta.name] = _Tensor(np.zeros(meta.shape, dtype=np.float32))
        self.output_names = [meta.name for meta in session.get_outputs()]
        if len(self.inputs) != 99 or len(self.output_names) != 49:
            raise ValueError("Unexpected DirectML MusicGen decoder interface: "
                             f"{len(self.inputs)} inputs, {len(self.output_names)} outputs")
        self.outputs = {}
        print(f"stage=dml-decoder-session-ready seconds={time.monotonic() - started:.2f} "
              f"inputs={len(self.inputs)} outputs={len(self.output_names)}", flush=True)

    @staticmethod
    def _log_error(stage: str, message: str) -> None:
        codes = sorted({"0x" + value.lower().removeprefix("0x") for value in
                        re.findall(r"(?i)(?:0x)?(?:887a|8007|c026)[0-9a-f]{4}", message)})
        print(f"stage=dml-decoder-error at={stage} hresults={codes} detail={message[-1200:]!r}",
              file=sys.stderr, flush=True)

    def get_tensor(self, name: str) -> _Tensor:
        if name in self.inputs:
            return self.inputs[name]
        return self.outputs[name]

    def infer(self) -> None:
        try:
            values = self.session.run(self.output_names,
                                      {name: tensor.data for name, tensor in self.inputs.items()})
            if any(not np.isfinite(value).all() for value in values):
                raise RuntimeError("DirectML decoder returned nonfinite output")
        except Exception as error:
            self._log_error("token-infer", str(error))
            raise
        self.outputs = {name.removesuffix("/sink_port_0"): _Tensor(value)
                        for name, value in zip(self.output_names, values)}
