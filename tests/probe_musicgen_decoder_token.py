"""Compare one INT8 MusicGen decoder token on OpenVINO CPU and DirectML.

The feed is regenerated from a fixed seed in each process. This is a bounded
diagnostic for the exported decoder, not an Audacity backend.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np


def hresults(message: str) -> list[str]:
    """Extract HRESULTs from ORT diagnostics, including its bare DXGI form."""
    matches = re.findall(r"(?i)(?:0x)?(?:887a|8007|c026)[0-9a-f]{4}", message)
    return sorted({"0x" + item.lower().removeprefix("0x") for item in matches})


HRESULT_MEANING = {
    "0x887a0007": "DXGI_ERROR_DEVICE_RESET",
    "0x80070057": "E_INVALIDARG",
    "0xc0262002": "invalid display adapter handle",
}


def error_details(message: str) -> list[dict[str, str]]:
    return [{"hresult": code, "meaning": HRESULT_MEANING.get(code, "unknown")}
            for code in hresults(message)]


def decoder_feed(model_path: Path) -> dict[str, np.ndarray]:
    # Loading session metadata here would allocate the full decoder. Inspect
    # only the small ONNX protobuf; tensor data stays in the external file.
    import onnx

    graph = onnx.load(str(model_path), load_external_data=False).graph
    rng = np.random.default_rng(20261125)
    feed = {}
    for item in graph.input:
        shape = tuple(dim.dim_value for dim in item.type.tensor_type.shape.dim)
        feed[item.name] = np.zeros(shape, dtype=np.float32)
    feed["input_hidden_states"][:] = (
        rng.standard_normal(feed["input_hidden_states"].shape).astype(np.float32) * 0.1)
    feed["encoder_attention_mask"].fill(-np.inf)
    feed["encoder_attention_mask"][:, :, :, :8] = 0
    feed["custom_attention_mask"].fill(-np.inf)
    feed["custom_attention_mask"][0, -1] = 0
    return feed


def cpu_reference(model_path: Path, output_path: Path, variant: str) -> None:
    import openvino as ov

    feed = decoder_feed(model_path)
    root = model_path.parent.parent / "musicgen-gpu-local-model" / variant
    xml = root / "musicgen_decoder_static_int8.xml"
    weights = root / "musicgen_decoder_combined_weights_int8.bin"
    core = ov.Core()
    model = core.read_model(str(xml), str(weights))
    print("stage=cpu-compile", flush=True)
    compiled = core.compile_model(model, "CPU")
    request = compiled.create_infer_request()
    print("stage=cpu-infer", flush=True)
    request.infer(feed)
    values = {}
    for item in compiled.outputs:
        name = item.get_any_name().replace("/sink_port_0", "")
        values[name] = np.asarray(request.get_tensor(item).data).copy()
    np.savez(output_path, **values)
    print(json.dumps({"stage": "cpu-reference-complete", "outputs": len(values),
                      "path": str(output_path)}), flush=True)


def directml(model_path: Path, reference_path: Path, device_id: int,
             repeat: int, report_path: Path, disable_metacommands: bool,
             disable_optimizations: bool, disable_dml_graph_fusion: bool) -> None:
    import onnxruntime as ort

    report = {"device_id": device_id, "repeat": repeat,
              "disable_metacommands": disable_metacommands,
              "disable_optimizations": disable_optimizations,
              "disable_dml_graph_fusion": disable_dml_graph_fusion,
              "onnxruntime": ort.__version__, "events": [], "status": "started"}
    stage = "prepare-feed"
    captured = io.StringIO()
    try:
        feed = decoder_feed(model_path)
        options = ort.SessionOptions()
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_profiling = True
        if disable_dml_graph_fusion:
            options.add_session_config_entry("ep.dml.disable_graph_fusion", "1")
        if disable_optimizations:
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.profile_file_prefix = str(reference_path.parent / "musicgen_decoder_dml_profile")
        stage = "session-create"
        print("stage=dml-session-create", flush=True)
        started = time.monotonic()
        # ORT may print an EP error, silently create a CPU session, and return.
        # Preserve that error before enforcing a strict GPU-only result.
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            session = ort.InferenceSession(
                str(model_path), sess_options=options,
                providers=[("DmlExecutionProvider", {
                    "device_id": device_id,
                    "disable_metacommands": "true" if disable_metacommands else "false"})])
        creation_text = captured.getvalue()
        if creation_text:
            print(creation_text, file=sys.stderr, flush=True)
        report["events"].append({"stage": stage, "seconds": round(time.monotonic() - started, 3),
                                 "providers": session.get_providers(),
                                 "hresults": hresults(creation_text),
                                 "errors": error_details(creation_text),
                                 "fallback_text": creation_text[-4000:]})
        if "DmlExecutionProvider" not in session.get_providers():
            raise RuntimeError("DirectML session creation fell back to CPU")
        session.disable_fallback()
        output_names = [item.name.replace("/sink_port_0", "")
                        for item in session.get_outputs()]
        outputs = None
        token_times = []
        for token in range(repeat):
            if token:
                stage = f"cache-update-{token}"
                for name, value in zip(output_names, outputs):
                    if name.startswith("new_key_value_"):
                        cache_name = "past_key_value_" + name[len("new_key_value_"):]
                        feed[cache_name][:, :, token - 1:token, :] = value
                    elif name == "last_hidden_state":
                        feed["input_hidden_states"][:] = value
                feed["custom_attention_mask"][0, token - 1] = 0
            stage = f"run-token-{token + 1}"
            print(f"stage={stage}", flush=True)
            started = time.monotonic()
            outputs = session.run(None, feed)
            elapsed = round(time.monotonic() - started, 3)
            token_times.append(elapsed)
            report["events"].append({"stage": stage, "seconds": elapsed})
            if token == 0:
                first_outputs = outputs
        stage = "profile"
        profile_path = session.end_profiling()
        with open(profile_path, encoding="utf-8") as stream:
            profile = json.load(stream)
        providers = Counter(event.get("args", {}).get("provider") for event in profile
                            if event.get("cat") == "Node")
        report["node_providers"] = dict(providers)
        if not providers.get("DmlExecutionProvider"):
            raise RuntimeError(f"No decoder node executed on DirectML: {providers}")
        stage = "compare-reference"
        with np.load(reference_path) as expected:
            comparisons = []
            for meta, actual in zip(session.get_outputs(), first_outputs):
                name = meta.name.replace("/sink_port_0", "")
                baseline = expected[name]
                delta = actual.astype(np.float64) - baseline.astype(np.float64)
                comparisons.append((name, float(np.sqrt(np.mean(delta * delta))),
                                    float(np.max(np.abs(delta)))))
        report.update({"status": "complete", "worst_rmse": max(item[1] for item in comparisons),
                       "worst_max_abs": max(item[2] for item in comparisons),
                       "outputs": len(outputs), "token_seconds": token_times})
        print(json.dumps({"stage": "dml-decoder-token-complete", **report}), flush=True)
    except Exception as error:
        report.update({"status": "failed", "failed_stage": stage,
                       "exception_type": type(error).__name__, "exception": str(error),
                       "traceback": traceback.format_exc(),
                       "hresults": hresults(captured.getvalue() + str(error)),
                       "errors": error_details(captured.getvalue() + str(error))})
        print(json.dumps({"stage": "dml-decoder-token-failed", "failed_stage": stage,
                          "hresults": report["hresults"], "error": str(error)}),
              file=sys.stderr, flush=True)
        raise
    finally:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu-reference", "directml"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--report", type=Path,
                        help="Structured DirectML stage/error report (defaults beside reference)")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--variant", choices=("mono", "stereo"), default="mono")
    parser.add_argument("--repeat", type=int, default=1,
                        help="Repeat bounded decoder tokens with CPU-side cache updates")
    parser.add_argument("--disable-metacommands", action="store_true",
                        help="Use DirectML portable kernels for this diagnostic")
    parser.add_argument("--disable-optimizations", action="store_true",
                        help="Disable generic ORT graph optimizations for this diagnostic")
    parser.add_argument("--disable-dml-graph-fusion", action="store_true",
                        help="Compile decoder operators separately in DirectML")
    parser.add_argument("--onnx-path", type=Path)
    parser.add_argument("--converter-path", type=Path)
    args = parser.parse_args()
    if not 1 <= args.repeat <= 10:
        parser.error("--repeat must be between 1 and 10")
    if args.converter_path:
        import sys
        sys.path.insert(0, str(args.converter_path))
    if args.onnx_path:
        import sys
        sys.path.insert(0, str(args.onnx_path))
    if args.mode == "cpu-reference":
        cpu_reference(args.model, args.reference, args.variant)
    else:
        directml(args.model, args.reference, args.device_id, args.repeat,
                 args.report or args.reference.with_name("decoder_dml_diagnostic.json"),
                 args.disable_metacommands, args.disable_optimizations,
                 args.disable_dml_graph_fusion)


if __name__ == "__main__":
    main()
