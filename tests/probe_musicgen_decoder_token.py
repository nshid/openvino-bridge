"""Compare one INT8 MusicGen decoder token on OpenVINO CPU and DirectML.

The feed is regenerated from a fixed seed in each process. This is a bounded
diagnostic for the exported decoder, not an Audacity backend.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np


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


def cpu_reference(model_path: Path, output_path: Path) -> None:
    import openvino as ov

    feed = decoder_feed(model_path)
    root = model_path.parent.parent / "musicgen-gpu-local-model" / "mono"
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
             repeat: int) -> None:
    import onnxruntime as ort

    feed = decoder_feed(model_path)
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_profiling = True
    options.profile_file_prefix = str(reference_path.parent / "musicgen_decoder_dml_profile")
    print("stage=dml-session-create", flush=True)
    session = ort.InferenceSession(str(model_path), sess_options=options,
                                   providers=[("DmlExecutionProvider", {"device_id": device_id}),
                                              "CPUExecutionProvider"])
    if "DmlExecutionProvider" not in session.get_providers():
        raise RuntimeError("DirectML provider did not initialize")
    print("stage=dml-infer", flush=True)
    started = time.monotonic()
    outputs = session.run(None, feed)
    first_outputs = outputs
    token_times = [time.monotonic() - started]
    output_names = [item.name.replace("/sink_port_0", "")
                    for item in session.get_outputs()]
    for token in range(1, repeat):
        for name, value in zip(output_names, outputs):
            if name.startswith("new_key_value_"):
                cache_name = "past_key_value_" + name[len("new_key_value_"):]
                feed[cache_name][:, :, token - 1:token, :] = value
            elif name == "last_hidden_state":
                feed["input_hidden_states"][:] = value
        feed["custom_attention_mask"][0, token - 1] = 0
        started = time.monotonic()
        outputs = session.run(None, feed)
        token_times.append(time.monotonic() - started)
    profile_path = session.end_profiling()
    with open(profile_path, encoding="utf-8") as stream:
        profile = json.load(stream)
    providers = Counter(event.get("args", {}).get("provider") for event in profile
                        if event.get("cat") == "Node")
    if not providers.get("DmlExecutionProvider"):
        raise RuntimeError(f"No decoder node executed on DirectML: {providers}")
    with np.load(reference_path) as expected:
        comparisons = []
        for meta, actual in zip(session.get_outputs(), first_outputs):
            name = meta.name.replace("/sink_port_0", "")
            baseline = expected[name]
            delta = actual.astype(np.float64) - baseline.astype(np.float64)
            comparisons.append((name, float(np.sqrt(np.mean(delta * delta))),
                                float(np.max(np.abs(delta)))))
    print(json.dumps({"stage": "dml-decoder-token-complete", "device_id": device_id,
                      "node_providers": dict(providers),
                      "worst_rmse": max(item[1] for item in comparisons),
                      "worst_max_abs": max(item[2] for item in comparisons),
                      "outputs": len(outputs), "repeat": repeat,
                      "token_seconds": [round(value, 3) for value in token_times]}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu-reference", "directml"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1,
                        help="Repeat bounded decoder tokens with CPU-side cache updates")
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
        cpu_reference(args.model, args.reference)
    else:
        directml(args.model, args.reference, args.device_id, args.repeat)


if __name__ == "__main__":
    main()
