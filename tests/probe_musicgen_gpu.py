"""Isolated MusicGen IR conversion and strict DirectML logits-stage probe.

Run ``export`` and ``reference`` with an OpenVINO Python environment, then
``directml`` with an ONNX Runtime DirectML environment. This does not modify
Audacity or the installed models.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def export(model_root: Path, output_dir: Path) -> None:
    import onnx
    from openvino2onnx import convert
    from openvino2onnx.domain import detect_domain, openvino_xml_to_onnx_graph

    xml = model_root / "mono" / "lm_heads.xml"
    weights = model_root / "mono" / "lm_heads.bin"
    detect_domain(xml)
    graph = openvino_xml_to_onnx_graph(xml, weights)
    graph = convert(graph, print_passes=False, target_opset=19)
    onnx.checker.check_model(graph)
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx.save_model(graph, str(output_dir / "lm_heads.onnx"))
    print(json.dumps({"stage": "export", "nodes": len(graph.graph.node)}), flush=True)


def export_decoder(model_root: Path, output_dir: Path, variant: str,
                   quantization: str, skip_optimization: bool,
                   max_tensor_bytes: int) -> None:
    """Convert the fixed-cache decoder to a standalone ONNX diagnostic asset."""
    import onnx
    from openvino2onnx import convert
    from openvino2onnx.domain import detect_domain, openvino_xml_to_onnx_graph

    suffix = "_int8" if quantization == "int8" else ""
    model_dir = model_root / variant
    xml = model_dir / f"musicgen_decoder_static{suffix}.xml"
    weights = model_dir / f"musicgen_decoder_combined_weights{suffix}.bin"
    if not xml.is_file() or not weights.is_file():
        raise FileNotFoundError(f"Missing {variant} {quantization} decoder assets")
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"musicgen_decoder_{variant}_{quantization}.onnx"
    print(json.dumps({"stage": "decoder-export-start", "variant": variant,
                      "quantization": quantization, "weights_bytes": weights.stat().st_size}), flush=True)
    detect_domain(xml)
    from openvino2onnx.domain.intel.openvino import xml_frontend
    from openvino2onnx.domain.intel.openvino.passes.op.constant import Const
    from openvino2onnx.domain.intel.openvino.passes.op.convert import Convert

    # The generic graph rewriter repeatedly searches the full 5,458-node
    # decoder for each of 1,834 constants and 795 casts. These two rewrites
    # replace a single node without changing edges, so batch them in place.
    def batched_conversion(expected_op_type):
        def apply(self, graph):
            count = 0
            for key in list(graph.nodes):
                node = graph.nodes[key]["pb"]
                if node.op_type == expected_op_type:
                    graph.nodes[key]["pb"] = self.replace(graph, node)
                    count += 1
            print(json.dumps({"stage": "decoder-batch-convert",
                              "op_type": expected_op_type, "nodes": count}), flush=True)
            return graph
        return apply

    original_const_call = Const.__call__
    original_convert_call = Convert.__call__
    Const.__call__ = batched_conversion("Const")
    Convert.__call__ = batched_conversion("Convert")

    original_ir_to_onnx = xml_frontend.ir_to_onnx
    start = time.monotonic()

    def timed_ir_to_onnx(*args, **kwargs):
        result = original_ir_to_onnx(*args, **kwargs)
        print(json.dumps({"stage": "decoder-ir-parsed",
                          "seconds": round(time.monotonic() - start, 2),
                          "nodes": len(result.graph.node)}), flush=True)
        return result

    xml_frontend.ir_to_onnx = timed_ir_to_onnx
    try:
        graph = openvino_xml_to_onnx_graph(xml, weights)
    finally:
        xml_frontend.ir_to_onnx = original_ir_to_onnx
        Const.__call__ = original_const_call
        Convert.__call__ = original_convert_call
    print(json.dumps({"stage": "decoder-graph-loaded", "nodes": len(graph.graph.node)}), flush=True)
    if not skip_optimization:
        graph = convert(graph, print_passes=False, target_opset=19)
    print(json.dumps({"stage": "decoder-graph-converted", "nodes": len(graph.graph.node),
                      "optimization_skipped": skip_optimization}), flush=True)
    # Constant tensor attributes stay inline in a protobuf. Move the simple
    # value constants into initializers so ONNX can store them as external data.
    remaining = []
    moved = 0
    for node in graph.graph.node:
        if (node.op_type == "Constant" and len(node.output) == 1
                and len(node.attribute) == 1 and node.attribute[0].name == "value"
                and node.attribute[0].HasField("t")):
            tensor = graph.graph.initializer.add()
            tensor.CopyFrom(node.attribute[0].t)
            tensor.name = node.output[0]
            moved += 1
        else:
            remaining.append(node)
    graph.graph.ClearField("node")
    graph.graph.node.extend(remaining)
    tensor_bytes = sum(len(t.raw_data) for t in graph.graph.initializer)
    tensor_bytes += sum(len(attr.t.raw_data) for node in graph.graph.node
                        for attr in node.attribute if attr.HasField("t"))
    print(json.dumps({"stage": "decoder-tensor-inventory", "tensor_bytes": tensor_bytes,
                      "constants_moved": moved, "nodes": len(graph.graph.node)}), flush=True)
    if tensor_bytes > max_tensor_bytes:
        raise RuntimeError(f"Decoder tensor payload {tensor_bytes} exceeds diagnostic "
                           f"limit {max_tensor_bytes}; no ONNX file was written")
    onnx.save_model(graph, str(destination), save_as_external_data=True,
                    all_tensors_to_one_file=True,
                    location=destination.name + ".data", size_threshold=1024)
    onnx.checker.check_model(str(destination))
    print(json.dumps({"stage": "decoder-export-complete", "variant": variant,
                      "quantization": quantization,
                      "nodes": len(graph.graph.node),
                      "inputs": len(graph.graph.input),
                      "outputs": len(graph.graph.output),
                      "onnx": str(destination)}), flush=True)


def reference(model_root: Path, output_dir: Path) -> None:
    import openvino as ov

    output_dir.mkdir(parents=True, exist_ok=True)
    sample = (np.random.default_rng(20261123).standard_normal((2, 251, 1024))
              .astype(np.float32) * 0.1)
    compiled = ov.Core().compile_model(str(model_root / "mono" / "lm_heads.xml"), "CPU")
    expected = np.asarray(compiled([sample])[compiled.output(0)]).copy()
    np.savez(output_dir / "lm_reference.npz", sample=sample, expected=expected)
    print(json.dumps({"stage": "reference", "shape": list(expected.shape),
                      "peak": float(np.max(np.abs(expected)))}), flush=True)


def directml(output_dir: Path, device_ids: list[int]) -> None:
    import onnxruntime as ort

    with np.load(output_dir / "lm_reference.npz") as saved:
        sample, expected = saved["sample"], saved["expected"]
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_profiling = True
    options.profile_file_prefix = str(output_dir / "lm_profile")
    failures = {}
    for device_id in device_ids:
        try:
            session = ort.InferenceSession(
                str(output_dir / "lm_heads.onnx"), sess_options=options,
                providers=[("DmlExecutionProvider", {"device_id": device_id}),
                           "CPUExecutionProvider"])
            if "DmlExecutionProvider" not in session.get_providers():
                raise RuntimeError("DirectML session creation failed; CPU fallback is not a GPU result")
            model_input = session.get_inputs()[0]
            actual = np.asarray(session.run(None, {model_input.name: sample})[0])
            events = json.loads(Path(session.end_profiling()).read_text(encoding="utf-8"))
            counts: dict[str, int] = {}
            for event in events:
                if event.get("cat") == "Node":
                    provider = event.get("args", {}).get("provider", "unknown")
                    counts[provider] = counts.get(provider, 0) + 1
            if not counts.get("DmlExecutionProvider"):
                raise RuntimeError(f"No nodes executed on DirectML: {counts}")
            if actual.shape != expected.shape or not np.isfinite(actual).all():
                raise RuntimeError("DirectML output has an unexpected shape or nonfinite values")
            delta = actual.astype(np.float64) - expected.astype(np.float64)
            result = {"stage": "directml", "device_id": device_id,
                      "node_providers": counts,
                      "rmse": float(np.sqrt(np.mean(delta ** 2))),
                      "max_abs_difference": float(np.max(np.abs(delta))),
                      "reference_peak": float(np.max(np.abs(expected))),
                      "directml_peak": float(np.max(np.abs(actual)))}
            print(json.dumps(result), flush=True)
            return
        except Exception as error:
            failures[device_id] = str(error)
            print(json.dumps({"stage": "directml-adapter-rejected", "device_id": device_id,
                              "error": str(error)}), flush=True)
    raise RuntimeError(f"No candidate adapter executed MusicGen logits on DirectML: {failures}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "export-decoder", "reference", "directml"))
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--converter-path", type=Path,
                        help="Optional isolated openvino2onnx installation")
    parser.add_argument("--onnx-path", type=Path,
                        help="Optional ONNX 1.18 installation for openvino2onnx 1.1")
    parser.add_argument("--device-id", type=int, action="append",
                        help="DXGI adapter index; repeat to try candidates in order")
    parser.add_argument("--variant", choices=("mono", "stereo"), default="mono")
    parser.add_argument("--quantization", choices=("fp16", "int8"), default="int8")
    parser.add_argument("--skip-optimization", action="store_true",
                        help="Diagnostic: save converted IR before generic ONNX passes")
    parser.add_argument("--max-tensor-bytes", type=int, default=800_000_000,
                        help="Abort decoder export before writing an oversized file")
    args = parser.parse_args()
    if args.converter_path:
        sys.path.insert(0, str(args.converter_path))
    if args.onnx_path:
        sys.path.insert(0, str(args.onnx_path))
    if args.mode != "directml" and not args.model_root:
        parser.error("--model-root is required for export and reference")
    if args.mode == "export":
        export(args.model_root, args.output_dir)
    elif args.mode == "export-decoder":
        export_decoder(args.model_root, args.output_dir, args.variant,
                       args.quantization, args.skip_optimization,
                       args.max_tensor_bytes)
    elif args.mode == "reference":
        reference(args.model_root, args.output_dir)
    else:
        directml(args.output_dir, args.device_id or [0])


if __name__ == "__main__":
    main()
