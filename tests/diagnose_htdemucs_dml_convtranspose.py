"""Isolate an HTDemucs ConvTranspose1D and test a 2D-equivalent graph.

This only creates bounded DirectML sessions. It does not run the large model.
Generated ONNX files are placed in an ignored trial-output folder.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

local_deps = Path(__file__).resolve().parents[1] / "trial-output" / ".onnx-probe-deps"
if local_deps.is_dir():
    sys.path.insert(0, str(local_deps))

import onnx
from onnx import TensorProto, helper, numpy_helper

from diagnose_htdemucs_dml_session import bounded_child


def build(model: onnx.ModelProto, node_index: int, as_2d: bool, path: Path,
          input_length: int | None = None) -> dict:
    node = model.graph.node[node_index]
    if node.op_type != "ConvTranspose" or len(node.input) != 3:
        raise ValueError(f"Node {node_index} is not a biased ConvTranspose")
    by_name = {item.name: item for item in model.graph.initializer}
    weights = numpy_helper.to_array(by_name[node.input[1]])
    bias = by_name[node.input[2]]
    if weights.ndim != 3:
        raise ValueError(f"Expected 1D weights, got {weights.shape}")
    source = next(item for item in model.graph.value_info if item.name == node.input[0])
    destination = next(item for item in model.graph.value_info if item.name == node.output[0])
    shape = lambda item: [dim.dim_value for dim in item.type.tensor_type.shape.dim]
    source_shape, output_shape = shape(source), shape(destination)
    if input_length is not None:
        if input_length < 1:
            raise ValueError("input_length must be positive")
        source_shape[-1] = input_length
        output_shape[-1] = (input_length - 1) * 4 + weights.shape[-1]
        source = helper.make_tensor_value_info(node.input[0], TensorProto.FLOAT,
                                               source_shape)
        destination = helper.make_tensor_value_info(node.output[0], TensorProto.FLOAT,
                                                    output_shape)
    if not as_2d:
        graph = helper.make_graph([node], "htdemucs-isolated-convtranspose1d",
                                  [source], [destination],
                                  initializer=[by_name[node.input[1]], bias])
    else:
        padded_weights = numpy_helper.from_array(weights[..., None].copy(),
                                                   name=node.input[1] + ".2d")
        source2d = node.input[0] + ".2d"
        output2d = node.output[0] + ".2d"
        conv = helper.make_node("ConvTranspose", [source2d, padded_weights.name,
                                                  node.input[2]], [output2d],
                                name=node.name + ".2d", group=1,
                                auto_pad="NOTSET", dilations=[1, 1],
                                strides=[4, 1], pads=[0, 0, 0, 0],
                                output_padding=[0, 0])
        # Axes are inputs in modern ONNX opsets.
        unsqueeze_axes = numpy_helper.from_array(__import__("numpy").array([3], dtype="int64"),
                                                  name="unsqueeze_axes")
        squeeze_axes = numpy_helper.from_array(__import__("numpy").array([3], dtype="int64"),
                                                name="squeeze_axes")
        graph = helper.make_graph([
            helper.make_node("Unsqueeze", [node.input[0], unsqueeze_axes.name],
                             [source2d], name="expand_1d_to_2d"),
            conv,
            helper.make_node("Squeeze", [output2d, squeeze_axes.name],
                             [node.output[0]], name="collapse_2d_to_1d")],
            "htdemucs-equivalent-convtranspose2d", [source], [destination],
            initializer=[padded_weights, bias, unsqueeze_axes, squeeze_axes],
            value_info=[helper.make_tensor_value_info(source2d, TensorProto.FLOAT,
                                                      source_shape + [1]),
                        helper.make_tensor_value_info(output2d, TensorProto.FLOAT,
                                                      output_shape + [1])])
    isolated = helper.make_model(graph, opset_imports=list(model.opset_import),
                                 producer_name="openvino-bridge-dml-diagnostic")
    isolated.ir_version = model.ir_version
    onnx.save_model(isolated, str(path))
    onnx.checker.check_model(str(path))
    return {"node_index": node_index, "node_name": node.name, "as_2d": as_2d,
            "input_shape": source_shape, "weight_shape": list(weights.shape),
            "output_shape": output_shape}


def rewrite_all(model: onnx.ModelProto, path: Path) -> list[int]:
    import numpy as np

    by_name = {item.name: item for item in model.graph.initializer}
    nodes = []
    rewritten = []
    axes_name = "dml_convtranspose_1d_to_2d_axes"
    if axes_name in by_name:
        raise ValueError(f"Initializer name collision: {axes_name}")
    for index, node in enumerate(model.graph.node):
        if node.op_type != "ConvTranspose" or len(by_name[node.input[1]].dims) != 3:
            nodes.append(node)
            continue
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
        if attrs != {"output_padding": [0], "group": 1, "auto_pad": b"NOTSET",
                     "dilations": [1], "strides": [4], "pads": [0, 0]}:
            raise ValueError(f"Unexpected ConvTranspose1D attributes at node {index}: {attrs}")
        expanded_name = node.input[0] + ".dml2d"
        output2d = node.output[0] + ".dml2d"
        weight_name = node.input[1] + ".dml2d"
        weight = numpy_helper.to_array(by_name[node.input[1]])[..., None].copy()
        model.graph.initializer.append(numpy_helper.from_array(weight, name=weight_name))
        nodes.extend([
            helper.make_node("Unsqueeze", [node.input[0], axes_name],
                             [expanded_name], name=node.name + ".expand"),
            helper.make_node("ConvTranspose", [expanded_name, weight_name, node.input[2]],
                             [output2d], name=node.name + ".dml2d", group=1,
                             auto_pad="NOTSET", dilations=[1, 1], strides=[4, 1],
                             pads=[0, 0, 0, 0], output_padding=[0, 0]),
            helper.make_node("Squeeze", [output2d, axes_name], [node.output[0]],
                             name=node.name + ".collapse"),
        ])
        rewritten.append(index)
    model.graph.initializer.append(
        numpy_helper.from_array(np.array([3], dtype=np.int64), name=axes_name))
    model.graph.ClearField("node")
    model.graph.node.extend(nodes)
    onnx.save_model(model, str(path))
    onnx.checker.check_model(str(path))
    return rewritten


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--node-index", type=int, default=997)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--rewrite-all", action="store_true")
    args = parser.parse_args()
    if not 5 <= args.timeout <= 180:
        parser.error("timeout must be 5..180 seconds")
    model = onnx.load(str(args.model), load_external_data=True)
    output_root = Path(__file__).resolve().parents[1] / "trial-output"
    if args.rewrite_all:
        path = output_root / "htdemucs_dml_convtranspose2d_full.onnx"
        indices = rewrite_all(model, path)
        result = {"rewritten_node_indices": indices, "model": str(path),
                  "session": bounded_child("full", path, args.timeout)}
        print(f"rewritten={indices} session_exit={result['session'].get('exit_code')} "
              f"hresult_80070057={result['session'].get('hresult_80070057')}", flush=True)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return
    results = []
    for as_2d in (False, True):
        variant = "equivalent2d" if as_2d else "original1d"
        path = output_root / f"htdemucs_node_{args.node_index}_{variant}.onnx"
        info = build(model, args.node_index, as_2d, path)
        info.update(bounded_child("full", path, args.timeout))
        results.append(info)
        print(f"variant={variant} exit={info.get('exit_code')} "
              f"hresult_80070057={info.get('hresult_80070057')} "
              f"seconds={info['elapsed_seconds']}", flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
