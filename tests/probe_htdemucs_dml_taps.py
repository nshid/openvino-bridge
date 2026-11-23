"""Expose selected HTDemucs tensors for CPU/DirectML numerical comparison."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

local_deps = Path(__file__).resolve().parents[1] / "trial-output" / ".onnx-probe-deps"
if local_deps.is_dir():
    sys.path.insert(0, str(local_deps))

import onnx


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs="*", default=[])
    parser.add_argument("--names", nargs="*", default=[])
    args = parser.parse_args()
    if not args.indices and not args.names:
        parser.error("Provide --indices or --names")
    model = onnx.load(str(args.model), load_external_data=True)
    metadata = {value.name: value for value in
                list(model.graph.input) + list(model.graph.value_info) +
                list(model.graph.output)}
    existing = {value.name for value in model.graph.output}
    taps = []
    selected = []
    for index in args.indices:
        if not 0 <= index < len(model.graph.node):
            parser.error(f"Node index {index} outside graph")
        selected.append((index, model.graph.node[index].output[0]))
    produced = {name: (index, node) for index, node in enumerate(model.graph.node)
                for name in node.output if name}
    for name in args.names:
        if name not in produced:
            parser.error(f"No node produces {name}")
        selected.append((produced[name][0], name))
    for index, name in selected:
        node = model.graph.node[index]
        if name not in metadata:
            raise ValueError(f"No value metadata for node {index} output {name}")
        if name not in existing:
            model.graph.output.append(metadata[name])
            existing.add(name)
        taps.append({"index": index, "op_type": node.op_type,
                     "node": node.name, "output": name})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(args.output))
    onnx.checker.check_model(str(args.output))
    print(json.dumps(taps), flush=True)


if __name__ == "__main__":
    main()
