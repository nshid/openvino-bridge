"""Bounded ONNX graph-prefix search for a DirectML session creation failure.

Each prefix includes every node before the cut and exposes tensors that the
remaining graph consumes. A child process tries session creation only. Prefix
results can depend on graph boundaries, so a failing interval is diagnostic,
not proof that its last node is defective.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

local_deps = Path(__file__).resolve().parents[1] / "trial-output" / ".onnx-probe-deps"
if local_deps.is_dir():
    sys.path.insert(0, str(local_deps))

import onnx

from diagnose_htdemucs_dml_session import bounded_child


def build_prefix(model: onnx.ModelProto, count: int, destination: Path) -> dict:
    nodes = model.graph.node
    if count < 1 or count > len(nodes):
        raise ValueError(f"Node count must be 1..{len(nodes)}")
    selected = list(nodes[:count])
    produced = {name for node in selected for name in node.output if name}
    later_inputs = {name for node in nodes[count:] for name in node.input if name}
    wanted = (produced & later_inputs) | (produced &
               {value.name for value in model.graph.output})
    # Every selected node on a path to the remaining graph is retained by a
    # frontier output, without creating hundreds of unnecessary graph outputs.
    metadata = {value.name: value for value in
                list(model.graph.input) + list(model.graph.value_info) +
                list(model.graph.output)}
    missing = wanted - metadata.keys()
    if missing:
        raise ValueError(f"Missing type metadata for {len(missing)} outputs: " +
                         repr(sorted(missing)[:8]))
    used = {name for node in selected for name in node.input if name}
    initializers = [value for value in model.graph.initializer if value.name in used]
    graph = onnx.helper.make_graph(selected, f"htdemucs-prefix-{count}",
                                    list(model.graph.input),
                                    [metadata[name] for name in sorted(wanted)],
                                    initializer=initializers,
                                    value_info=[metadata[name] for node in selected
                                                for name in node.output
                                                if name in metadata and name not in wanted])
    prefix = onnx.helper.make_model(graph, opset_imports=list(model.opset_import),
                                     producer_name="openvino-bridge-dml-diagnostic")
    prefix.ir_version = model.ir_version
    onnx.save_model(prefix, str(destination))
    onnx.checker.check_model(str(destination))
    return {"nodes": count, "frontier_outputs": len(wanted),
            "initializers": len(initializers), "bytes": destination.stat().st_size,
            "boundary_node": {"index": count - 1, "name": selected[-1].name,
                              "op_type": selected[-1].op_type}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--lower", type=int, default=1)
    parser.add_argument("--upper", type=int)
    parser.add_argument("--max-probes", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if not 1 <= args.max_probes <= 10 or not 5 <= args.timeout <= 180:
        parser.error("max-probes must be 1..10 and timeout 5..180 seconds")
    model = onnx.load(str(args.model), load_external_data=True)
    upper = args.upper or len(model.graph.node)
    lower = args.lower
    if not 1 <= lower < upper <= len(model.graph.node):
        parser.error(f"bounds must satisfy 1 <= lower < upper <= {len(model.graph.node)}")
    report = {"model": str(args.model), "node_count": len(model.graph.node),
              "initial_bounds": [lower, upper], "probes": []}
    temp_parent = Path(__file__).resolve().parents[1] / "trial-output"
    temp_parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dml-prefix-", dir=temp_parent) as folder:
        path = Path(folder) / "prefix.onnx"
        for _ in range(args.max_probes):
            if upper - lower <= 1:
                break
            cut = (lower + upper) // 2
            started = time.monotonic()
            try:
                info = build_prefix(model, cut, path)
                result = bounded_child("full", path, args.timeout)
                info.update(result)
                info["build_seconds"] = round(time.monotonic() - started -
                                                result["elapsed_seconds"], 2)
                if result.get("hresult_80070057"):
                    upper = cut
                    info["classification"] = "same_directml_error"
                elif result.get("exit_code") == 0:
                    lower = cut
                    info["classification"] = "session_created"
                else:
                    info["classification"] = "inconclusive"
                report["probes"].append(info)
                print(f"cut={cut} node={info['boundary_node']['op_type']} "
                      f"result={info['classification']} elapsed={result['elapsed_seconds']}s "
                      f"bounds={lower}..{upper}", flush=True)
                if info["classification"] == "inconclusive":
                    break
            except Exception as exc:
                report["probes"].append({"nodes": cut, "classification": "build_error",
                                         "error": f"{type(exc).__name__}: {exc}"})
                print(f"cut={cut} build_error={type(exc).__name__}: {exc}", flush=True)
                break
            finally:
                path.unlink(missing_ok=True)
    report["final_bounds"] = [lower, upper]
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"final_bounds={lower}..{upper} probes={len(report['probes'])}", flush=True)


if __name__ == "__main__":
    main()
