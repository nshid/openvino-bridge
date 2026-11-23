"""Bounded, read-only diagnosis of an ONNX Runtime DirectML session failure.

Run with a single Python environment containing onnxruntime-directml. The
optional ``onnx`` package enables inspection of the first 100 graph nodes.
No audio is processed, and the full-model test only creates a session.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

# Keep the experimental ONNX parser local to the workspace, without adding a
# second virtual environment's site-packages to the DirectML process.
local_deps = Path(__file__).resolve().parents[1] / "trial-output" / ".onnx-probe-deps"
if local_deps.is_dir():
    sys.path.insert(0, str(local_deps))


def inspect_model(path: Path, limit: int) -> dict:
    result = {"path": str(path), "exists": path.is_file()}
    if not path.is_file():
        return result
    result["bytes"] = path.stat().st_size
    try:
        import onnx
    except ImportError:
        result["graph_inspection"] = "skipped: install onnx in the probe environment"
        return result

    try:
        onnx.checker.check_model(str(path))
        result["onnx_checker"] = "passed"
    except Exception as exc:
        result["onnx_checker"] = f"{type(exc).__name__}: {exc}"

    try:
        model = onnx.load(str(path), load_external_data=False)
        graph = model.graph
        result["ir_version"] = model.ir_version
        result["opsets"] = [{"domain": item.domain, "version": item.version}
                            for item in model.opset_import]
        result["node_count"] = len(graph.node)
        result["graph_inputs"] = [item.name for item in graph.input]
        result["graph_outputs"] = [item.name for item in graph.output]
        available = {item.name for item in graph.input}
        available.update(item.name for item in graph.initializer)
        problems = []
        summary = []
        for index, node in enumerate(graph.node[:limit]):
            issues = []
            if not node.op_type:
                issues.append("missing op_type")
            for slot, name in enumerate(node.input):
                if name and name not in available:
                    issues.append(f"input[{slot}] references unavailable value {name!r}")
                # Empty ONNX input names represent optional inputs; they are not
                # Python nulls and cannot be assumed invalid.
            for attr in node.attribute:
                if not attr.name or attr.type == 0:
                    issues.append(f"invalid attribute name/type: {attr.name!r}/{attr.type}")
            summary.append({"index": index, "name": node.name, "op_type": node.op_type,
                            "inputs": list(node.input), "outputs": list(node.output),
                            "attributes": [attr.name for attr in node.attribute],
                            "issues": issues})
            if issues:
                problems.append({"index": index, "issues": issues})
            available.update(name for name in node.output if name)
        result["nodes_checked"] = len(summary)
        result["first_nodes"] = summary
        result["node_problems"] = problems
    except Exception as exc:
        result["graph_inspection"] = f"{type(exc).__name__}: {exc}"
    return result


def child(stage: str, model: Path) -> None:
    import onnxruntime as ort

    print(json.dumps({"stage": stage, "python": sys.executable,
                      "ort_version": ort.__version__,
                      "available_providers": ort.get_available_providers()}), flush=True)
    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("DmlExecutionProvider is unavailable in this environment")
    options = ort.SessionOptions()
    for label, value in (("enable_mem_pattern", False),
                         ("execution_mode", ort.ExecutionMode.ORT_SEQUENTIAL),
                         ("graph_optimization_level", ort.GraphOptimizationLevel.ORT_DISABLE_ALL)):
        if value is None:
            raise ValueError(f"Null session option: {label}")
        setattr(options, label, value)
        print(f"checked_option={label} value={value}", flush=True)
    options.log_severity_level = 0
    options.log_verbosity_level = 1
    if stage == "smoke":
        options.enable_profiling = True

    if stage == "smoke":
        try:
            import onnx
            from onnx import TensorProto, helper
        except ImportError as exc:
            raise RuntimeError("The smoke test needs the onnx Python package") from exc
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
        z = helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 4])
        graph = helper.make_graph([helper.make_node("Add", ["x", "y"], ["z"])],
                                  "dml-smoke", [x, y], [z])
        tiny = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)])
        tiny.ir_version = min(tiny.ir_version, 9)
        model_arg = tiny.SerializeToString()
    else:
        if not model.is_file() or model.stat().st_size == 0:
            raise ValueError(f"Model path is absent or empty: {model}")
        model_arg = str(model)
    if model_arg is None or not model_arg:
        raise ValueError("Null or empty model argument")
    providers = [("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    for provider in providers:
        if provider is None or not provider:
            raise ValueError("Null or empty provider")
    print(f"session_create_start stage={stage} providers={providers}", flush=True)
    try:
        session = ort.InferenceSession(model_arg, sess_options=options, providers=providers)
    except Exception as exc:
        print(f"session_create_failed stage={stage} type={type(exc).__name__} error={exc}",
              flush=True)
        raise
    print(f"session_create_ok stage={stage} providers={session.get_providers()}", flush=True)
    if stage == "smoke":
        import numpy as np
        a = np.ones((1, 4), dtype=np.float32)
        try:
            output = session.run(None, {"x": a, "y": a})[0]
            if not np.array_equal(output, a + a):
                raise RuntimeError("DirectML smoke output differs from expected result")
            print("smoke_output_ok", flush=True)
        finally:
            profile_path = Path(session.end_profiling())
            try:
                events = json.loads(profile_path.read_text(encoding="utf-8"))
                providers_used = sorted({event.get("args", {}).get("provider")
                                         for event in events if event.get("args", {}).get("provider")})
                print(f"smoke_execution_providers={providers_used}", flush=True)
            finally:
                profile_path.unlink(missing_ok=True)


def bounded_child(stage: str, model: Path, timeout: int) -> dict:
    command = [sys.executable, str(Path(__file__).resolve()), "--child", stage,
               "--model", str(model)]
    start = time.monotonic()
    try:
        run = subprocess.run(command, capture_output=True, text=True, errors="replace",
                             timeout=timeout, check=False)
        combined = run.stdout + "\n" + run.stderr
        return {"stage": stage, "exit_code": run.returncode,
                "elapsed_seconds": round(time.monotonic() - start, 2),
                "hresult_80070057": bool(re.search(r"\b80070057\b", combined, re.I)),
                "output_tail": combined[-16000:]}
    except subprocess.TimeoutExpired as exc:
        return {"stage": stage, "timeout_seconds": timeout,
                "elapsed_seconds": round(time.monotonic() - start, 2),
                "output_tail": str(exc.stdout or b"")[-4000:]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--first-nodes", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--child", choices=("smoke", "full"))
    args = parser.parse_args()
    if not 1 <= args.first_nodes <= 100 or not 5 <= args.timeout <= 180:
        parser.error("first-nodes must be 1..100 and timeout must be 5..180 seconds")
    if args.child:
        child(args.child, args.model)
        return
    report = {"model": inspect_model(args.model, args.first_nodes)}
    if report["model"]["exists"]:
        report["smoke"] = bounded_child("smoke", args.model, min(args.timeout, 30))
        report["full_session"] = bounded_child("full", args.model, args.timeout)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"model_exists": report["model"]["exists"],
                      "graph_inspection": report["model"].get("graph_inspection"),
                      "onnx_checker": report["model"].get("onnx_checker"),
                      "node_count": report["model"].get("node_count"),
                      "nodes_checked": report["model"].get("nodes_checked"),
                      "node_problems": report["model"].get("node_problems"),
                      "smoke": {k: v for k, v in report.get("smoke", {}).items()
                                if k != "output_tail"},
                      "full_session": {k: v for k, v in report.get("full_session", {}).items()
                                       if k != "output_tail"}}, indent=2))


if __name__ == "__main__":
    main()
