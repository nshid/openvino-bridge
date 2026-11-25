"""Isolated MusicGen IR conversion and strict DirectML logits-stage probe.

Run ``export`` and ``reference`` with an OpenVINO Python environment, then
``directml`` with an ONNX Runtime DirectML environment. This does not modify
Audacity or the installed models.
"""

from __future__ import annotations

import argparse
import json
import sys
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
    parser.add_argument("mode", choices=("export", "reference", "directml"))
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--converter-path", type=Path,
                        help="Optional isolated openvino2onnx installation")
    parser.add_argument("--onnx-path", type=Path,
                        help="Optional ONNX 1.18 installation for openvino2onnx 1.1")
    parser.add_argument("--device-id", type=int, action="append",
                        help="DXGI adapter index; repeat to try candidates in order")
    args = parser.parse_args()
    if args.converter_path:
        sys.path.insert(0, str(args.converter_path))
    if args.onnx_path:
        sys.path.insert(0, str(args.onnx_path))
    if args.mode != "directml" and not args.model_root:
        parser.error("--model-root is required for export and reference")
    if args.mode == "export":
        export(args.model_root, args.output_dir)
    elif args.mode == "reference":
        reference(args.model_root, args.output_dir)
    else:
        directml(args.output_dir, args.device_id or [0])


if __name__ == "__main__":
    main()
