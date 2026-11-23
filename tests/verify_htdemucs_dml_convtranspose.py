"""Bounded numerical comparison of isolated 1D and equivalent 2D convolutions."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

local_deps = Path(__file__).resolve().parents[1] / "trial-output" / ".onnx-probe-deps"
if local_deps.is_dir():
    sys.path.insert(0, str(local_deps))

import numpy as np
import onnx

from diagnose_htdemucs_dml_convtranspose import build


def execute(model: Path, provider: str, output: Path) -> None:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.enable_profiling = True
    options.log_severity_level = 3
    providers = (["DmlExecutionProvider", "CPUExecutionProvider"]
                 if provider == "dml" else ["CPUExecutionProvider"])
    session = ort.InferenceSession(str(model), sess_options=options, providers=providers)
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise ValueError(f"Expected one input, got {len(inputs)}")
    shape = inputs[0].shape
    audio = np.random.default_rng(7).normal(0, 0.1, shape).astype(np.float32)
    try:
        result = session.run(None, {inputs[0].name: audio})[0]
        if not np.isfinite(result).all():
            raise RuntimeError("Nonfinite output")
        np.save(output, result)
        print(f"result_shape={result.shape} peak={np.abs(result).max():.6f}", flush=True)
    finally:
        profile = Path(session.end_profiling())
        try:
            events = json.loads(profile.read_text(encoding="utf-8"))
            used = sorted({event.get("args", {}).get("provider")
                           for event in events if event.get("args", {}).get("provider")})
            print(f"execution_providers={used}", flush=True)
        finally:
            profile.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=45)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--child", choices=("cpu1d", "dml1d", "cpu2d", "dml2d"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 5 <= args.timeout <= 180:
        parser.error("timeout must be 5..180 seconds")
    root = Path(__file__).resolve().parents[1] / "trial-output"
    if args.child:
        if args.output is None:
            parser.error("--output is required for child mode")
        execute(args.model, args.child[:3], args.output)
        return
    source = onnx.load(str(args.model), load_external_data=True)
    models = {}
    for name, as_2d in (("1d", False), ("2d", True)):
        path = root / f"htdemucs_node_997_small_{name}.onnx"
        build(source, 997, as_2d, path, input_length=16)
        models[name] = path
    results = {}
    for name in ("cpu1d", "dml1d", "cpu2d", "dml2d"):
        output = root / f"htdemucs_node_997_{name}.npy"
        command = [sys.executable, str(Path(__file__).resolve()), "--child", name,
                   "--model", str(models[name[-2:]]), "--output", str(output)]
        start = time.monotonic()
        try:
            run = subprocess.run(command, capture_output=True, text=True,
                                 errors="replace", timeout=args.timeout, check=False)
            results[name] = {"exit_code": run.returncode,
                             "seconds": round(time.monotonic() - start, 2),
                             "output": (run.stdout + run.stderr)[-4000:]}
        except subprocess.TimeoutExpired:
            results[name] = {"timeout_seconds": args.timeout}
        print(f"{name}: {results[name].get('exit_code', 'timeout')} "
              f"{results[name].get('seconds', '')}s", flush=True)
    if all(results[name].get("exit_code") == 0 for name in ("cpu1d", "cpu2d", "dml2d")):
        reference = np.load(root / "htdemucs_node_997_cpu1d.npy")
        for name in ("cpu2d", "dml2d"):
            other = np.load(root / f"htdemucs_node_997_{name}.npy")
            results[name]["max_abs_error_vs_cpu1d"] = float(np.max(np.abs(reference - other)))
            results[name]["rmse_vs_cpu1d"] = float(np.sqrt(np.mean((reference - other) ** 2)))
            print(f"{name} max_abs_error={results[name]['max_abs_error_vs_cpu1d']:.8g} "
                  f"rmse={results[name]['rmse_vs_cpu1d']:.8g}", flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
