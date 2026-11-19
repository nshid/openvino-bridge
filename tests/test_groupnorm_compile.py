import argparse
import json
import time
import openvino as ov
from openvino import opset13 as ops


def compile_model(path):
    core = ov.Core()
    started = time.time()
    model = core.read_model(path)
    loaded = time.time() - started
    started = time.time()
    core.compile_model(model, "CPU")
    return {"loaded_seconds": round(loaded, 2), "compiled_seconds": round(time.time() - started, 2), "ops": len(model.get_ops())}


def minimal_model():
    data = ops.parameter([1, 1024, 128, 32], ov.Type.f32, "data")
    gamma = ops.parameter([1024], ov.Type.f32, "gamma")
    beta = ops.parameter([1024], ov.Type.f32, "beta")
    grouped = ops.reshape(data, ops.constant([1, 32, 32, 128, 32], ov.Type.i64), False)
    normalized = ops.mvn(grouped, ops.constant([2, 3, 4], ov.Type.i64), True, 1e-6, "inside_sqrt")
    ungrouped = ops.reshape(normalized, ops.constant([1, 1024, 128, 32], ov.Type.i64), False)
    affine = ops.reshape(gamma, ops.constant([1, 1024, 1, 1], ov.Type.i64), False)
    bias = ops.reshape(beta, ops.constant([1, 1024, 1, 1], ov.Type.i64), False)
    result = ops.add(ops.multiply(ungrouped, affine), bias)
    return ov.Model([result], [data, gamma, beta], "portable_groupnorm")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", required=True)
    parser.add_argument("--patched", required=True)
    args = parser.parse_args()
    results = {}
    for name, path in (("original", args.original), ("patched", args.patched)):
        try:
            results[name] = {"status": "ok", **compile_model(path)}
        except BaseException as exc:
            results[name] = {"status": "error", "error": repr(exc)}
    try:
        core = ov.Core()
        model = minimal_model()
        started = time.time()
        core.compile_model(model, "CPU")
        results["minimal"] = {"status": "ok", "compiled_seconds": round(time.time() - started, 2), "ops": len(model.get_ops())}
    except BaseException as exc:
        results["minimal"] = {"status": "error", "error": repr(exc)}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
