"""Replace AudioSR GroupNormalization nodes with portable primitive ops."""

from __future__ import annotations

import argparse
from pathlib import Path

import openvino as ov
from openvino import opset13 as ops


def static_shape(value):
    shape = value.get_partial_shape()
    if not shape.is_static:
        raise RuntimeError(f"Dynamic GroupNorm input is not supported: {shape}")
    return list(shape.to_shape())


def replace_groupnorm(model, limit=None):
    replacements = []
    for node in list(model.get_ops()):
        if node.get_type_name() != "GroupNormalization":
            continue
        if limit is not None and len(replacements) >= limit:
            continue

        data = node.input_value(0)
        gamma = node.input_value(1)
        beta = node.input_value(2)
        shape = static_shape(data)
        attributes = node.get_attributes()
        groups = int(attributes["num_groups"])
        epsilon = float(attributes["epsilon"])
        if len(shape) != 4 or shape[1] % groups:
            raise RuntimeError(f"Unexpected GroupNorm shape/groups: {shape}, {groups}")

        n, channels, height, width = shape
        channels_per_group = channels // groups
        grouped_shape = ops.constant(
            [n, groups, channels_per_group, height, width],
            dtype=ov.Type.i64,
        )
        original_shape = ops.constant(shape, dtype=ov.Type.i64)
        grouped = ops.reshape(data, grouped_shape, False)
        axes = ops.constant([2, 3, 4], dtype=ov.Type.i64)
        mean = ops.reduce_mean(grouped, axes, True)
        centered = ops.subtract(grouped, mean)
        squared = ops.multiply(centered, centered)
        variance = ops.reduce_mean(squared, axes, True)
        stabilized = ops.add(variance, ops.constant(epsilon, dtype=ov.Type.f32))
        standard_deviation = ops.sqrt(stabilized)
        normalized = ops.divide(centered, standard_deviation)
        ungrouped = ops.reshape(normalized, original_shape, False)
        affine_shape = ops.constant([1, channels, 1, 1], dtype=ov.Type.i64)
        gamma_4d = ops.reshape(gamma, affine_shape, False)
        beta_4d = ops.reshape(beta, affine_shape, False)
        scaled = ops.multiply(ungrouped, gamma_4d)
        result = ops.add(scaled, beta_4d)
        result.set_friendly_name(node.get_friendly_name() + "/portable")
        node.output(0).replace(result.output(0))
        replacements.append(node.get_friendly_name())

    return replacements


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    core = ov.Core()
    model = core.read_model(args.input)
    names = replace_groupnorm(model, args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(model, args.output)

    # Reload is the first graph-validation gate; device compilation is the second.
    validated = core.read_model(args.output)
    print(f"replaced={len(names)}")
    print(f"reloaded_ops={len(validated.get_ops())}")
    core.compile_model(validated, "CPU")
    print("cpu_compile=OK")


if __name__ == "__main__":
    main()
