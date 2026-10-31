"""Print OpenVINO devices and metadata for the first AudioSR vocoder residual block.

This is a read-only diagnostic: it reads the IR and does not compile or run inference.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import openvino as ov


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Path to vocoder.xml")
    parser.add_argument("--frames", type=int, default=128)
    args = parser.parse_args()

    core = ov.Core()
    print(f"available_devices={core.available_devices}")
    for device in core.available_devices:
        try:
            full_name = core.get_property(device, "FULL_DEVICE_NAME")
        except Exception as exc:  # Device-specific metadata is optional.
            full_name = f"unavailable ({type(exc).__name__}: {exc})"
        print(f"device={device} full_name={full_name}")

    model = core.read_model(args.model)
    model.reshape({model.input(0): [1, 256, args.frames]})
    print(f"model={args.model} input_shape={model.input(0).get_partial_shape()}")
    for node in model.get_ordered_ops():
        name = node.get_friendly_name()
        if name.startswith("/resblocks.0/") and "/Conv/" in name:
            print(f"\n{name} [{node.get_type_name()}]")
            print(f"  attributes={node.get_attributes()}")
            print(
                "  input_shapes="
                f"{[str(port.get_partial_shape()) for port in node.inputs()]}"
            )
            print(
                "  output_shapes="
                f"{[str(port.get_partial_shape()) for port in node.outputs()]}"
            )


if __name__ == "__main__":
    main()
