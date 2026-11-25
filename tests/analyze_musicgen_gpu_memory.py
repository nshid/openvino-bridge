"""Estimate persistent decoder weights and cache inputs without running inference.

This is a lower bound, not a DirectML allocation forecast: compiled kernels,
activations, temporary buffers, and allocator overhead are excluded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET


PRECISION_BYTES = {"FP32": 4, "FP16": 2, "BF16": 2, "I64": 8, "I32": 4, "I8": 1, "U8": 1}


def input_bytes(xml: Path) -> dict[str, int]:
    root = ET.parse(xml).getroot()
    result = {}
    for layer in root.findall("./layers/layer"):
        if layer.get("type") != "Parameter":
            continue
        port = layer.find("./output/port")
        if port is None:
            continue
        dims = [int(dim.text.strip()) for dim in port.findall("dim")]
        if any(dim < 0 for dim in dims):
            raise ValueError(f"Dynamic input in {xml}: {layer.get('name')}")
        precision = port.get("precision")
        if precision not in PRECISION_BYTES:
            raise ValueError(f"Unknown input precision {precision} in {xml}")
        size = PRECISION_BYTES[precision]
        for dim in dims:
            size *= dim
        result[layer.get("name")] = size
    return result


def analyze(root: Path, variant: str, quantization: str) -> dict:
    directory = root / variant
    suffix = "_int8" if quantization == "int8" else ""
    xml = directory / f"musicgen_decoder_static{suffix}.xml"
    weights = directory / f"musicgen_decoder_combined_weights{suffix}.bin"
    inputs = input_bytes(xml)
    self_cache = sum(size for name, size in inputs.items()
                     if name.startswith("past_key_value_") and name.rsplit("_", 1)[1] in ("0", "1"))
    cross_cache = sum(size for name, size in inputs.items()
                      if name.startswith("past_key_value_") and name.rsplit("_", 1)[1] in ("2", "3"))
    weight_bytes = weights.stat().st_size
    return {"variant": variant, "quantization": quantization,
            "weights_bytes": weight_bytes,
            "self_attention_cache_input_bytes": self_cache,
            "cross_attention_cache_input_bytes": cross_cache,
            "minimum_resident_bytes": weight_bytes + self_cache + cross_cache,
            "input_count": len(inputs)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    results = [analyze(args.model_root, variant, quantization)
               for variant in ("mono", "stereo") for quantization in ("fp16", "int8")]
    payload = {"note": "Lower bound before compiled kernels, activations and temporary buffers",
               "models": results}
    print(json.dumps(payload, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
