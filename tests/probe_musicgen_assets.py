"""Inspect installed OpenVINO MusicGen IR assets without loading model weights.

The exported decoder XML files share a weight blob. Checking each Const range
against that blob catches incomplete or mismatched model installations early.
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path


def stages(variant: str, seconds: int) -> list[tuple[str, str]]:
    return [
        ("tokenizer", "musicgen-small-tokenizer.xml"),
        ("text_encoder", "t5.xml"),
        ("encoder_projection", f"{variant}/enc_to_dec_proj.xml"),
        ("token_embedding", f"{variant}/embed_tokens.xml"),
        ("cross_attention", f"{variant}/initial_cross_attn_kv_producer.xml"),
        ("decoder_first", f"{variant}/musicgen_decoder_static0_{seconds}s.xml"),
        ("decoder_next", f"{variant}/musicgen_decoder_static.xml"),
        ("language_model_head", f"{variant}/lm_heads.xml"),
        ("audio_decoder", f"encodec_{seconds}s.xml"),
    ]


def weight_file(xml: Path) -> Path:
    name = xml.name
    if name.startswith("musicgen_decoder_static"):
        return xml.with_name("musicgen_decoder_combined_weights.bin")
    if name.startswith("encodec_"):
        return xml.with_name("encodec_combined_weights.bin")
    return xml.with_suffix(".bin")


def ports(root: ET.Element, kind: str) -> list[dict]:
    result = []
    for layer in root.findall("./layers/layer"):
        if layer.get("type") != kind:
            continue
        port = layer.find("./output/port") if kind == "Parameter" else layer.find("./input/port")
        if port is None:
            continue
        result.append({
            "name": layer.get("name"),
            "type": port.get("precision"),
            "shape": [dim.text.strip() for dim in port.findall("dim")],
        })
    return result


def inspect(xml: Path, root_dir: Path) -> dict:
    root = ET.parse(xml).getroot()
    binary = weight_file(xml)
    if not binary.is_file():
        raise FileNotFoundError(f"Missing weights for {xml.relative_to(root_dir)}: {binary.name}")
    binary_bytes = binary.stat().st_size
    required_bytes = 0
    for layer in root.findall("./layers/layer"):
        if layer.get("type") != "Const":
            continue
        data = layer.find("data")
        if data is None or "offset" not in data.attrib or "size" not in data.attrib:
            raise ValueError(f"Const without weight range in {xml}: {layer.get('name')}")
        required_bytes = max(required_bytes, int(data.get("offset")) + int(data.get("size")))
    if required_bytes > binary_bytes:
        raise ValueError(f"Weight range exceeds {binary}: {required_bytes} > {binary_bytes}")
    inputs = ports(root, "Parameter")
    outputs = ports(root, "Result")
    if not inputs or not outputs:
        raise ValueError(f"Missing input or output ports in {xml}")
    return {
        "xml": str(xml.relative_to(root_dir)).replace("\\", "/"),
        "weights": str(binary.relative_to(root_dir)).replace("\\", "/"),
        "weight_bytes": binary_bytes,
        "required_weight_bytes": required_bytes,
        "inputs": inputs,
        "outputs": outputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--variant", choices=("mono", "stereo"), default="mono")
    parser.add_argument("--seconds", type=int, choices=(5, 10), default=5)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.seconds != 5:
        parser.error("The supplied EnCodec decoder is fixed at 5 seconds; probe 10-second decoding separately")
    report = {
        "variant": args.variant,
        "seconds": args.seconds,
        "stages": {},
    }
    for stage, relative in stages(args.variant, args.seconds):
        xml = args.model_root / relative
        if not xml.is_file():
            raise FileNotFoundError(f"Missing model: {relative}")
        report["stages"][stage] = inspect(xml, args.model_root)
    output = json.dumps(report, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output + "\n", encoding="utf-8")
    print(f"MusicGen {args.variant} {args.seconds}s: {len(report['stages'])} model stages and weight ranges OK")
    for name, stage in report["stages"].items():
        print(f"  {name}: {len(stage['inputs'])} inputs, {len(stage['outputs'])} outputs")
    if args.report:
        print(f"Full interface report: {args.report}")


if __name__ == "__main__":
    main()
