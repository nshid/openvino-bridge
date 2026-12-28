#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Build a macOS Installer distribution with selectable effects and models."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch_models import ESTIMATED_BYTES
from macos_options import CHOICES, RECOMMENDED


LABELS = {
    "audiosr-basic": "Audio super resolution: Basic",
    "audiosr-speech": "Audio super resolution: Speech",
    "noise-df2": "Noise suppression: DeepFilterNet2",
    "noise-df3": "Noise suppression: DeepFilterNet3",
    "noise-apple-gpu": "Noise suppression: Apple GPU (DeepFilterNet3)",
    "noise-denseunet": "Noise suppression: DenseUNet",
    "music-separation": "Music separation: HTDemucs",
    "whisper-base": "Whisper transcription: Base",
    "whisper-small": "Whisper transcription: Small",
    "whisper-small-english": "Whisper transcription: Small English + speaker turns",
    "whisper-medium": "Whisper transcription: Medium",
    "whisper-large-v1": "Whisper transcription: Large v1",
    "whisper-large-v2": "Whisper transcription: Large v2",
    "whisper-large-v3": "Whisper transcription: Large v3",
    "speaker-match": "Match returning speakers (Small English only)",
    "musicgen-mono": "Music generation: Small mono",
    "musicgen-stereo": "Music generation: Small stereo",
}
MODEL_KEYS = {
    "audiosr-basic": ("audiosr-base", "audiosr-basic"),
    "audiosr-speech": ("audiosr-base", "audiosr-speech"),
    "noise-df2": ("noise-df2",), "noise-df3": ("noise-df3",),
    "noise-apple-gpu": ("noise-df3-mps",),
    "noise-denseunet": ("noise-denseunet-bin", "noise-denseunet-xml"),
    "music-separation": ("musicsep-ir-bin", "musicsep-ir-xml"),
    **{"whisper-" + key: ("whisper-" + key,) for key in
       ("base", "small", "small-english", "medium", "large-v1", "large-v2", "large-v3")},
    "speaker-match": (),
    "musicgen-mono": ("musicgen-shared", "musicgen-mono"),
    "musicgen-stereo": ("musicgen-shared", "musicgen-stereo"),
}


def create(version: str, license_path: Path) -> ET.Element:
    if set(LABELS) != set(CHOICES) or set(MODEL_KEYS) != set(CHOICES):
        raise ValueError("Installer choices and model catalog differ")
    root = ET.Element("installer-gui-script", {"minSpecVersion": "2"})
    ET.SubElement(root, "title").text = "OpenVINO Bridge for Audacity 4"
    ET.SubElement(root, "options", {"customize": "always", "rootVolumeOnly": "true",
                                     "hostArchitectures": "arm64,x86_64"})
    ET.SubElement(root, "license", {"file": license_path.name})
    outline = ET.SubElement(root, "choices-outline")
    ET.SubElement(outline, "line", {"choice": "core"})
    for key in CHOICES:
        ET.SubElement(outline, "line", {"choice": key})
    ET.SubElement(outline, "line", {"choice": "finalize"})
    for mandatory in ("core", "finalize"):
        choice = ET.SubElement(root, "choice", {
            "id": mandatory, "title": "OpenVINO Bridge " + mandatory,
            "description": "Required installer component.",
            "visible": "false", "enabled": "false", "selected": "true"})
        ET.SubElement(choice, "pkg-ref", {"id": "org.openvino-bridge.audacity4." + mandatory})
    for key, (effect, value) in CHOICES.items():
        selected = value in RECOMMENDED[effect] if isinstance(RECOMMENDED[effect], list) else RECOMMENDED[effect] is value
        shared = {"audiosr-base", "musicgen-shared"} & set(MODEL_KEYS[key])
        estimated = sum(ESTIMATED_BYTES[name] for name in MODEL_KEYS[key] if name not in shared)
        if key == "speaker-match":
            estimated = 26_500_000
        size = f"{estimated / 1_000_000:.1f} MB" if estimated < 1_000_000_000 else f"{estimated / 1_000_000_000:.2f} GB"
        description = f"Approximate extracted model size: {size}."
        if shared:
            shared_size = sum(ESTIMATED_BYTES[name] for name in shared) / 1_000_000_000
            description += f" Shared model: {shared_size:.2f} GB, downloaded once."
        description += " Models download during setup."
        title = f"{LABELS[key]} ({size} model download)"
        if shared:
            title = f"{LABELS[key]} ({size} model + shared assets)"
        attributes = {"id": key, "title": title, "description": description,
                      "start_selected": str(selected).lower()}
        if key == "speaker-match":
            attributes["enabled"] = "choices['whisper-small-english'].selected"
        if key == "noise-apple-gpu":
            attributes["enabled"] = "choices['noise-df3'].selected"
        choice = ET.SubElement(root, "choice", attributes)
        ET.SubElement(choice, "pkg-ref", {"id": "org.openvino-bridge.audacity4.choice." + key})
    for mandatory in ("core", "finalize"):
        package = ET.SubElement(root, "pkg-ref", {
            "id": "org.openvino-bridge.audacity4." + mandatory,
            "version": version})
        package.text = mandatory + ".pkg"
        if mandatory == "core":
            close_package = ET.SubElement(root, "pkg-ref", {"id": package.get("id")})
            ET.SubElement(ET.SubElement(close_package, "must-close"), "app",
                          {"id": "org.audacityteam.audacity4"})
    for key in CHOICES:
        ET.SubElement(root, "pkg-ref", {"id": "org.openvino-bridge.audacity4.choice." + key,
                                         "version": version}).text = key + ".pkg"
    return root


def add_model_size_estimates(distribution: Path) -> None:
    """Show expected downloaded model space in Installer's size column.

    productbuild replaces installKBytes with the tiny marker payload size, so
    this runs on the expanded product archive before it is flattened again.
    """
    tree = ET.parse(distribution)
    sizes = {}
    for key, names in MODEL_KEYS.items():
        estimate = sum(ESTIMATED_BYTES[name] for name in names)
        if key == "speaker-match":
            estimate = 26_500_000
        sizes["org.openvino-bridge.audacity4.choice." + key] = math.ceil(estimate / 1024)
    updated = set()
    for reference in tree.getroot().findall("pkg-ref"):
        identifier = reference.get("id")
        if identifier in sizes:
            reference.set("installKBytes", str(sizes[identifier]))
            updated.add(identifier)
    if updated != sizes.keys():
        raise ValueError("Expanded package is missing model choices")
    ET.indent(tree)
    tree.write(distribution, encoding="utf-8", xml_declaration=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version")
    parser.add_argument("--license", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--add-size-estimates", type=Path)
    args = parser.parse_args()
    if args.add_size_estimates:
        add_model_size_estimates(args.add_size_estimates)
        return
    if not args.version or not args.license or not args.output:
        parser.error("--version, --license, and --output are required for a new distribution")
    tree = ET.ElementTree(create(args.version, args.license))
    ET.indent(tree)
    tree.write(args.output, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    main()
