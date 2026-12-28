#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Mac installer choices shared by package setup and validation tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


WHISPER = {
    "base": ("whisper-base", "ggml-base.bin"),
    "small": ("whisper-small", "ggml-small.bin"),
    "small-english": ("whisper-small-english", "ggml-small.en-tdrz.bin"),
    "medium": ("whisper-medium", "ggml-medium.bin"),
    "large-v1": ("whisper-large-v1", "ggml-large-v1.bin"),
    "large-v2": ("whisper-large-v2", "ggml-large-v2.bin"),
    "large-v3": ("whisper-large-v3", "ggml-large-v3.bin"),
}
NOISE = {"deepfilternet2", "deepfilternet3", "denseunet"}
AUDIOSR = {"basic", "speech"}
MUSICGEN = {"mono", "stereo"}
FIELDS = {"audiosr", "noise", "noise_apple_gpu", "music", "transcription", "speaker_match", "musicgen"}
RECOMMENDED = {
    "audiosr": ["basic", "speech"],
    "noise": ["deepfilternet2", "deepfilternet3"],
    "noise_apple_gpu": False,
    "music": True,
    "transcription": ["base"],
    "speaker_match": False,
    "musicgen": ["mono"],
}
CHOICES = {
    "audiosr-basic": ("audiosr", "basic"),
    "audiosr-speech": ("audiosr", "speech"),
    "noise-df2": ("noise", "deepfilternet2"),
    "noise-df3": ("noise", "deepfilternet3"),
    "noise-apple-gpu": ("noise_apple_gpu", True),
    "noise-denseunet": ("noise", "denseunet"),
    "music-separation": ("music", True),
    **{"whisper-" + key: ("transcription", key) for key in WHISPER},
    "speaker-match": ("speaker_match", True),
    "musicgen-mono": ("musicgen", "mono"),
    "musicgen-stereo": ("musicgen", "stereo"),
}


def validate(raw: dict) -> dict:
    if not isinstance(raw, dict) or set(raw) != FIELDS:
        raise ValueError("Mac selection must contain exactly the supported effect fields")
    result = {}
    for field, allowed in (("audiosr", AUDIOSR), ("noise", NOISE),
                           ("transcription", set(WHISPER)), ("musicgen", MUSICGEN)):
        value = raw[field]
        if (not isinstance(value, list) or len(value) != len(set(value))
                or any(not isinstance(item, str) or item not in allowed for item in value)):
            raise ValueError("Invalid Mac installer selection: " + field)
        result[field] = list(value)
    for field in ("music", "speaker_match", "noise_apple_gpu"):
        if not isinstance(raw[field], bool):
            raise ValueError("Invalid Mac installer selection: " + field)
        result[field] = raw[field]
    if not (result["audiosr"] or result["noise"] or result["music"]
            or result["transcription"] or result["musicgen"]):
        raise ValueError("Select at least one bridge effect")
    if result["speaker_match"] and "small-english" not in result["transcription"]:
        raise ValueError("Speaker matching requires Whisper Small English")
    if result["noise_apple_gpu"] and "deepfilternet3" not in result["noise"]:
        raise ValueError("Apple GPU requires DeepFilterNet3")
    return result


def from_markers(directory: Path) -> dict:
    present = {item.name for item in directory.iterdir()
               if item.is_file() and not item.name.startswith(".")}
    unknown = present - CHOICES.keys()
    if unknown:
        raise ValueError("Unknown Mac installer choices: " + ", ".join(sorted(unknown)))
    result = {"audiosr": [], "noise": [], "noise_apple_gpu": False, "music": False,
              "transcription": [], "speaker_match": False, "musicgen": []}
    for marker in CHOICES:
        if marker not in present:
            continue
        field, value = CHOICES[marker]
        if isinstance(result[field], list):
            result[field].append(value)
        else:
            result[field] = value
    return validate(result)


def read(path: Path) -> dict:
    return validate(json.loads(path.read_text(encoding="utf-8")))


def model_keys(selection: dict) -> list[str]:
    selection = validate(selection)
    keys = []
    if selection["audiosr"]:
        keys.append("audiosr-base")
        keys.extend("audiosr-" + name for name in selection["audiosr"])
    for model in selection["noise"]:
        if model == "denseunet":
            keys.extend(("noise-denseunet-bin", "noise-denseunet-xml"))
        else:
            keys.append("noise-df" + model[-1])
    if selection["noise_apple_gpu"]:
        keys.append("noise-df3-mps")
    if selection["music"]:
        keys.extend(("musicsep-ir-bin", "musicsep-ir-xml"))
    keys.extend(WHISPER[name][0] for name in selection["transcription"])
    if selection["musicgen"]:
        keys.append("musicgen-shared")
        if "mono" in selection["musicgen"]:
            keys.append("musicgen-mono")
        if "stereo" in selection["musicgen"]:
            keys.append("musicgen-stereo")
    return list(dict.fromkeys(keys))


def missing_models(selection: dict, root: Path) -> list[str]:
    selection = validate(selection)
    paths = []
    if selection["audiosr"]:
        paths.append("audiosr/mel_24000_cpu.raw")
        for name in selection["audiosr"]:
            paths += [f"audiosr/{name}/ddpm.xml", f"audiosr/{name}/ddpm.bin"]
    for name in selection["noise"]:
        if name == "denseunet":
            paths += ["noise-suppression-denseunet-ll-0001.xml",
                      "noise-suppression-denseunet-ll-0001.bin"]
        else:
            paths += [f"{name}/{part}.xml" for part in ("enc", "erb_dec", "df_dec")]
    if selection["noise_apple_gpu"]:
        paths += ["DeepFilterNet3/config.ini",
                  "DeepFilterNet3/checkpoints/model_120.ckpt.best"]
    if selection["music"]:
        paths += ["htdemucs_v4.xml", "htdemucs_v4.bin"]
    paths += [WHISPER[name][1] for name in selection["transcription"]]
    if selection["musicgen"]:
        paths += ["musicgen/t5.xml", "musicgen/musicgen-small-tokenizer.xml",
                  "musicgen/encodec_encoder_5s.xml",
                  "musicgen/encodec_encoder_combined_weights.bin",
                  "musicgen/attention_mask_from_prepare_4d_causal_5s.raw",
                  "musicgen/encodec_5s.xml", "musicgen/encodec_20s.xml"]
        if "mono" in selection["musicgen"]:
            paths += ["musicgen/mono/musicgen_decoder_static.xml",
                      "musicgen/mono/musicgen_decoder_static0_5s.xml"]
        if "stereo" in selection["musicgen"]:
            paths += [f"musicgen/stereo/{name}" for name in (
                "enc_to_dec_proj.xml", "embed_tokens.xml", "lm_heads.xml",
                "initial_cross_attn_kv_producer.xml", "musicgen_decoder_static.xml",
                "musicgen_decoder_static0_5s.xml", "musicgen_decoder_combined_weights.bin",
                "sinusoidal_positional_embedding_weights_2048_1024.raw")]
    return [relative for relative in paths if not (root / relative).is_file()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--markers", type=Path)
    source.add_argument("--selection-file", type=Path)
    source.add_argument("--recommended", action="store_true")
    parser.add_argument("--format", choices=("json", "model-keys", "effects"), default="json")
    args = parser.parse_args()
    selection = (from_markers(args.markers) if args.markers else
                 read(args.selection_file) if args.selection_file else
                 validate(RECOMMENDED))
    if args.format == "json":
        print(json.dumps(selection, sort_keys=True))
    elif args.format == "model-keys":
        print("\n".join(model_keys(selection)))
    else:
        print("\n".join(name for name in ("audiosr", "noise", "music", "transcription", "musicgen")
                        if selection[name]))


if __name__ == "__main__":
    main()
