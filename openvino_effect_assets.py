"""Read-only asset inventory for the Audacity 3 effects awaiting Bridge ports.

Presence of assets is not evidence that an effect can run in Audacity 4.
"""

from pathlib import Path


EFFECT_ASSETS = {
    "noise_suppression_deepfilternet3": (
        "deepfilternet3/enc.xml", "deepfilternet3/enc.bin",
        "deepfilternet3/erb_dec.xml", "deepfilternet3/erb_dec.bin",
        "deepfilternet3/df_dec.xml", "deepfilternet3/df_dec.bin",
    ),
    "noise_suppression_denseunet": (
        "noise-suppression-denseunet-ll-0001.xml",
        "noise-suppression-denseunet-ll-0001.bin",
    ),
    "music_separation_htdemucs": (
        "htdemucs_v4.xml", "htdemucs_v4.bin",
    ),
    "whisper_base": (
        "ggml-base.bin",
        "ggml-base-encoder-openvino.xml",
        "ggml-base-encoder-openvino.bin",
    ),
    "music_generation_mono": (
        "musicgen/t5.xml", "musicgen/t5.bin",
        "musicgen/musicgen-small-tokenizer.xml",
        "musicgen/musicgen-small-tokenizer.bin",
        "musicgen/mono/musicgen_decoder_static.xml",
        "musicgen/mono/musicgen_decoder_combined_weights.bin",
    ),
}


def inventory(model_root: Path) -> dict:
    """Check required files without loading models or modifying the install."""
    result = {}
    for effect, names in EFFECT_ASSETS.items():
        missing = [name for name in names if not (model_root / name).is_file()]
        result[effect] = {
            "assets_present": not missing,
            "missing": missing,
            "audacity4_adapter_implemented": effect == "noise_suppression_deepfilternet3",
            "inference_validated": effect == "noise_suppression_deepfilternet3",
        }
        if effect == "noise_suppression_deepfilternet3":
            result[effect]["validation_scope"] = "short synthetic OpenVINO CPU and Audacity 4 WSL CPU runs; one short output passed listening review; Windows Audacity and Intel GPU tests pending"
    return result
