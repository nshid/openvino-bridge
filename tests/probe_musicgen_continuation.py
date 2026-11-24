"""Exercise the installed five-second MusicGen context encoder and prefill IRs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import openvino as ov


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--source-wav", type=Path, required=True)
    args = parser.parse_args()

    with args.source_wav.open("rb") as stream:
        header = stream.read(44)
        if header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            raise ValueError("Expected a float WAV")
        audio = np.frombuffer(stream.read(), dtype="<f4")
    if audio.size < 160000:
        raise ValueError("Need at least five seconds of 32 kHz mono audio")

    root = args.model_root
    mono = root / "mono"
    core = ov.Core()
    encoder = core.compile_model(core.read_model(
        str(root / "encodec_encoder_5s.xml"),
        str(root / "encodec_encoder_combined_weights.bin")), "CPU")
    codes = np.asarray(encoder([audio[-160000:].reshape(1, 1, -1)])[encoder.output(0)])
    if codes.shape != (1, 1, 4, 250):
        raise RuntimeError(f"Unexpected EnCodec context shape: {codes.shape}")

    pattern = np.full((4, 1004), -1, np.int64)
    for codebook in range(4):
        pattern[codebook, :codebook + 1] = 2048
        pattern[codebook, codebook + 1:codebook + 251] = codes[0, 0, codebook]
    ids = np.tile(pattern[:, :251].reshape(1, 4, 251), (2, 1, 1))
    embed_model = core.read_model(str(mono / "embed_tokens.xml"))
    embed_model.reshape({"input_tensor": [2, 4, 251]})
    embed = core.compile_model(embed_model, "CPU")
    embedded = np.asarray(embed([ids])[embed.output(0)], dtype=np.float32)
    positions = np.fromfile(mono / "sinusoidal_positional_embedding_weights_2048_1024.raw",
                            dtype=np.float32).reshape(2048, 1024)
    model = core.read_model(str(mono / "musicgen_decoder_static0_5s.xml"),
                            str(mono / "musicgen_decoder_combined_weights.bin"))
    request = core.compile_model(model, "CPU").create_infer_request()
    request.get_tensor("input_hidden_states").data[:] = embedded + positions[:251]
    request.get_tensor("attention_mask").data[:] = np.fromfile(
        root / "attention_mask_from_prepare_4d_causal_5s.raw",
        dtype=np.float32).reshape(2, 1, 251, 251)
    mask = request.get_tensor("encoder_attention_mask").data
    mask.fill(-np.inf)
    mask[:, :, :, :8] = 0
    for layer in range(24):
        for i in range(2, 4):
            request.get_tensor(f"past_key_value_{layer}_{i}").data.fill(0)
    request.infer()
    output = request.get_tensor("last_hidden_state").data
    keys = request.get_tensor("new_key_value_0_0").data
    if output.shape != (2, 251, 1024) or keys.shape != (2, 16, 251, 64):
        raise RuntimeError(f"Unexpected context output shapes: {output.shape}, {keys.shape}")
    if not np.isfinite(output).all() or not np.isfinite(keys).all():
        raise RuntimeError("Non-finite continuation prefill output")

    decoder_model = core.read_model(str(mono / "musicgen_decoder_static.xml"),
                                    str(mono / "musicgen_decoder_combined_weights.bin"))
    shapes = {"input_hidden_states": [2, 1, 1024],
              "encoder_attention_mask": [2, 1, 1, 64],
              "custom_attention_mask": [1, 1025]}
    for layer in range(24):
        for i in range(4):
            shapes[f"past_key_value_{layer}_{i}"] = [2, 16, 1024 if i < 2 else 64, 64]
    decoder_model.reshape(shapes)
    decoder = core.compile_model(decoder_model, "CPU").create_infer_request()
    decoder.get_tensor("input_hidden_states").data.fill(0)
    decoder.get_tensor("encoder_attention_mask").data.fill(0)
    causal = decoder.get_tensor("custom_attention_mask").data
    causal.fill(-np.inf)
    causal[0, :251] = 0
    causal[0, -1] = 0
    for layer in range(24):
        for i in range(2):
            past = decoder.get_tensor(f"past_key_value_{layer}_{i}").data
            past.fill(0)
            past[:, :, :251] = request.get_tensor(f"new_key_value_{layer}_{i}").data
            decoder.get_tensor(f"past_key_value_{layer}_{i + 2}").data.fill(0)
    decoder.infer()
    next_hidden = decoder.get_tensor("last_hidden_state").data
    if next_hidden.shape != (2, 1, 1024) or not np.isfinite(next_hidden).all():
        raise RuntimeError("Continuation-to-token decoder handoff failed")
    print(f"MusicGen continuation handoff: OK; context={codes.shape}, hidden={next_hidden.shape}")


if __name__ == "__main__":
    main()
