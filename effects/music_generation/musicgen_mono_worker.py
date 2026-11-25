"""Bounded OpenVINO MusicGen small mono text-to-audio generation."""

from __future__ import annotations

import argparse
import struct
import sys
import time
from pathlib import Path

import numpy as np
import openvino as ov

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from effects.audio_sr.audio_sr_float_wav import write_float32


PAD = 2048
MONO_CODEBOOKS = 4
LAYERS = 24
CONTEXT = 64
CACHE_TOKENS = 1024


def stage(name: str) -> None:
    print(f"stage={name} time={time.strftime('%Y-%m-%dT%H:%M:%S')}", flush=True)


def read_segment(path: Path, channels: int = 1) -> np.ndarray:
    raw = path.read_bytes()
    if (len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE"
            or raw[12:16] != b"fmt " or raw[36:40] != b"data"):
        raise ValueError("Resume segment is not a bridge float WAV")
    fmt, file_channels, rate = struct.unpack_from("<HHI", raw, 20)
    data_bytes = struct.unpack_from("<I", raw, 40)[0]
    if (fmt, file_channels, rate) != (3, channels, 32000) or data_bytes != len(raw) - 44:
        raise ValueError("Resume segment must be 32 kHz float WAV with the selected channels")
    audio = np.frombuffer(raw, dtype="<f4", offset=44).copy()
    if audio.size != channels * 640000 or not np.isfinite(audio).all() or not np.any(audio):
        raise ValueError("Resume segment must contain 20 seconds of finite nonzero audio")
    return audio if channels == 1 else audio.reshape(-1, channels).T.copy()


def compile_ir(core: ov.Core, xml: Path, *, weights: Path | None = None,
               reshape: dict | None = None) -> ov.CompiledModel:
    model = core.read_model(str(xml), str(weights)) if weights else core.read_model(str(xml))
    if reshape:
        model.reshape(reshape)
    return core.compile_model(model, "CPU")


def token_input(ids: np.ndarray, pattern: np.ndarray, past_length: int) -> np.ndarray:
    current = np.where(pattern[:, :ids.shape[1]] == -1, ids, pattern[:, :ids.shape[1]])
    if past_length:
        current = current[:, -1:]
    return np.tile(current.reshape(1, ids.shape[0], -1), (2, 1, 1))


def delay_pattern(max_length: int, codebooks: int = MONO_CODEBOOKS) -> np.ndarray:
    pattern = np.full((codebooks, max_length), -1, np.int64)
    for codebook in range(codebooks):
        pattern[codebook, :codebook + 1] = PAD
        pattern[codebook, max_length - codebooks + codebook + 1:] = PAD
    return pattern


def choose_tokens(logits: np.ndarray, guidance: float, top_k: int,
                  rng: np.random.Generator) -> np.ndarray:
    codebooks = logits.shape[-2]
    logits = logits.reshape(2, codebooks, -1).astype(np.float64)
    scores = logits[1] + (logits[0] - logits[1]) * guidance
    result = np.empty(codebooks, dtype=np.int64)
    for i, row in enumerate(scores):
        indices = np.argpartition(row, -top_k)[-top_k:]
        values = row[indices]
        probabilities = np.exp(values - np.max(values))
        probabilities /= probabilities.sum()
        result[i] = rng.choice(indices, p=probabilities)
    return result


def generate(args: argparse.Namespace) -> None:
    channels = getattr(args, "channels", 1)
    if channels not in (1, 2):
        raise ValueError("channels must be mono (1) or stereo (2)")
    codebooks = MONO_CODEBOOKS * channels
    if args.decode_only:
        with np.load(args.decode_only) as saved:
            audio_ids = saved["audio_ids"]
        decode_audio(ov.Core(), args.model_root, audio_ids, args.output, channels=channels)
        return
    if not args.prompt.strip():
        raise ValueError("A nonempty text prompt is required")
    if not 50 <= args.tokens <= 15000 or args.tokens % 50:
        raise ValueError("tokens must represent 1..300 whole seconds at 50 tokens/second")
    if not 1 <= args.top_k <= 2048:
        raise ValueError("top-k must be in 1..2048")
    if not 1.0 < args.guidance <= 10.0:
        raise ValueError("guidance must be in (1, 10]")
    if args.tokenizer_package_dir:
        sys.path.insert(0, str(args.tokenizer_package_dir))
    import openvino_tokenizers  # noqa: F401 - registers the tokenizer opset

    root = args.model_root
    variant_root = root / ("mono" if channels == 1 else "stereo")
    core = ov.Core()
    core.set_property("CPU", {"INFERENCE_NUM_THREADS": args.threads})
    stage("tokenize")
    tokenizer = compile_ir(core, root / "musicgen-small-tokenizer.xml")
    tok = tokenizer([ov.Tensor([args.prompt])])
    input_ids = np.asarray(tok[tokenizer.output("input_ids")], dtype=np.int64)
    if input_ids.shape[1] > 64:
        raise ValueError("Prompt exceeds 64 tokenizer tokens")
    stage(f"text-encode tokens={input_ids.shape[1]}")
    t5 = compile_ir(core, root / "t5.xml")
    hidden = np.array(t5([input_ids])[t5.output(0)], dtype=np.float32)
    hidden = np.concatenate([hidden, np.zeros_like(hidden)], axis=0)
    projection = compile_ir(core, variant_root / "enc_to_dec_proj.xml",
                            reshape={"onnx::MatMul_0": [2, input_ids.shape[1], 768]})
    projected = np.array(projection([hidden])[projection.output(0)], dtype=np.float32)
    encoder = np.zeros((2, CONTEXT, 1024), np.float32)
    encoder[:, :projected.shape[1]] = projected
    del tokenizer, t5, projection, hidden, projected

    stage("compile-decoder")
    decoder_shapes = {
        "input_hidden_states": [2, 1, 1024],
        "encoder_attention_mask": [2, 1, 1, CONTEXT],
        "custom_attention_mask": [1, CACHE_TOKENS + 1],
    }
    for layer in range(LAYERS):
        for i in range(4):
            decoder_shapes[f"past_key_value_{layer}_{i}"] = [
                2, 16, CACHE_TOKENS if i < 2 else CONTEXT, 64]
    decoder = compile_ir(core, variant_root / "musicgen_decoder_static.xml",
                         weights=variant_root / "musicgen_decoder_combined_weights.bin",
                         reshape=decoder_shapes)
    request = decoder.create_infer_request()
    embedding = compile_ir(core, variant_root / "embed_tokens.xml")
    lm = compile_ir(core, variant_root / "lm_heads.xml",
                    reshape={"onnx::MatMul_0": [2, 1, 1024]})
    cross = compile_ir(core, variant_root / "initial_cross_attn_kv_producer.xml",
                       reshape={"onnx::MatMul_0": [2, CONTEXT, 1024]})
    cross_values = cross([encoder])
    cross_cache = {(layer, i): np.array(cross_values[cross.output(f"new_key_value_{layer}_{i}")], copy=True)
                   for layer in range(LAYERS) for i in range(2)}
    del cross, cross_values, encoder

    continuation = args.tokens > 1000
    if continuation:
        stage("compile-continuation")
        context_embedding = compile_ir(core, variant_root / "embed_tokens.xml",
                                       reshape={"input_tensor": [2, codebooks, 251]})
        context_model = compile_ir(core, variant_root / "musicgen_decoder_static0_5s.xml",
                                   weights=variant_root / "musicgen_decoder_combined_weights.bin")
        context_request = context_model.create_infer_request()
        context_encoder = compile_ir(core, root / "encodec_encoder_5s.xml",
                                     weights=root / "encodec_encoder_combined_weights.bin")
        context_mask = np.fromfile(root / "attention_mask_from_prepare_4d_causal_5s.raw",
                                   dtype=np.float32).reshape(2, 1, 251, 251)

    mask = request.get_tensor("encoder_attention_mask").data
    mask.fill(-np.inf)
    mask[:, :, :, :input_ids.shape[1]] = 0
    causal = request.get_tensor("custom_attention_mask").data
    causal.fill(-np.inf)
    causal[0, -1] = 0
    positions = np.fromfile(variant_root / "sinusoidal_positional_embedding_weights_2048_1024.raw",
                            dtype=np.float32).reshape(2048, 1024)
    rng = np.random.default_rng(args.seed)
    resume_first_segment = getattr(args, "resume_first_segment", None)
    if resume_first_segment and args.tokens <= 1000:
        raise ValueError("First-segment resume requires more than 20 seconds")
    segments = [read_segment(resume_first_segment, channels)] if resume_first_segment else []
    completed = 1000 if segments else 0
    remaining = args.tokens - completed
    decode_cache = {}
    segment_number = len(segments)
    if segments:
        stage("resume-first-segment")
    while remaining:
        context_tokens = 250 if segment_number else 0
        new_tokens = min(1000 - context_tokens, remaining)
        max_length = context_tokens + new_tokens + codebooks
        pattern = delay_pattern(max_length, codebooks)
        if context_tokens:
            joined = np.concatenate(segments, axis=1) if channels == 2 else np.concatenate(segments)
            context_wav = joined[:, -160000:] if channels == 2 else joined[-160000:]
            if context_wav.size != channels * 160000:
                raise RuntimeError("MusicGen continuation requires five seconds of prior audio")
            encoded = []
            for channel in range(channels):
                wave = context_wav if channels == 1 else context_wav[channel]
                values = np.asarray(context_encoder([wave.reshape(1, 1, -1)])[
                    context_encoder.output(0)], dtype=np.int64)
                if values.shape != (1, 1, MONO_CODEBOOKS, context_tokens):
                    raise RuntimeError(f"Unexpected continuation code shape: {values.shape}")
                encoded.append(values[0, 0])
            interleaved = np.stack(encoded, axis=1).reshape(codebooks, context_tokens)
            for codebook in range(codebooks):
                pattern[codebook, codebook + 1:codebook + 1 + context_tokens] = interleaved[codebook]
            ids = pattern[:, :context_tokens + 1].copy()
        else:
            ids = np.full((codebooks, 1), PAD, np.int64)

        causal.fill(-np.inf)
        causal[0, -1] = 0
        for layer in range(LAYERS):
            for i in range(2):
                request.get_tensor(f"past_key_value_{layer}_{i}").data.fill(0)
                request.get_tensor(f"past_key_value_{layer}_{i + 2}").data[:] = cross_cache[layer, i]
        past_length = 0
        if context_tokens:
            prefixed = np.tile(ids.reshape(1, codebooks, -1), (2, 1, 1))
            embedded = np.asarray(context_embedding([prefixed])[context_embedding.output(0)], dtype=np.float32)
            context_request.get_tensor("input_hidden_states").data[:] = embedded + positions[:context_tokens + 1]
            context_request.get_tensor("attention_mask").data[:] = context_mask
            context_request.get_tensor("encoder_attention_mask").data[:] = -np.inf
            context_request.get_tensor("encoder_attention_mask").data[:, :, :, :input_ids.shape[1]] = 0
            for layer in range(LAYERS):
                for i in range(2):
                    context_request.get_tensor(f"past_key_value_{layer}_{i + 2}").data[:] = cross_cache[layer, i]
            context_request.infer()
            output = np.asarray(context_request.get_tensor("last_hidden_state").data, dtype=np.float32)
            for layer in range(LAYERS):
                for i in range(2):
                    request.get_tensor(f"past_key_value_{layer}_{i}").data[:, :, :context_tokens + 1, :] = (
                        context_request.get_tensor(f"new_key_value_{layer}_{i}").data)
            causal[0, :context_tokens] = 0
            past_length = context_tokens + 1

        stage(f"decode-start segment={segment_number + 1} new_tokens={new_tokens}")
        for index in range(max_length - ids.shape[1]):
            if not (context_tokens and index == 0):
                tokens = token_input(ids, pattern, past_length)
                embedded = np.asarray(embedding([tokens])[embedding.output(0)], dtype=np.float32)
                request.get_tensor("input_hidden_states").data[:] = embedded + positions[past_length:past_length + 1]
                if past_length:
                    causal[0, past_length - 1] = 0
                request.infer()
                output = np.asarray(request.get_tensor("last_hidden_state").data, dtype=np.float32)
                for layer in range(LAYERS):
                    for i in range(2):
                        request.get_tensor(f"past_key_value_{layer}_{i}").data[:, :, past_length:past_length + 1, :] = (
                            request.get_tensor(f"new_key_value_{layer}_{i}").data)
                past_length += 1
            logits = lm([output[:, -1:, :]])[lm.output(0)][:, :, -1, :]
            choice = choose_tokens(logits, args.guidance, args.top_k, rng)
            ids = np.concatenate([ids, choice[:, None]], axis=1)
            if index % 5 == 0 or ids.shape[1] == max_length:
                print(f"stage=decode segment={segment_number + 1} token={index + 1}/{max_length - context_tokens - 1}", flush=True)
                print(f"bridge_progress={0.10 + 0.80 * (completed + min(new_tokens, index + 1)) / args.tokens:.4f}", flush=True)

        final = np.where(pattern[:, :ids.shape[1]] == -1, ids, pattern[:, :ids.shape[1]])
        codes = [row[row != PAD] for row in final]
        if {len(row) for row in codes} != {context_tokens + new_tokens}:
            raise RuntimeError(f"Invalid audio code lengths: {[len(row) for row in codes]}")
        audio_ids = np.stack(codes)[None, None].astype(np.int64)
        segment_path = (args.output if not continuation else
                        args.output.with_name(f"{args.output.stem}.segment-{segment_number:03d}.wav"))
        codes_path = segment_path.with_suffix(".codes.npz")
        codes_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(codes_path, audio_ids=audio_ids)
        print(f"stage=codes-saved path={codes_path}", flush=True)
        decoded = decode_audio(core, root, audio_ids, segment_path, decode_cache, channels=channels)
        segments.append(decoded[:, context_tokens * 640:] if channels == 2 else
                        decoded[context_tokens * 640:])
        completed += new_tokens
        remaining -= new_tokens
        segment_number += 1
        print(f"stage=segment-complete segment={segment_number} generated_seconds={completed / 50:.0f}", flush=True)

    if continuation:
        final_wav = np.concatenate(segments, axis=1) if channels == 2 else np.concatenate(segments)
        if final_wav.size != channels * args.tokens * 640:
            raise RuntimeError("MusicGen output duration mismatch")
        write_float32(args.output, final_wav if channels == 2 else final_wav[None], 32000)
        stage("complete")


def decode_audio(core: ov.Core, root: Path, audio_ids: np.ndarray, output: Path,
                 compiled_cache: dict | None = None, channels: int = 1) -> np.ndarray:
    if audio_ids.ndim != 4 or audio_ids.shape[:3] != (1, 1, MONO_CODEBOOKS * channels) \
            or audio_ids.shape[3] < 50 or audio_ids.shape[3] > 1000:
        raise ValueError(f"Invalid EnCodec audio token shape: {audio_ids.shape}")
    stage("encodec-decode")
    requested_tokens = audio_ids.shape[3]
    decode_tokens = 250 if requested_tokens <= 250 else 1000
    channel_codes = [audio_ids[:, :, channel::channels, :] for channel in range(channels)]
    if requested_tokens < decode_tokens:
        channel_codes = [np.pad(codes, ((0, 0), (0, 0), (0, 0),
                                       (0, decode_tokens - requested_tokens)), mode="edge")
                         for codes in channel_codes]
    cache = compiled_cache if compiled_cache is not None else {}
    if decode_tokens not in cache:
        cache[decode_tokens] = compile_ir(
            core, root / ("encodec_5s.xml" if decode_tokens == 250 else "encodec_20s.xml"),
            weights=root / "encodec_combined_weights.bin",
            reshape={"output_ids": list(channel_codes[0].shape)})
    encodec = cache[decode_tokens]
    wav = np.stack([np.asarray(encodec([codes])[encodec.output(0)]).reshape(-1)[:requested_tokens * 640]
                    for codes in channel_codes])
    if not np.isfinite(wav).all() or not 0 < float(np.max(np.abs(wav))) < 20:
        raise RuntimeError("Generated audio failed finite/nonzero/peak validation")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_float32(output, wav.astype(np.float32), 32000)
    print(f"stage=complete samples={wav.size} peak={np.max(np.abs(wav)):.5f} output={output}", flush=True)
    return wav.astype(np.float32)[0] if channels == 1 else wav.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--tokenizer-package-dir", type=Path)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--decode-only", type=Path, help="Decode saved token checkpoint")
    parser.add_argument("--resume-first-segment", type=Path,
                        help="Resume an interrupted >20-second run from its validated first segment WAV")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--guidance", type=float, default=3.0)
    parser.add_argument("--top-k", type=int, default=250)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--channels", type=int, choices=(1, 2), default=1)
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
