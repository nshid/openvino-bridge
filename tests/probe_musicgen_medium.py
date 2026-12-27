"""Bounded compatibility and short audio probe for MusicGen Medium Mono IR.

Weights are supplied externally. This probe does not install or advertise the
model; short generated audio requires separate listening validation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import openvino as ov

START = time.monotonic()

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def stage(name: str) -> None:
    print(f"stage={name} elapsed={time.monotonic() - START:.1f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--medium-root", required=True, type=Path)
    parser.add_argument("--small-shared-root", required=True, type=Path)
    parser.add_argument("--prompt", default="Smooth deep house with warm pads and steady drums")
    parser.add_argument("--decoder", choices=("stateful", "nonkv"), default="stateful")
    parser.add_argument("--second-step", action="store_true")
    parser.add_argument("--audio-output", type=Path,
                        help="Experimental mono output using non-cached then cached decoder")
    parser.add_argument("--seconds", type=int, default=1,
                        help="Experimental audio duration, 1 to 20 seconds")
    args = parser.parse_args()
    if args.audio_output and not 1 <= args.seconds <= 20:
        parser.error("--seconds must be between 1 and 20 for an audio probe")
    if args.audio_output:
        from effects.music_generation.musicgen_mono_worker import (
            choose_tokens, decode_audio, delay_pattern, token_input,
        )
    medium = args.medium_root
    shared = args.small_shared_root
    import openvino_tokenizers  # noqa: F401 - registers tokenizer ops
    core = ov.Core()
    core.set_property("CPU", {"INFERENCE_NUM_THREADS": 1})
    stage("tokenizer-compile")
    tokenizer = core.compile_model(str(shared / "musicgen-small-tokenizer.xml"), "CPU")
    ids = np.asarray(tokenizer([ov.Tensor([args.prompt])])[tokenizer.output("input_ids")], dtype=np.int64)
    if not 1 <= ids.shape[1] <= 64:
        raise ValueError(f"Unexpected prompt token shape: {ids.shape}")
    stage("t5-compile")
    t5 = core.compile_model(str(shared / "t5.xml"), "CPU")
    hidden = np.asarray(t5([ids])[t5.output(0)], dtype=np.float32)
    hidden = np.concatenate((hidden, np.zeros_like(hidden)), axis=0)
    print(json.dumps({"text_hidden_shape": list(hidden.shape),
                      "text_hidden_finite": bool(np.isfinite(hidden).all()),
                      "text_hidden_absmax": float(np.abs(hidden).max())}), flush=True)
    mask = np.ones((2, ids.shape[1]), dtype=np.int64)
    stage("cross-compile")
    cross = core.read_model(str(medium / "initial_cross_attn_kv_producer.xml"),
                            str(medium / "initial_cross_attn_kv_producer.bin"))
    cross.reshape({"encoder_hidden_states": list(hidden.shape), "attention_mask": list(mask.shape)})
    cross = core.compile_model(cross, "CPU")
    stage("cross-infer")
    cache = cross({"encoder_hidden_states": hidden, "attention_mask": mask})
    cross_values = {name: np.asarray(cache[cross.output(name)])
                    for layer in range(48)
                    for kind in ("key", "value")
                    for name in (f"present.{layer}.encoder.{kind}",)}
    print(json.dumps({"cross_shape": list(next(iter(cross_values.values())).shape),
                      "cross_finite": all(np.isfinite(x).all() for x in cross_values.values()),
                      "cross_absmax": max(float(np.abs(x).max()) for x in cross_values.values())}), flush=True)
    stage("decoder-compile")
    decoder = core.read_model(str(medium / f"musicgen_decoder_{args.decoder}_int8.xml"),
                              str(medium / "musicgen_decoder_int8_combined.bin"))
    shapes = {"decoder_input_ids": [8, 1], "encoder_attention_mask": list(mask.shape),
              "encoder_hidden_states": list(hidden.shape)}
    shapes.update({f"past_key_values.{layer}.encoder.{kind}": list(value.shape)
                   for layer in range(48) for kind in ("key", "value")
                   for value in (cross_values[f"present.{layer}.encoder.{kind}"],)})
    decoder.reshape(shapes)
    decoder = core.compile_model(decoder, "CPU")
    request = decoder.create_infer_request()
    inputs = {"decoder_input_ids": np.full((8, 1), 2048, dtype=np.int64),
              "encoder_attention_mask": mask, "encoder_hidden_states": hidden}
    inputs.update({f"past_key_values.{layer}.encoder.{kind}":
                   cross_values[f"present.{layer}.encoder.{kind}"]
                   for layer in range(48) for kind in ("key", "value")})
    stage("decoder-infer-one-token")
    usable = False
    first_outputs = None
    for mask_value in (1, 0):
        for first_token in (2048, 0):
            if args.decoder == "stateful":
                request.reset_state()
            inputs["decoder_input_ids"].fill(first_token)
            inputs["encoder_attention_mask"].fill(mask_value)
            result = request.infer(inputs)
            logits = np.asarray(result[decoder.output("logits")]).copy()
            finite = np.isfinite(logits)
            print(json.dumps({"mask_value": mask_value, "first_token": first_token,
                              "prompt_tokens": int(ids.shape[1]), "logits_shape": list(logits.shape),
                              "logits_finite": int(finite.sum()), "logits_total": int(logits.size),
                              "logits_absmax": float(np.abs(logits[finite]).max()) if finite.any() else None,
                              "logits_median_abs": float(np.median(np.abs(logits[finite]))) if finite.any() else None}),
                  flush=True)
            usable |= bool(finite.all() and np.abs(logits).max() < 1e6)
            if (args.second_step or args.audio_output) and mask_value == 1 and first_token == 2048:
                first_outputs = {output.get_any_name(): np.asarray(result[output]).copy()
                                 for output in decoder.outputs}
                break
        if args.second_step or args.audio_output:
            break
    if not usable:
        raise RuntimeError("Medium decoder logits are unusable with tested start-token/mask inputs")
    if args.second_step or args.audio_output:
        if args.decoder != "nonkv":
            raise ValueError("Second-step probe starts from the non-cached decoder")
        del request, decoder
        import gc
        gc.collect()
        stage("cached-decoder-compile")
        cached = core.read_model(str(medium / "musicgen_decoder_int8.xml"),
                                 str(medium / "musicgen_decoder_int8_combined.bin"))
        cached_shapes = {"decoder_input_ids": [8, 1],
                         "encoder_attention_mask": list(mask.shape),
                         "encoder_hidden_states": list(hidden.shape),
                         "decoder_attention_mask": [2, -1] if args.audio_output else [2, 2],
                         "past_key_length_tens": [1]}
        cached_shapes.update({f"past_key_values.{layer}.encoder.{kind}": list(
            cross_values[f"present.{layer}.encoder.{kind}"].shape)
            for layer in range(48) for kind in ("key", "value")})
        cached_shapes.update({f"past_key_values.{layer}.decoder.{kind}": [2, 24, -1, 64]
                              if args.audio_output else list(
            first_outputs[f"present.{layer}.decoder.{kind}"].shape)
            for layer in range(48) for kind in ("key", "value")})
        cached.reshape(cached_shapes)
        cached = core.compile_model(cached, "CPU")
        if args.audio_output:
            rng = np.random.default_rng(42)
            token_count = args.seconds * 50
            pattern = delay_pattern(token_count + 4)
            ids_so_far = np.full((4, 1), 2048, np.int64)
            first_choice = choose_tokens(first_outputs["logits"].reshape(2, 4, 2048), 3.0, 250, rng)
            ids_so_far = np.concatenate((ids_so_far, first_choice[:, None]), axis=1)
            next_tokens = token_input(ids_so_far, pattern, 1).reshape(8, 1)[:, 0]
        else:
            next_tokens = np.argmax(first_outputs["logits"][:, -1, :], axis=-1).astype(np.int64)
        cached_inputs = {"decoder_input_ids": next_tokens[:, None],
                         "encoder_attention_mask": mask,
                         "encoder_hidden_states": hidden,
                         "decoder_attention_mask": np.ones((2, 2), np.int64),
                         "past_key_length_tens": np.array([1], np.int64)}
        cached_inputs.update({f"past_key_values.{layer}.{source}.{kind}":
                              (cross_values if source == "encoder" else first_outputs)[
                                  f"present.{layer}.{source}.{kind}"]
                              for layer in range(48) for source in ("encoder", "decoder")
                              for kind in ("key", "value")})
        stage("cached-decoder-infer-second-token")
        next_result = cached(cached_inputs)
        next_logits = np.asarray(next_result[cached.output("logits")])
        print(json.dumps({"second_logits_shape": list(next_logits.shape),
                          "second_finite": bool(np.isfinite(next_logits).all()),
                          "second_absmax": float(np.abs(next_logits).max())}), flush=True)
        if not np.isfinite(next_logits).all() or np.abs(next_logits).max() >= 1e6:
            raise RuntimeError("Medium cached decoder second-token logits are unusable")
        if args.audio_output:
            cache_outputs = {output.get_any_name(): np.asarray(next_result[output]).copy()
                             for output in cached.outputs}
            for index in range(1, token_count + 3):
                choice = choose_tokens(cache_outputs["logits"].reshape(2, 4, 2048), 3.0, 250, rng)
                ids_so_far = np.concatenate((ids_so_far, choice[:, None]), axis=1)
                if index == token_count + 2:
                    break
                length = ids_so_far.shape[1] - 1
                cached_inputs["decoder_input_ids"] = token_input(ids_so_far, pattern, length).reshape(8, 1)
                cached_inputs["decoder_attention_mask"] = np.ones((2, length + 1), np.int64)
                cached_inputs["past_key_length_tens"] = np.array([length], np.int64)
                cached_inputs.update({f"past_key_values.{layer}.decoder.{kind}":
                                      cache_outputs[f"present.{layer}.decoder.{kind}"]
                                      for layer in range(48) for kind in ("key", "value")})
                following = cached(cached_inputs)
                cache_outputs = {output.get_any_name(): np.asarray(following[output]).copy()
                                 for output in cached.outputs}
                if index % 5 == 0:
                    print(f"stage=medium-token token={index + 1}/{token_count + 3}", flush=True)
            final = np.where(pattern[:, :ids_so_far.shape[1]] == -1,
                             ids_so_far, pattern[:, :ids_so_far.shape[1]])
            codes = [row[row != 2048] for row in final]
            if {len(row) for row in codes} != {token_count}:
                raise RuntimeError(f"Invalid Medium audio code lengths: {[len(x) for x in codes]}")
            audio_ids = np.stack(codes)[None, None].astype(np.int64)
            args.audio_output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.audio_output.with_suffix(".codes.npz"), audio_ids=audio_ids)
            decode_audio(core, shared, audio_ids, args.audio_output)
            stage("medium-audio-complete")


if __name__ == "__main__":
    main()
