# Music generation development

The MusicGen bridge is in the standalone validation stage. It does not yet
register an Audacity 4 effect or produce audio. The first target is a five
second mono text-to-music job on CPU. Continuation, stereo, and GPU device
choices require separate validation.

## Installed model graph

The installed OpenVINO model package supplies these stages for the five
second mono route:

| Order | Stage | Model | Interface check |
| --- | --- | --- | --- |
| 1 | Prompt tokenization | `musicgen-small-tokenizer.xml` | 1 input, 2 outputs |
| 2 | Text encoding | `t5.xml` | 1 input, 1 output |
| 3 | Encoder projection | `mono/enc_to_dec_proj.xml` | 1 input, 1 output |
| 4 | Token embedding | `mono/embed_tokens.xml` | 1 input, 1 output |
| 5 | Initial cross-attention cache | `mono/initial_cross_attn_kv_producer.xml` | 1 input, 48 outputs |
| 6 | First autoregressive decoder call | `mono/musicgen_decoder_static0_5s.xml` | 51 inputs, 49 outputs |
| 7 | Subsequent decoder calls | `mono/musicgen_decoder_static.xml` | 99 inputs, 49 outputs |
| 8 | Token logits | `mono/lm_heads.xml` | 1 input, 1 output |
| 9 | Audio token decoding | `encodec_5s.xml` | 1 input, 1 output |

This is an asset and interface inventory, **not** a successful inference
test. In particular, the worker still needs cache ordering, token sampling,
classifier-free guidance, stopping logic, output validation, and cancellation.
The model files and weights remain outside Git.

Run the structural probe against an installed model package:

```powershell
python tests/probe_musicgen_assets.py `
  --model-root '<path-to-musicgen-models>' `
  --variant mono --seconds 5 `
  --report trial-output/musicgen_mono_5s_inventory.json
```

The probe parses each IR, reports every input and output shape, and verifies
that constant weight offsets fit the corresponding binary. On the installed
package all nine stages and weight ranges passed. The report lives in the
ignored trial output directory.

## Runtime dependency found

The tokenizer IR has a `SentencepieceTokenizer` layer in an extension opset.
The available OpenVINO Python runtime could not read it without a compatible
tokenizer extension. A tokenizer DLL from an older Audacity installation was
found, but the runtime could not load it (Windows error 126). The standalone
worker must use a matching OpenVINO tokenizer extension or a verified
equivalent tokenizer before attempting generation. It must not silently
substitute different token IDs.

Intel's [Music Generation feature documentation](https://github.com/intel/openvino-plugins-ai-audacity/blob/main/doc/feature_doc/music_generation/README.md)
describes text generation and continuation. The upstream
[MusicGen implementation](https://github.com/intel/openvino-plugins-ai-audacity/tree/main/mod-openvino/musicgen)
is the reference for cache layout and sampling behavior.
