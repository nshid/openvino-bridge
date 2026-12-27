# Model variant status

The private Audacity 4 setup candidate downloads selected model assets when
they are missing and reuses existing files. Some AMD DirectML assets are
supplied separately. A successful native handoff test does not establish GUI
or listening quality for a new variant.

| Variant | Current state | Validation still needed |
| --- | --- | --- |
| DeepFilterNet3 | Audacity 4 CPU route, listening test, and four-second Windows/Linux bridge A/B passed. On Intel HD Graphics 620, OpenVINO 2026.4.1 failed GPU compilation on `GRUSequence` layout in both default and FP32 precision. The Audacity 3 bundled OpenVINO 2024.6.0 compiled all three stages with the same model files, but a four-second GPU worker job exceeded a 240-second bound; its CPU counterpart completed in eight seconds. | Profile the GPU inference stage or test another Intel GPU; use CPU for this model on HD Graphics 620. |
| DeepFilterNet2 | Corrected masked-spectrum and alpha path; isolated 5-second stereo CPU inference and four-second Windows/Linux bridge A/B completed; listening review passed | Audacity 4 GUI selection |
| DenseUNet | Corrected 384-sample output delay; isolated 5-second stereo, 6-second mono bridge, and four-second Windows/Linux bridge A/B completed; listening review passed | Audacity 4 GUI selection, longer audio |
| Whisper Base | Existing Audacity 4 transcription route | Broader speech accuracy benchmark |
| Whisper Small | Optional Windows/Linux setup route accepts the external `ggml-small.bin` model; Windows worker inference smoke test passed | Install and run the model in Audacity 4; weights are not included |
| Whisper Small English | Isolated transcription on the same 16-second speech clip completed; packaged Windows setup selected the Small English tinydiarize weights; Windows worker inference smoke test passed | Audacity 4 GUI after selecting it, labeled accuracy benchmark |
| Whisper Medium | Optional Windows/Linux setup route accepts the external GGML file; Windows worker inference smoke test passed | Install and run in Audacity 4, measure accuracy and runtime; weights are not included |
| Whisper Large v1/v2/v3 | Optional Windows/Linux setup choices accept external GGML files; Windows Large v1/v2/v3 worker inference passed | Run Audacity 4 GUI jobs; measure accuracy and runtime. Speaker labels require Small English tinydiarize |
| MusicGen Small mono/stereo | Windows and WSL 2 AMD DirectML routes tested; five-second stereo Intel OpenVINO GPU job in Audacity 4 completed and passed listening review | More prompts, independent machines, and native Linux GPU testing |
| MusicGen Medium Mono | External INT8 weights checksum verified; non-cached then cached decoder generated finite one-, five-, and 20-second mono WAVs at 32 kHz. The 20-second first segment took about 376 seconds on the test CPU. The stateful variant produced unusable logits. Kept out of setup. | Listening review, continuation beyond 20 seconds, production integration, installer selection, and Windows/Linux GUI validation |
| MusicGen Large | No published compatible OpenVINO IR assets were found in the Intel model repository; not exposed | Convert and validate model assets, then perform bounded inference and listening tests on suitable hardware |

Intel's [OpenVINO MusicGen model repository](https://huggingface.co/Intel/musicgen-static-openvino/tree/main)
now lists a Medium mono model. Its 48-layer decoder has 197 inputs and a
different interface from the Small worker's 24-layer decoder. The external
INT8 weight hash matched the publisher's SHA-256. The bounded probe is in
`tests/probe_musicgen_medium.py`. The bounded WAVs establish first-segment
decoder compatibility, not longer-form quality. Setup does not offer Medium
as a working model.
The published Medium assets use CC-BY-NC-4.0, so they are not bundled with
the GPL-licensed bridge.

The corrected DeepFilterNet2 output had RMS 0.03974 against the shared source's
0.05198; the previous diagnostic run used DeepFilterNet3's filtering order and
is invalid for listening comparison. DenseUNet's aligned output had RMSE 0.01191
against the source, versus 0.07787 before delay correction. These metrics
check alignment and levels, not perceptual quality.

A second A/B set used the same four-second, 8 kHz mono speech source for all
three denoisers. The direct CPU workers produced finite, four-second outputs
without clipping. Each installed Windows bridge job also succeeded and its WAV
was byte-for-byte identical to the direct worker result. The installed Linux
bridge completed all three jobs sequentially on the same input. Each Linux WAV
was byte-for-byte identical to its Windows counterpart, with cross-OS RMSE of
zero. Equal-RMS listening copies are kept separately from raw outputs. This
establishes parity for this CPU input, not for every device or recording.

[OpenAI's Whisper model table](https://github.com/openai/whisper/blob/main/README.md)
describes the accuracy, memory, and speed tradeoffs of larger Whisper models.
[Meta's MusicGen documentation](https://github.com/facebookresearch/audiocraft/blob/main/docs/MUSICGEN.md)
recommends medium as a quality and compute balance and notes its substantial
memory requirement. The
[Audacity 3 OpenVINO installer](https://github.com/intel/openvino-plugins-ai-audacity/blob/main/tools/windows/audacity_ai_plugins.iss)
offers MusicGen Small mono and stereo only. Its larger Whisper options do not
imply that the Audacity 4 bridge has validated those variants.
