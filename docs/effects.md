# Effect status

Audacity 3's `mod-openvino` DLL cannot be loaded by Audacity 4. Each effect
needs its own Audacity 4 adapter, model worker, progress and cancellation
handling, and output validation.

| Effect | Current work | Next validation |
| --- | --- | --- |
| AudioSR Basic and Speech | Audacity 4 adapter and Windows inference; Basic completed a 100-step full-song WSL DirectML CLI run with a positive listening review | Full-song Audacity effect run, native Linux GPU test, and clean installation |
| DeepFilterNet3 noise suppression | OpenVINO CPU worker completed a short synthetic inference; Audacity 4 adapter and Linux installer integration under test | Validate speech quality and the native Audacity effect on Windows and Linux; test Intel GPU hardware |
| DenseUNet noise suppression | Short standalone CPU pilot in `effects/noise_suppression/` with patch/state and WAV tests | Keep as an isolated legacy comparison |
| HTDemucs music separation | Asset inventory only | Standalone worker |
| Whisper transcription | Asset inventory only | Standalone worker and label output |
| Music generation | Asset inventory only | Standalone worker and output checks |

`python ov_bridge.py --config <local-config> diagnostics` reports model asset
presence. Presence does not establish that inference works. Add one effect at
a time under `effects/`, test its worker on a short fixture, then register its
Audacity adapter in `audacity4-native/manifest.json`. Keep model weights and
private recordings out of Git. [DeepFilterNet3 noise suppression](https://github.com/nshid/openvino-bridge/issues/1)
is the next adapter target. Follow Intel's encoder, ERB decoder, and DF decoder
pipeline while adding progress, cancellation, and output checks to the
Audacity 4 workflow. The existing DenseUNet patch/state pilot is a separate
legacy comparison, not the DeepFilterNet3 implementation.
