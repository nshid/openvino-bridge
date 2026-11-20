# Effect status

Audacity 3's `mod-openvino` DLL cannot be loaded by Audacity 4. Each effect
needs its own Audacity 4 adapter, model worker, progress and cancellation
handling, and output validation.

| Effect | Current work | Next validation |
| --- | --- | --- |
| AudioSR Basic and Speech | Audacity 4 adapter and Windows inference; Basic completed a 100-step full-song WSL DirectML CLI run | Linux GPU listening, full-song Audacity effect run, and clean installation |
| DenseUNet noise suppression | Short standalone CPU pilot in `effects/noise_suppression/` | Speech-with-noise quality and latency |
| HTDemucs music separation | Asset inventory only | Standalone worker |
| Whisper transcription | Asset inventory only | Standalone worker and label output |
| Music generation | Asset inventory only | Standalone worker and output checks |

`python ov_bridge.py --config <local-config> diagnostics` reports model asset
presence. Presence does not establish that inference works. Add one effect at
a time under `effects/`, test its worker on a short fixture, then register its
Audacity adapter in `audacity4-native/manifest.json`. Keep model weights and
private recordings out of Git.
