# Effect status

Audacity 3's `mod-openvino` DLL cannot be loaded by Audacity 4. Each effect
needs its own Audacity 4 adapter, model worker, progress and cancellation
handling, and output validation.

| Effect | Current work | Next validation |
| --- | --- | --- |
| AudioSR Basic and Speech | Audacity 4 adapter and Windows inference; Basic completed a 100-step full-song WSL DirectML CLI run with a positive listening review | Full-song Audacity effect run, native Linux GPU test, and clean installation |
| DeepFilterNet3 noise suppression | Short synthetic OpenVINO CPU inference and short Windows and WSL Audacity 4 CPU jobs completed; outputs passed listening review | Validate Intel GPU hardware; review more speech recordings |
| DenseUNet noise suppression | Short standalone CPU pilot in `effects/noise_suppression/` with patch/state and WAV tests | Keep as an isolated legacy comparison |
| HTDemucs music separation | Standalone worker and tensor shape probe added; bounded CPU trial did not finish; AMD OpenVINO GPU returned nonfinite model output; ONNX DirectML session failed to initialize | Establish a finite four-stem model run, then add the Audacity 4 adapter |
| Whisper transcription | Asset inventory only | Standalone worker and label output |
| Music generation | Asset inventory only | Standalone worker and output checks |

`python ov_bridge.py --config <local-config> diagnostics` reports model asset
presence. Presence does not establish that inference works. Add one effect at
a time under `effects/`, test its worker on a short fixture, then register its
Audacity adapter in `audacity4-native/manifest.json`. Keep model weights and
private recordings out of Git. HTDemucs is the next adapter target. Its model
uses a fixed 44.1 kHz stereo front end and returns four stems; see
[music separation](music_separation.md). The existing DenseUNet patch/state
pilot remains a separate legacy comparison.
