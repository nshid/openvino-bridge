# Audacity 4 effect porting status

The Audacity 3 `mod-openvino` DLL is not an Audacity 4 extension. The current Audacity 4 Bridge registers only Super Resolution. The model files for the other effects are installed locally, but the Bridge must implement each effect's audio I/O, inference, progress/cancellation, and output import before registering it in `audacity4-native/manifest.json`.

| Effect | Installed asset check | Audacity 4 adapter | Inference / listening test |
| --- | --- | --- | --- |
| Noise suppression (DenseUNet) | Passed locally | Isolated CPU pilot added; Audacity adapter pending | Three-second stereo CPU inference completed in 41.281 s; quality and Audacity 3 equivalence pending |
| Music separation (HTDemucs) | Passed locally | Pending | Pending |
| Whisper transcription (base) | Passed locally | Pending | Pending |
| Music generation (mono) | Passed locally | Pending | Pending |

Run `ov_bridge.py --config <local-config> diagnostics` to refresh the read-only asset inventory. Its `assets_present` result does not imply device compatibility, correct inference, or Audacity 4 support. `tests/test_openvino_effect_assets.py` tests the inventory logic with temporary fixtures.

The first isolated DenseUNet pilot is `denseunet_noise_probe.py`. It accepts at most five seconds of mono or stereo audio, runs on CPU, writes a **new** 24-bit WAV, and does not touch the installed extension. The installed OpenVINO runtime completed a three-second stereo music smoke test on October 27, 2026. Output length/rate/channels were correct, with no clipping or non-finite samples. However, its RMS was about 26.7 dB below the music input and cross-correlation suggested approximately 24 ms latency. A speech-noise model may suppress music aggressively; this does **not** validate sound quality or establish equivalence with the Audacity 3 effect. Use a speech-with-noise fixture for the next quality test.

For a functional smoke test on a saved WAV, supply `--input`, `--output`, `--model-root`, `--start-seconds 0`, and `--duration-seconds 3`. Only the selected three seconds are read. The output must not exist already. This is an inference test, not a recommendation to denoise a music master.

Port one effect at a time. First implement a standalone model worker and tests against a short fixture; verify the result and failure/cancellation behavior; then connect a native Audacity 4 effect that adds a new track or (for transcription) a label track. Keep model files and the upstream Intel checkout out of this repo. Noise suppression is suitable for a speech test fixture, not an automatic mastering step on music. For Whisper, confirm the existing model's distribution terms before packaging. Music generation needs a separate user workflow and output validation, not a hidden processing stage.

The installer is not yet portable. The existing `install_eta_update.ps1` is a local development updater tied to the tested workstation. A later installer should let users select models and precision where applicable, verify hashes and disk space, and leave existing Audacity configurations recoverable. Do not distribute the current updater as a general installer.

Before any public push: replace machine-specific documentation/configuration examples, choose and verify licenses for our code and derivative work, review every staged file for personal paths and proprietary audio, run the unit and native-extension tests on a clean checkout, and test installation and uninstallation on a separate machine.
