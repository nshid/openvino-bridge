# macOS installer

The [v1.1.0 Universal package](https://github.com/nshid/openvino-bridge-audacity/releases/tag/v1.1.0)
offers model choices for all five Audacity 4 bridge effects. It contains
both Apple Silicon and Intel Mac native libraries. Audacity 4 must be installed
in `/Applications/Audacity 4.app` or `~/Applications/Audacity 4.app` and closed
before setup. Choose **Customize** in macOS Installer to select the models.

| Effect | Installer choices |
| --- | --- |
| Audio super resolution | Basic, Speech |
| Noise suppression | DeepFilterNet2, DeepFilterNet3, DenseUNet; Apple GPU for DeepFilterNet3 on Apple Silicon |
| Music separation | HTDemucs |
| Whisper transcription | Base, Small, Small English, Medium, Large v1, Large v2, Large v3; optional returning-speaker matching with Small English |
| Music generation | Small mono, Small stereo |

Multiple Whisper models can be selected together. MusicGen mono and stereo
can also be selected together. Setup downloads the selected model files and
Python dependencies; the package is not an offline model bundle. The sizes in
Installer's right column estimate model disk space. Shared AudioSR and MusicGen
assets can be reused when both corresponding choices are selected, so the
column sum may overestimate their combined download. Python dependencies and
download cache require additional space.

The Mac package offers Apple GPU inference for DeepFilterNet3 only. Select
DeepFilterNet3 and **Apple GPU (DeepFilterNet3)** together. The separate
PyTorch checkpoint and inference environment are downloaded during setup.
The other Mac effects use CPU. AMD DirectML FP16/FP32 choices apply to Windows
and WSL 2.

## Validation

On Apple Silicon, the v1.1.0 package displayed the model choices and
installed DeepFilterNet3 with its Apple GPU option. The GPU choice receipt
reports version 1.1.0. Both CPU and Apple GPU processed a four-second WAV
using the packaged extension, and a short Audacity 4 GUI GPU job completed.
Automated checks verified that each installer choice maps to an effect and
selected model, including stereo-only MusicGen and speaker-matching rules.
The other Mac model choices and Intel Mac inference have not yet completed
Audacity 4 GUI or listening tests. Windows and Linux validation is documented
in the [v1.1.0 release notes](release_v1.1.0.md).

## Removal

The source archive includes `audacity4-native/uninstall_package_macos.sh`.
Run it with `--dry-run` to preview the five effect directories and package
payload it would remove. Running it with `sudo` removes the bridge extensions
and package receipts; downloaded models and runtime remain unless
`--purge-runtime` is explicitly added. The dry-run path was checked for v0.1.1;
full removal and reinstall were not exercised on the Apple Silicon test system.

The package is unsigned. Verify its SHA-256 against the release checksum file
before opening it. macOS may require local approval to open the package.
