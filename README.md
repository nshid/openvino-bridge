# OpenVINO Bridge for Audacity 4 (local development)

An independent Audacity 4 bridge for OpenVINO audio effects. This is a development
repository; there is no supported installer or release asset yet. Intel's Audacity 3
plugin packages do not install this Audacity 4 extension.

## Official projects and downloads

- [Audacity 4 for Windows](https://www.audacityteam.org/download/windows/) — the
  official page offers the x86_64 MSI installer and x86_64 portable archive.
  The current bridge has only been exercised on the development machine; the
  portable archive has not yet been validated with this extension.
- [Audacity downloads for other platforms](https://www.audacityteam.org/download/).
- [Intel's OpenVINO AI plugins for Audacity](https://github.com/intel/openvino-plugins-ai-audacity)
  and [their releases](https://github.com/intel/openvino-plugins-ai-audacity/releases)
  — upstream reference; the published packages target Audacity 3.
- [Official OpenVINO installation guide](https://docs.openvino.ai/2026/get-started/install-openvino.html)
  and [OpenVINO source](https://github.com/openvinotoolkit/openvino).
- [Original AudioSR project](https://github.com/haoheliu/versatile_audio_super_resolution)
  — the model and algorithm upstream of Intel's AudioSR port.

## This bridge

- [Effect status and porting plan](EFFECT_PORTING.md)
- [Packaging and Windows/Linux release plan](PACKAGING.md)
- [Linux x86_64 development build and test guide](LINUX.md)
- [Test suite and commands](tests/README.md)
- [Usage overview](docs/Usage.md) and [current development details](audacity4-native/README.md)
- [Contributing](CONTRIBUTING.md) — issues and pull requests are welcome.
- [Releases](https://github.com/nshid/openvino-bridge/releases) — installer assets
  will appear here after validation; none are published yet.
- [Wiki](https://github.com/nshid/openvino-bridge/wiki) — planned if the
  repository's GitHub plan supports a private wiki. The same guidance will
  remain in [versioned documentation](docs/Home.md).

The current native extension registers **OpenVINO Super Resolution** with Basic
and Speech AudioSR choices. On Windows, Basic has FP32/FP16 selection, optional
DirectML stages, CPU fallbacks, and bounded model reuse. The Linux development
port uses the installed default precision on OpenVINO CPU. Intel OpenVINO GPU
and experimental NVIDIA CUDA / AMD ROCm upstream PyTorch routes are available
for hardware testing; see [Linux setup](LINUX.md). Noise suppression, music
separation, Whisper transcription, and music generation are planned and are
not yet registered in Audacity 4. The former HP-codecX Music pilot remains an
offline experiment after audible artifacts in a full-band music test.

For a CLI development starting point, copy
[bridge_config.template.json](bridge_config.template.json) to a local
`bridge_config.json` and replace the placeholder paths. The local updater and
existing workstation configuration are not general-purpose installers.
