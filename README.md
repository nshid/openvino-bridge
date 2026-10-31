# OpenVINO Bridge for Audacity 4

An independent project bringing OpenVINO audio effects to Audacity 4. This
private repository is in development; [Releases](https://github.com/nshid/openvino-bridge/releases)
will contain installers after clean-machine testing.

| Effect | Status |
| --- | --- |
| Super Resolution (AudioSR Basic and Speech) | Audacity 4 adapter available |
| Noise suppression (DenseUNet) | Standalone pilot; adapter pending |
| Music separation (HTDemucs) | Planned |
| Whisper transcription | Planned |
| Music generation | Planned |

`audacity4-native/` contains the Audacity extension, `effects/` contains model
workers by effect, `tests/` contains automated checks, and `docs/` contains
setup and development guidance. Isolated trials live in `experiments/`.
Workstation-specific scripts and job data are excluded from Git.

See [usage](docs/Usage.md), [Linux development setup](docs/linux.md),
[effect status](docs/effects.md), and [contributing](CONTRIBUTING.md).
The Windows installer and both platform release packages remain planned.

Official sources: [Audacity downloads](https://www.audacityteam.org/download/)
(including Windows installer and portable builds),
[Intel's OpenVINO Audacity plugin](https://github.com/intel/openvino-plugins-ai-audacity),
[OpenVINO](https://github.com/openvinotoolkit/openvino), and
[AudioSR](https://github.com/haoheliu/versatile_audio_super_resolution).
