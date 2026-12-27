# OpenVINO Bridge for Audacity 4

OpenVINO Bridge is an independent Audacity 4 extension project for Windows and
Linux. It has adapters for AudioSR super resolution, DeepFilterNet3 noise
suppression, HTDemucs music separation, Whisper transcription, and MusicGen.
This versioned page is the source for the GitHub wiki Home page.

## Start here

- [Project overview and support matrix](https://github.com/nshid/openvino-bridge/blob/main/README.md)
- [Development bundle installation](https://github.com/nshid/openvino-bridge/blob/main/docs/install_bundle.md)
- [Linux setup](https://github.com/nshid/openvino-bridge/blob/main/docs/linux.md)
- [AudioSR usage](https://github.com/nshid/openvino-bridge/blob/main/docs/Usage.md)
- [Noise suppression](https://github.com/nshid/openvino-bridge/blob/main/docs/noise_suppression.md)
- [Music separation](https://github.com/nshid/openvino-bridge/blob/main/docs/music_separation.md)
- [Whisper transcription](https://github.com/nshid/openvino-bridge/blob/main/docs/transcription.md)
- [Music generation](https://github.com/nshid/openvino-bridge/blob/main/docs/music_generation.md)
- [Packaging and release criteria](https://github.com/nshid/openvino-bridge/blob/main/docs/packaging.md)
- [Source release candidate notes](https://github.com/nshid/openvino-bridge/blob/main/docs/source_release_notes.md)
- [Installer prerelease and tested systems](https://github.com/nshid/openvino-bridge/blob/main/docs/installer_release_notes.md)
- [Installer downloads](https://github.com/nshid/openvino-bridge/releases/tag/v0.1.0-rc63)

## Current validation

Audacity 4 adapters have completed selected Windows and Ubuntu WSL 2 tests.
MusicGen completed a 300-second mono CPU output on Windows and a 60-second
stereo AMD GPU output in Audacity 4 on each tested OS route. WSL 2 AMD GPU
runs use the Windows driver and do not establish native Linux AMD GPU support.
Check the README for per-effect device status before installing.

## Installer status

The RC63 Windows x64 EXE and Linux x86_64 DEB, RPM, and portable archive are
early candidates. Representative installation, removal, and short effect
checks passed on Windows 10/11, Ubuntu 24.04, and Fedora 45. Models and Python
dependencies download during setup. Native Linux GPU routes and optional
models beyond the tested combinations still need broader validation. Read the
[release notes](https://github.com/nshid/openvino-bridge/blob/main/docs/installer_release_notes.md)
before installing. RC63's AudioSR Intel GPU route can fall back to CPU on
HD Graphics 620; a source fix passed a one-second GPU worker check after that
release and awaits a new installer candidate. macOS is not packaged in this
release.

## Support

Support development through [Buy Me a Coffee](https://buymeacoffee.com/nshidbaby)
or visit [Darkhorse AI Music](https://www.youtube.com/@darkhorseaimusic) on
YouTube.
