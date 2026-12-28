# OpenVINO Bridge for Audacity 4

OpenVINO Bridge is an independent Audacity 4 extension project for Windows,
Linux, and macOS. It has adapters for AudioSR super resolution, DeepFilterNet3 noise
suppression, HTDemucs music separation, Whisper transcription, and MusicGen.
The v1.0.0 release brings Windows, Linux, and macOS installers together.
This versioned page is the source for the GitHub wiki Home page.

## Start here

- [Project overview and support matrix](https://github.com/nshid/openvino-bridge/blob/main/README.md)
- [Development bundle installation](https://github.com/nshid/openvino-bridge/blob/main/docs/install_bundle.md)
- [Linux setup](https://github.com/nshid/openvino-bridge/blob/main/docs/linux.md)
- [Mac installer and model choices](https://github.com/nshid/openvino-bridge/blob/main/docs/macos_installer.md)
- [AudioSR usage](https://github.com/nshid/openvino-bridge/blob/main/docs/Usage.md)
- [Noise suppression](https://github.com/nshid/openvino-bridge/blob/main/docs/noise_suppression.md)
- [Music separation](https://github.com/nshid/openvino-bridge/blob/main/docs/music_separation.md)
- [Whisper transcription](https://github.com/nshid/openvino-bridge/blob/main/docs/transcription.md)
- [Music generation](https://github.com/nshid/openvino-bridge/blob/main/docs/music_generation.md)
- [Packaging and release criteria](https://github.com/nshid/openvino-bridge/blob/main/docs/packaging.md)
- [Source notes](https://github.com/nshid/openvino-bridge/blob/main/docs/source_release_notes.md)
- [Release packages and tested systems](https://github.com/nshid/openvino-bridge/blob/main/docs/release_v1.0.0.md)
- [Windows, Linux, and Mac installers](https://github.com/nshid/openvino-bridge/releases/tag/v1.0.0)

## Current validation

Audacity 4 adapters have completed selected Windows and Ubuntu WSL 2 tests.
MusicGen completed a 300-second mono CPU output on Windows and a 60-second
stereo AMD GPU output in Audacity 4 on each tested OS route. WSL 2 AMD GPU
runs use the Windows driver and do not establish native Linux AMD GPU support.
Check the README for per-effect device status before installing.

## Installer status

The v1.0.0 release includes a Windows x64 EXE, Linux x86_64 DEB, RPM, and
portable archive, plus a Mac Universal PKG. The Mac package offers all five
effects with CPU model choices. The v1.0.0 package installed DeepFilterNet3
on Apple Silicon; the preceding v0.1.1 worker passed a one-second CPU job. The other Mac model
choices need GUI inference and listening tests. Models and Python dependencies
download during setup. Native Linux GPU routes and Intel Mac inference need
broader validation. Read the
[v1.0.0 release notes](https://github.com/nshid/openvino-bridge/blob/main/docs/release_v1.0.0.md)
before installing.

## Support

Support development through [Buy Me a Coffee](https://buymeacoffee.com/nshidbaby)
or visit [Darkhorse AI Music](https://www.youtube.com/@darkhorseaimusic) on
YouTube.
