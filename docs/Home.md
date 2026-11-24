# OpenVINO Bridge for Audacity 4

OpenVINO Bridge is an independent Audacity 4 extension project for Windows and
Linux. It has adapters for AudioSR super resolution, DeepFilterNet3 noise
suppression, HTDemucs music separation, Whisper transcription, and mono
MusicGen. This versioned page is the source for the GitHub wiki Home page.
Publish it when wiki access is available.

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

## Current validation

Audacity 4 adapters have completed Windows and Ubuntu WSL 2 tests. MusicGen is
CPU only; its dialog accepts up to 300 seconds, while the longest completed
continuation test is 21 seconds under Ubuntu WSL 2. That test crossed the
20-second segment boundary, and a listener reported a seamless join. WSL 2
AMD GPU runs use the Windows driver and do not establish native Linux AMD GPU
support. Check the README for per-effect device status before installing.

## Support

Support development through [Buy Me a Coffee](https://buymeacoffee.com/nshidbaby)
or visit [Darkhorse AI Music](https://www.youtube.com/@darkhorseaimusic) on
YouTube.
