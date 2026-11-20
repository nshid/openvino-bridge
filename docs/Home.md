# OpenVINO Bridge for Audacity 4

This page is the source for the GitHub wiki home page. The versioned files in
`docs/` remain the source for usage documentation.

- [Usage overview](https://github.com/nshid/openvino-bridge/blob/main/docs/Usage.md)
- [Effect porting status](https://github.com/nshid/openvino-bridge/blob/main/docs/effects.md)
- [Release and installer plan](https://github.com/nshid/openvino-bridge/blob/main/docs/packaging.md)
- [Contributing and pull requests](https://github.com/nshid/openvino-bridge/blob/main/CONTRIBUTING.md)
- [Linux WSL DirectML full-song test](https://github.com/nshid/openvino-bridge/blob/main/docs/linux.md#full-song-wsl-directml-basic-check)

The bridge currently provides Super Resolution with the AudioSR Basic and Speech
models. Noise suppression, music separation, Whisper transcription, and music
generation are planned but are not registered Audacity 4 effects yet. The next
adapter target is DeepFilterNet3 noise suppression; the DenseUNet pilot is a
legacy comparison.

Support development through [Buy Me a Coffee](https://buymeacoffee.com/nshidbaby)
or visit [Darkhorse AI Music](https://www.youtube.com/@darkhorseaimusic) on
YouTube.
