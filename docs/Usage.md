# Usage overview

This is a development build, not a downloadable installer. The
[Releases](https://github.com/nshid/openvino-bridge/releases) page will host
Windows and Linux packages only after they have been built and tested. Intel's
Audacity 3 plugin installer is not an Audacity 4 installer.

The current Audacity 4 effect is **OpenVINO Super Resolution**. Select audio,
open the effect, choose **Basic** for general audio (including music) or
**Speech** for voice, and select the processing steps. Basic supports FP32 and
FP16 where both models were installed. The **Match source RMS** checkbox is
checked by default on Windows and Linux. It matches each output channel and
model window to the source level before crossfading; uncheck it to retain the
model's raw output level. The dialog also exposes seed and guidance scale;
3.5 is the Intel guidance default. A 2.6 guidance
trial sounded smoother on one music passage, but this is not a general preset.

AudioSR may add unwanted texture to music or heavily distorted sources. Listen
to the new track against the original before using it for a final master. See
[the effect's development guide](../audacity4-native/README.md) for current
limitations and [the effect status](effects.md) for the other effects.

Official downloads and upstream project links are listed in the
[README](../README.md).
