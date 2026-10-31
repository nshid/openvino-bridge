# Audacity 4 native OpenVINO Bridge extension

This directory contains a development build of the Audacity 4 native extension. It is not a portable installer. The Windows updater in this directory is specific to the development workstation; do not use it to install the bridge on another computer.

## Current effect

Select one mono or stereo track and a nonzero time range, then use **Effect > Extension > OpenVINO Bridge > OpenVINO Super Resolution**. The bridge adds a new AudioSR track at the selected start position; it does not replace the source track. Only Super Resolution is registered so far.

The effect offers Intel's **Basic** and **Speech** models. Basic accepts general audio, including music. On Windows, Basic offers FP32 and FP16 when the corresponding DirectML models are installed; FP32 is listed first. The Linux development port uses the installed OpenVINO CPU model and default precision for both choices. Processing presets provide 2, 20, 50, 75, or 100 diffusion steps, plus a custom 1–100 value. Listening (50) is the default. The dialog also exposes per-window output RMS matching (on by default), seed (42), and guidance scale (3.5 by default).

AudioSR can add unwanted texture to some recordings. Compare the output track with the source before using it in a final master. A 2.6 guidance trial sounded smoother on one music passage; this does not establish a universal music setting. The previous HP-codecX Music pilot was removed from the effect after audible rattle in a full-band music test.

## Development and testing

The extension uses a Windows native DLL or a Linux x86_64 shared library with an external Python worker. Source files are in `native/` and `effects/`; `manifest.json` registers the effect. `build.ps1` builds against the local Windows Audacity 4 SDK. `build_linux.sh` builds the Linux library and `install_linux.sh` prepares a development install. The test files in this directory check the native handoff, precision choices, ETA, and resume behavior. The bridge runner and model workers live in the repository root.

The Windows build has been tested on the development workstation with Audacity 4, DirectML FP32/FP16 Basic inference, and CPU fallbacks. The Linux source port has not yet been built or tested in Audacity on Linux; its first test uses OpenVINO CPU. See [LINUX.md](../LINUX.md), [PACKAGING.md](../PACKAGING.md), and [EFFECT_PORTING.md](../EFFECT_PORTING.md).

Do not publish model weights, local configuration, job logs, audio fixtures, or the workstation-specific updater as a general installer. Official upstream and download links are in the [repository README](../README.md).
