# Audacity 4 installer design

The source ZIP and tar.gz are test artifacts. Private EXE, DEB, and RPM setup
candidates are built by the scripts in `audacity4-native/package`; their
per-user setup flow is described in `docs/audacity4_setup_candidate.md`. The release installers should
present the same effect and model choices on Windows and Linux, while installing
extensions into the current user's Audacity 4 profile. They should not modify
Audacity itself.

## Package formats

- Windows: an Inno Setup EXE with a component page, following the packaging
  approach in [Intel's Audacity 3 installer source](https://github.com/intel/openvino-plugins-ai-audacity/blob/main/tools/windows/audacity_ai_plugins.iss). Include prebuilt
  Audacity 4 native libraries so end users do not need Visual Studio.
- Ubuntu and Debian: a DEB containing the installer payload and a per-user
  setup command. The package's root installation step must not write to a
  particular user's home directory. The setup command should present the
  effect and model choices, then install into that user's Audacity profile.
- RPM is built as a private candidate. It still needs installation and Audacity
  inference testing on a native RPM distribution before release.
- Portable Linux: provide an x86_64 AppImage setup launcher and a portable
  tar.gz bundle alongside DEB/RPM. Both should use the same per-user setup
  payload and effect/model choices. The tar.gz entry point must work without
  a graphical desktop. Document AppImage extraction for systems without FUSE.
  Test fresh install, upgrade, cancellation, and removal before release.

## Choices and prerequisites

The setup flow needs independent effect selections for AudioSR, noise
suppression, music separation, transcription, and MusicGen. Detect Audacity 4,
available devices, Python runtime, model locations, and free space before
installing. Keep model weights outside the application package unless their
redistribution terms have been reviewed. If the installer downloads a model,
pin its version and verify its hash.

Show precision choices only where the selected effect has matching validated
assets. AudioSR has FP16/FP32 diffusion choices in its menu. The installed
MusicGen package exposes mono and stereo models, while Intel's Audacity 3
installer describes FP16 and INT8 MusicGen variants. An FP32 MusicGen option
must not be shown without an FP32 model and inference test. GPU choices must
likewise be gated on a completed device-specific inference test, not just on
the presence of a GPU.

## Release checks

Build and extract each package in an isolated location. Check fresh install,
upgrade, selection of each effect, cancellation, restart, and removal. Run a
short inference job from each installed effect on Windows and a native Linux
distribution. The Windows bundle now has an AudioSR bootstrap, but a clean
installation still needs external AudioSR models, FFmpeg, and Python 3.12.
Keep the repository and release private until licensing,
asset rights, and package tests are complete.
