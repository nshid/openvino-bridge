# Audacity 4 installer design

The source ZIP and tar.gz are test artifacts. The release installers should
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
- RPM can follow once a supported RPM distribution and Audacity 4 installation
  have passed the same tests. A DEB is the first Linux package because Ubuntu
  is the currently tested environment.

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
distribution. The Windows development bundle currently depends on an existing
AudioSR extension, so it cannot yet serve as the clean-install backend for
the EXE. Preserve that limitation until the base extension is bootstrapped by
the new installer. Keep the repository and release private until licensing,
asset rights, and package tests are complete.
