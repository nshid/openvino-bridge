# OpenVINO Bridge for Audacity 4 v0.1.0

This release packages the Audacity 4 bridge for Windows, Linux, and macOS.
Install [Audacity 4](https://www.audacityteam.org/download/) first and close it
before setup. Models and Python inference packages download during setup;
the packages are not offline bundles.

## Packages

| Package | System | Effects |
| --- | --- | --- |
| `openvino-bridge-audacity4-0.1.0-windows-x64-setup.exe` | Windows x64 | AudioSR, noise suppression, music separation, Whisper transcription, MusicGen; choose in wizard |
| `openvino-bridge-audacity4-0.1.0-amd64.deb` | Debian/Ubuntu x86_64 | Same five effects through per-user setup |
| `openvino-bridge-audacity4-0.1.0-1.x86_64.rpm` | Fedora/RPM x86_64 | Same five effects through per-user setup |
| `openvino-bridge-audacity4-0.1.0-linux-x86_64-portable.tar.gz` | Linux x86_64 | Same five effects through per-user setup |
| `openvino-bridge-audacity4-0.1.0-macos-universal.pkg` | macOS 13+, Audacity 4 Universal | **DeepFilterNet3 CPU noise suppression only** |

Check downloads with `openvino-bridge-audacity4-0.1.0-SHA256SUMS.txt`.
The Windows EXE and Mac PKG are unsigned. A self-signed certificate would not
establish public trust; authenticated signing can be added later.

The Linux packages provide `openvino-bridge-setup` and
`openvino-bridge-fetch-models`. Run setup as the Audacity user after installing
the system package. The Windows wizard offers effect and model choices,
progress, and setup logs. The Mac package detects Audacity 4 Universal,
installs an isolated Python runtime and a hash-verified DeepFilterNet3 model,
then configures the signed-in user's Audacity profile. Its native library
supports Apple Silicon and Intel architectures. Intel Mac inference selects
older compatible OpenVINO and PyTorch wheels; that route is not hardware-tested.

## Installation checks

| System | Evidence |
| --- | --- |
| Windows 10 x64 | Earlier EXE installed and uninstalled noise suppression, produced a one-second CPU output, and exercised prerequisite handling without `tar.exe`. |
| Windows 11 x64, Intel HD Graphics 620 | Earlier installer produced a one-second MusicGen Intel GPU output; a five-second stereo Audacity 4 job passed listening review. This release includes the AudioSR GPU compile fix, which passed a one-second worker test. |
| Windows 11 x64, AMD Radeon RX 550 | Audacity 4 jobs for all five effects completed during development; selected outputs passed listening review. The final EXE installed AudioSR; its installed runner matched the corrected source. Installer success, failure, and cancellation rollback simulations passed. |
| Ubuntu 22.04 under WSL 2 | The final DEB installed and its AudioSR preflight passed against Audacity 4. Earlier full-song AudioSR and shorter bridge jobs completed under WSL 2. |
| Ubuntu 24.04 x86_64 | Earlier DEB installed; portable setup added the noise effect to Audacity 4 and produced a short CPU output. |
| Fedora 45 x86_64 | Earlier RPM installed, ran a short CPU noise job, and uninstalled. The final RPM was rebuilt and inspected. |
| macOS 26.4.1, Apple Silicon | Audacity 4.0.2 Universal displayed the noise effect. The Universal native library passed ABI and WAV handoff checks. The Mac PKG completed in the graphical installer; its receipt, payload, runtime, and per-user extension were verified. A one-second DeepFilterNet3 CPU GUI job added a processed track. |

These are representative installation and short-job checks. They do not cover
every optional model, GPU, distribution, or hardware combination.

## Limits and next checks

- The Mac package currently installs CPU noise suppression only. Compatible
  Intel Mac dependency wheels are available, but Intel Mac inference remains
  to be checked.
- The Windows and Mac packages have no trusted code signature. macOS may ask
  you to approve the unsigned package. Models and dependencies need internet
  access and extra disk space.
- WSL 2 AMD DirectML uses the Windows GPU driver. It does not establish native
  Linux AMD DirectML support. Native Linux GPU routes need hardware validation.
- On Intel HD Graphics 620, DeepFilterNet3 GPU compilation succeeded with an
  older OpenVINO runtime, but the short GPU job exceeded its test time. Use CPU
  for that device. MusicGen Intel GPU tests used OpenVINO 2024.6.0.
- Larger Whisper models passed worker checks, but every model was not repeated
  as an Audacity 4 GUI job on every system.

See the [README](../README.md), [bundle installation guide](install_bundle.md),
and [installer validation record](installer_e2e_validation.md).
