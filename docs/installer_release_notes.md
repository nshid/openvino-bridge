# Installer prerelease v0.1.0-rc63

This is an early Windows and Linux installer candidate for the Audacity 4
bridge. It installs selected extensions for the current user. Audacity 4 and
model weights are not included. The setup downloads models, Python packages,
and, on Windows when needed, prerequisites. Close Audacity before setup.

## Files

| Package | Intended system |
| --- | --- |
| `openvino-bridge-audacity4-0.1.0-rc63-windows-x64-setup.exe` | Windows x64 |
| `openvino-bridge-audacity4-0.1.0-rc63-amd64.deb` | Debian/Ubuntu x86_64 |
| `openvino-bridge-audacity4-0.1.0-0.63.rc63.x86_64.rpm` | Fedora/RPM x86_64 |
| `openvino-bridge-audacity4-0.1.0-rc63-linux-x86_64-portable.tar.gz` | Linux x86_64 without a package manager install |

The release also includes a SHA-256 checksum file for these packages.

The Linux packages provide `openvino-bridge-setup` and
`openvino-bridge-fetch-models`. Run setup as the Audacity user after installing
the system package. The Windows wizard offers effect and model selections,
shows setup progress, and writes logs under the user's local application data.

## Validated routes

| System | Check completed |
| --- | --- |
| Windows 10 x64 guest | RC61 noise-only EXE installed, produced a one-second CPU DeepFilterNet3 WAV, and uninstalled. The Windows 10 prerequisite path was exercised without `tar.exe`. |
| Windows 11 x64, Intel HD Graphics 620 | RC63 EXE installed MusicGen mono and stereo assets. The installed one-second mono Intel GPU worker generated a valid WAV. An earlier packaged five-second stereo Audacity 4 GPU job completed and passed listening review. |
| Windows 11 x64, AMD Radeon RX 550 | Earlier Audacity 4 jobs for all five effects and Windows/WSL 2 DirectML routes completed; selected audio outputs passed listening review. |
| Ubuntu 24.04 x86_64 guest | RC61 DEB installed and passed package verification. The RC61 portable setup showed the noise effect in Audacity 4 and produced a four-second CPU output WAV. |
| Fedora 45 x86_64 guest | RC61 RPM installed and passed package verification; a short CPU noise worker produced a WAV. DNF removal succeeded. |

RC63 Linux DEB and RPM were rebuilt after the RC61 tests. Their Linux package
script changes are release-version updates. Installer rollback simulations
covered success, failure, and cancellation. The disposable test VMs were
removed after validation.

## Known limits

- The EXE is unsigned and may display a Windows security prompt.
- Setup requires internet access for models and Python dependencies. Model
  download sizes are shown in the wizard; disk and network needs vary by
  selection. The package files alone are not offline installers.
- Representative installation and short inference checks do not cover every
  optional model, GPU, driver, and distribution combination. In particular,
  the larger Whisper models were checked by worker inference but not repeated
  as full Audacity GUI jobs on every system.
- WSL 2 AMD DirectML tests use the Windows GPU driver. They do not establish
  AMD DirectML availability on native Linux. Native Linux GPU routes need
  hardware validation.
- Intel HD Graphics 620 MusicGen GPU tests used OpenVINO 2024.6.0. The
  2026.4.1 decoder failed shape inference on that GPU. DeepFilterNet3 GPU
  compilation succeeded there, but its short job exceeded the bounded test
  time; use CPU for noise suppression on that device.
- On Intel HD Graphics 620, the RC63 AudioSR GPU runner can fall back to CPU
  because its `NUM_STREAMS=1` setting is rejected by OpenVINO 2026.5.1. A
  post-release source fix passed a one-second GPU worker check, but is not
  included in this installer.
- This release has no macOS installer. The bridge's macOS ABI build is still
  experimental.

For effect-specific details and development setup, see the
[README](../README.md), [installation guide](install_bundle.md), and
[validation log](installer_e2e_validation.md).
