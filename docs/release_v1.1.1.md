# OpenVINO Bridge for Audacity 4 v1.1.1

This update accepts **44.1 kHz mono input** in HTDemucs music separation. The
bridge duplicates the mono samples for the stereo model and returns four stereo
stems. Stereo input continues to work. Music separation still requires a
44.1 kHz selection; resample other rates in Audacity first.

| Package | Intended system |
| --- | --- |
| `openvino-bridge-audacity4-1.1.1-windows-x64-setup.exe` | Windows x64 |
| `openvino-bridge-audacity4-1.1.1-amd64.deb` | Debian/Ubuntu x86_64 |
| `openvino-bridge-audacity4-1.1.1-1.x86_64.rpm` | Fedora/RPM x86_64 |
| `openvino-bridge-audacity4-1.1.1-linux-x86_64-portable.tar.gz` | Portable Linux x86_64 |
| `openvino-bridge-audacity4-1.1.1-macos-universal.pkg` | Apple Silicon and Intel Mac |

Close Audacity 4 before installing. Installers configure selected effects and
download model assets and Python dependencies as needed. They do not bundle
Audacity or model weights. The Windows and macOS installers are unsigned. A
SHA-256 checksum file is included.

## Validation and limits

This is a focused point update, with broader installer and device testing
planned for v1.2.0. A two-second 44.1 kHz mono handoff test passed, and a
Windows CPU HTDemucs run produced four stereo stems from its upmixed input.
The matching Linux CPU probe and package checks are recorded with the release
build results. macOS, Intel GPU, and AMD GPU routes were not rerun for this
point update. Earlier validated routes and their limits are documented in the
[v1.1.0 notes](release_v1.1.0.md); those results do not establish that every
model, device, and operating system combination works.

Report issues with the operating system, Audacity version, chosen model and
device, and a bridge job log. Remove private paths and audio before sharing.
