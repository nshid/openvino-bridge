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
| `openvino-bridge-audacity4-1.1.0-macos-universal.pkg` | Apple Silicon and Intel Mac; carried forward from v1.1.0 |

Close Audacity 4 before installing. Installers configure selected effects and
download model assets and Python dependencies as needed. They do not bundle
Audacity or model weights. The Windows and macOS installers are unsigned. A
SHA-256 checksum file is included.

## Validation and limits

This is a focused point update, with broader installer and device testing
planned for v1.2.0. The mono/stereo JavaScript handoff test passed. Two-second
44.1 kHz CPU HTDemucs runs on Windows and Ubuntu under WSL 2 produced four
stereo stems, with matching peaks and mixture error. The Linux DEB, RPM, and
portable archive were checked for version and updated extension contents; the
Windows EXE was compiled and reports version 1.1.1. The
[macOS package build](https://github.com/nshid/openvino-bridge-audacity/actions/runs/52596122094)
could not acquire a hosted runner, so the previously validated v1.1.0
Mac installer is included unchanged. The new mono music-separation input is
therefore in the v1.1.1 source and Windows/Linux packages, but **not** in the
Mac installer. This point update did not repeat complete GUI installer flows,
listening tests, or Mac, Intel GPU, and AMD GPU inference. Earlier validated
routes and their limits are documented in the
[v1.1.0 notes](release_v1.1.0.md); those results do not establish that every
model, device, and operating system combination works.

Report issues with the operating system, Audacity version, chosen model and
device, and a bridge job log. Remove private paths and audio before sharing.
