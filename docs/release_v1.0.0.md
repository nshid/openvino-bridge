# OpenVINO Bridge for Audacity 4 v1.0.0

This is the first consolidated installer release for Windows, Linux, and
macOS. All packages carry version 1.0.0 and are built from the same bridge
source revision. Audacity 4, model files, and Python inference dependencies
are not bundled; setup obtains selected models and dependencies as needed.
Choose only the effects and models you intend to use.

| Package | Platform |
| --- | --- |
| `openvino-bridge-audacity4-1.0.0-windows-x64-setup.exe` | Windows x64 |
| `openvino-bridge-audacity4-1.0.0-amd64.deb` | Debian/Ubuntu x86_64 |
| `openvino-bridge-audacity4-1.0.0-1.x86_64.rpm` | Fedora/RPM x86_64 |
| `openvino-bridge-audacity4-1.0.0-linux-x86_64-portable.tar.gz` | Portable Linux x86_64 |
| `openvino-bridge-audacity4-1.0.0-macos-universal.pkg` | Apple Silicon and Intel Mac |

The release includes `openvino-bridge-audacity4-1.0.0-SHA256SUMS.txt` to
verify every download. Windows and Mac installers are unsigned.

## Validation

| Route | Current package check | Prior functional evidence |
| --- | --- | --- |
| Windows x64 | Inno Setup compiled the 1.0.0 EXE; the installer-to-menu option check passed | Earlier Windows 10/11 packages installed selected effects; short Audacity 4 jobs and selected GPU routes passed |
| Debian/Ubuntu x86_64 | The 1.0.0 DEB reports `amd64` and contains the setup command and native library | Earlier package installed in Ubuntu and WSL 2; selected short jobs passed |
| Fedora/RPM x86_64 | The 1.0.0 RPM reports `x86_64` and contains the setup command and native library | Earlier package installed and ran a short CPU noise job on Fedora |
| Portable Linux x86_64 | Archive paths were checked, including the native library and setup script | Earlier portable setup produced a short Audacity 4 noise output |
| macOS Universal | The 1.0.0 PKG exposes 16 selectable model choices with estimated sizes and both native architectures; DeepFilterNet3 installed successfully on Apple Silicon, with a 1.0.0 receipt | The preceding 0.1.1 PKG's installed worker processed a one-second CPU clip |

The Mac choices include AudioSR Basic/Speech, DeepFilterNet2/3 and DenseUNet,
HTDemucs, Whisper Base/Small/Small English/Medium/Large v1/v2/v3 with optional
speaker matching, and MusicGen Small mono/stereo. The Mac routes use CPU.
See the [Mac installer guide](macos_installer.md) for details.

These checks do not establish every model and GPU combination. Optional Mac
models other than DeepFilterNet3 still need Audacity 4 GUI and listening tests,
and Intel Mac inference remains untested. AMD DirectML on WSL 2 uses the
Windows GPU driver and does not establish native Linux AMD GPU support. The
Windows and Linux 1.0.0 packages were rebuilt with version updates; full GUI
reinstallation on each OS was not repeated for this release.
