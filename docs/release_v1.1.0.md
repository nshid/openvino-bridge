# OpenVINO Bridge for Audacity 4 v1.1.0

This release provides installers for Windows, Linux, and macOS. Each installer
offers the bridge effects and model choices available for that platform. Setup
downloads selected models and Python dependencies; Audacity 4 and model weights
are not bundled. Close Audacity 4 before installing.

| Package | Platform |
| --- | --- |
| `openvino-bridge-audacity4-1.1.0-windows-x64-setup.exe` | Windows x64 |
| `openvino-bridge-audacity4-1.1.0-amd64.deb` | Debian/Ubuntu x86_64 |
| `openvino-bridge-audacity4-1.1.0-1.x86_64.rpm` | Fedora/RPM x86_64 |
| `openvino-bridge-audacity4-1.1.0-linux-x86_64-portable.tar.gz` | Portable Linux x86_64 |
| `openvino-bridge-audacity4-1.1.0-macos-universal.pkg` | Apple Silicon and Intel Mac |

The release includes a SHA-256 checksum file. The Windows and Mac installers
are unsigned.

## Device routes

The installers offer all five bridge effects and their available model choices.
GPU execution depends on the selected effect, model, device, and operating
system; selecting an effect does not imply that every GPU can run it.

| System | GPU choices and configuration | Validation limit |
| --- | --- | --- |
| Windows | Intel OpenVINO and AMD DirectML routes where implemented; AudioSR offers FP32 and FP16 DirectML diffusion choices | Individual routes have different model requirements. AMD GPU noise suppression and GPU Whisper transcription are not implemented. |
| Linux | Intel OpenVINO routes; WSL 2 can use the Windows AMD DirectML driver for selected effects | WSL 2 DirectML results do not establish native Linux AMD GPU support. Native Linux GPU hardware coverage remains limited. |
| macOS | DeepFilterNet3 noise suppression offers CPU and Apple GPU on Apple Silicon | Other Mac effects use CPU. Intel Mac GPU inference is not claimed. |

On macOS, choose **Customize → Noise suppression: DeepFilterNet3** and
**Noise suppression: Apple GPU (DeepFilterNet3)** to enable the GPU option.
The installer obtains a checksum-verified PyTorch checkpoint and creates a
separate Apple GPU inference environment. The CPU option remains available.

## Validation

| Package | Completed check | Still to test |
| --- | --- | --- |
| Windows EXE | Package compiled with the same bridge source and selectable models | Repeat full GUI installation across more Windows configurations and GPU devices |
| Linux DEB/RPM and portable | Packages built from the same source; package metadata and native library checked | More distributions and native GPU hardware |
| macOS Universal PKG | Installer displayed model choices, installed DeepFilterNet3 with Apple GPU, and packaged CPU and MPS jobs processed a four-second WAV; an Audacity 4 GUI Apple GPU job wrote a processed track | Other Mac model combinations and Intel Mac inference |

Short functional evidence for Windows, WSL 2, and Intel GPU routes is recorded
in [v1.0.0 release notes](release_v1.0.0.md). Report a failed route with the
operating system, Audacity 4 version, selected model and device, and the bridge
job log, excluding private paths and audio unless you choose to share them.
