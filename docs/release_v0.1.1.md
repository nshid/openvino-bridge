# v0.1.1: expanded macOS installer

This release updates the macOS Universal PKG. The Windows x64 and Linux
x86_64 installers remain in [v0.1.0](https://github.com/nshid/openvino-bridge-audacity/releases/tag/v0.1.0).

The Mac installer now offers CPU model choices for AudioSR, noise suppression,
HTDemucs music separation, Whisper transcription, and MusicGen. It supports
multiple Whisper model selections, separate MusicGen mono/stereo selections,
and optional returning-speaker matching with Small English. Model estimates
appear in the installer's size column. Setup downloads selected models and
Python dependencies; Audacity 4 is not bundled. See the
[Mac installer guide](macos_installer.md) for the full option list.

## Tested

| System | Check | Result |
| --- | --- | --- |
| Apple Silicon macOS, Audacity 4 | Universal package opened with all 16 choices | Passed |
| Apple Silicon macOS, Audacity 4 | Customized install with DeepFilterNet3 only | Passed; installer log reported completed effect registration |
| Apple Silicon macOS | Packaged DeepFilterNet3 worker, one-second synthetic audio on CPU | Passed; 48,000 frames at 48 kHz |
| Apple Silicon macOS | Option mapping and Mac package size metadata checks | Passed |
| Apple Silicon macOS | Uninstaller preview | Passed; full removal not run |

All other Mac choices are packaged and selectable, with choice-to-effect checks,
but still need Mac GUI inference and listening validation. Intel Mac inference
has not been tested. The Mac package is unsigned and needs an internet
connection for selected models and Python dependencies. The Mac routes use
CPU; this release does not add Mac GPU inference.

## File

`openvino-bridge-audacity4-0.1.1-macos-universal.pkg`

SHA-256: `516b20368c71cd7ec3a70d14969d7f4f33ca6f856296eceb3f385c4828613303`
