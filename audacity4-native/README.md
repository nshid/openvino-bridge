# Audacity 4 extension

`manifest.json` registers Super Resolution and `manifest_noise.json` registers
Noise Suppression as a separate extension. `manifest_music.json` registers
Music Separation and `manifest_transcription.json` registers Transcription as
separate extensions. `effects/` contains their
dialogs and `native/` contains the platform handoff library. Model workers
are organized under the repository's top-level `effects/` directory.

Super Resolution currently offers Basic and Speech. It adds a new 48 kHz track
for a selected mono or stereo range. The dialog provides processing steps,
guidance, seed, and output RMS matching. Windows Basic can select installed
DirectML FP32 or FP16 models. See [usage](../docs/Usage.md) for the listening
workflow.

Noise Suppression now has a DeepFilterNet3 OpenVINO CPU worker and an Audacity 4
effect adapter. A short synthetic model run and native command handoff passed;
one short WSL Audacity 4 CPU result passed listening review. Windows Audacity 4
validation remains. The dialog offers CPU or Intel OpenVINO GPU and writes a
new track at the source sample rate.
Install the `deepfilternet3` model directory under the configured `model_root`.
The Linux installer prepares a separate OpenVINO environment when AudioSR uses
an upstream PyTorch backend. See [noise suppression](../docs/noise_suppression.md).

Build the native library with `build.ps1` from a Visual Studio Developer
PowerShell with the Windows SDK, or with `build_linux.sh` on Linux. The Linux
development installer is `install_linux.sh`; see [Linux setup](../docs/linux.md).
For a Windows denoiser test, run `install_windows_noise.ps1 -CheckOnly` and then
`install_windows_noise.ps1` from a Developer PowerShell. It creates a separate
noise extension and Python environment without replacing the AudioSR extension.
The development bundle entry points are `install_bridge.ps1` on Windows and
`install_bridge.sh` on Linux. They dispatch the effect-specific installers;
see [bundle installation](../docs/install_bundle.md). A clean-machine
Windows AudioSR installer and release packages are still planned.

Music Separation development installers are `install_windows_music.ps1` and
`install_linux_music.sh`. They create a separate Audacity 4 extension and keep
model weights outside the extension. The Windows installer requires a Visual
Studio Developer PowerShell with the Windows SDK, PyTorch CPU, and an isolated
ONNX Runtime environment; it offers CPU and AMD GPU when both ONNX exports are
present, plus Intel GPU when an OpenVINO model pair and runtime are found.
Use `-CheckOnly` before installation. The Linux installer uses an
existing PyTorch environment and creates an isolated ONNX Runtime CPU
environment. On WSL 2 it can also expose AMD GPU by invoking the installed
Windows DirectML Python worker through WSL interop after a read/write and pipe
preflight. This does not provide native Linux DirectML support. Both need the
original ONNX export and its adjacent external weights. The effect requires a
selected 44.1 kHz stereo track and adds four
new tracks. See [music separation](../docs/music_separation.md).

Transcription development installers are `install_windows_transcription.ps1`
and `install_linux_transcription.sh`. They add a timed label track from Whisper
speech segments. Optional experimental speaker-turn labels are off by default;
an independent WeSpeaker option can match returning voices across turns;
see [transcription](../docs/transcription.md) for model and test details.
