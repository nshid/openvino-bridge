# Audacity 4 extension

`manifest.json` registers Super Resolution and `manifest_noise.json` registers
Noise Suppression as a separate extension so Audacity discovers both. `effects/` contains their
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
A general Windows installer and release packages are still planned.
