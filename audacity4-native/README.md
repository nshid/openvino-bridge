# Audacity 4 extension

`manifest.json` registers the available effects. `effects/` contains their
dialogs and `native/` contains the platform handoff library. Model workers
are organized under the repository's top-level `effects/` directory.

Super Resolution currently offers Basic and Speech. It adds a new 48 kHz track
for a selected mono or stereo range. The dialog provides processing steps,
guidance, seed, and output RMS matching. Windows Basic can select installed
DirectML FP32 or FP16 models. See [usage](../docs/Usage.md) for the listening
workflow.

Build the native library with `build.ps1` from a Visual Studio Developer
PowerShell, or with `build_linux.sh` on Linux. The Linux development installer
is `install_linux.sh`; see [Linux setup](../docs/linux.md). A general Windows
installer and release packages are still planned.
