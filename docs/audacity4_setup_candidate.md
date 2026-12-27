# Audacity 4 setup candidate (private test)

The Windows EXE, Debian DEB, and RPM package contain the Audacity 4 bridge
source plus a prebuilt x86_64 native handoff. They do not contain Audacity,
model weights, a Python interpreter, or Python inference dependencies. The
per-user setup step locates external model assets, creates or reuses Python
environments, and installs selected extensions into the current user's
Audacity 4 profile. Close Audacity before that step.

These are private candidates. The bridge source is licensed under GPL-3.0-only;
redistribution rights for model assets still need review before a public release. The
Windows setup is not code-signed. The DEB is built on Ubuntu 22.04 under WSL;
the RPM must still be installed and tested on a native RPM distribution.

RC16's Windows EXE completed a silent per-user installation of its setup files.
Its packaged configuration then installed all three noise variants and Whisper
Small English with speaker turns into an isolated Audacity 4 extension folder.
The Small English model-load smoke test passed. The interactive wizard and
Audacity 4 GUI selection still require visual validation before release.
RC17 adds optional, independent FP32 and FP16 DirectML diffusion model choices
to the Windows AudioSR component. The model files are supplied separately.
RC18 repairs setup type selection. Recommended selects FP32 AudioSR and Small
mono MusicGen; All selects both AudioSR precision variants and both Small
MusicGen channel variants. Whisper Medium and Large v1/v2/v3 are optional
choices requiring external GGML files; those variants have not been inference
tested in this bridge. Speaker labels require Small English tinydiarize.
RC19 changes Recommended to match the Audacity 3 model defaults: Music
Separation, AudioSR Basic and Speech, DeepFilterNet2 and DeepFilterNet3,
Whisper Base, and MusicGen Small Mono. DirectML FP32/FP16 models, DenseUNet,
Whisper Small and larger variants, speaker turns, and MusicGen Small Stereo
remain optional. The EXE preset was verified using Inno Setup's saved
component list; the sandbox prevented its Start menu and registry writes, so
that isolated installation did not complete.
RC20 adds the standard Whisper Small choice (`ggml-small.bin`) alongside the
Small English tinydiarize model. The speaker option is labeled
"Speaker turns (small English only)" and adds approximately 26.50 MB for its
separate speaker matching model to the displayed estimate.
RC21 allows every Whisper variant to be selected in one install. The effect
menu lets each transcription job choose one of the installed models. Windows
Base and Small English completed transcription on the same short speech clip;
the other model sizes still require their external GGML files and runtime tests.
The two DirectML precision choices are labeled for AMD GPUs. The component
page keeps its selected-model size estimate without an explanatory second line.
An isolated Linux install passed with Base and Small English selected. Linux
setup runs a bounded CPU inference check for Base when selected and checks
that each other selected Whisper model loads. Both models then completed full
bridge transcription jobs on the same short speech clip. Audacity GUI menu
behavior and a clean RPM distribution install still need validation.
RC22 keeps Recommended and All as fixed, visible component sets. The checkboxes
become editable only after choosing Custom installation; switching back to a
preset restores that preset's selections.
RC23 keeps the Windows component list active so preset contents can be scrolled
and expanded. Checkbox clicks restore the fixed preset; Custom allows edits.
The Linux DEB and RPM provide a terminal configuration flow and a separate
model fetch command with interactive and unattended modes. The fetcher verifies
Intel's published SHA-256 hashes before extracting archives. Linux does not
have a graphical setup wizard.
RC28 checks selected AudioSR assets and noise models during setup preflight,
adds the published HTDemucs OpenVINO model pair to the Linux fetch catalog,
and supports that pair for CPU music separation on both operating systems.
Windows setup now waits for bridge configuration and reports a failed
configuration as a setup error. An unattended Windows EXE run stages the setup
files; run the configuration script afterward to install extensions.
The private validation record is in `docs/installer_e2e_validation.md`.
The Windows Select Effects page puts “shared” in the AudioSR and MusicGen
group labels, leaving the size column numeric.

## Windows

Run the `windows-x64-setup.exe` file. The wizard shows Welcome and GPLv3 license pages, then asks for the existing `Audacity4.exe` (auto-detected when installed in a standard location), the Audacity 4 user extensions directory, the OpenVINO model directory, and the effects to configure. Its effect choices are Recommended, All, and Custom. At least one effect must be selected. The program location and extension destination are separate; the default extension destination is `%LOCALAPPDATA%\Audacity\Audacity4\extensions`. The default model directory is `%LOCALAPPDATA%\OpenVINO-Bridge\models`. The bridge is installed per user, so this setup does not request UAC elevation.
AudioSR's Windows setup has separate FP32 and FP16 DirectML diffusion model
choices. Each requires a directory with `ddpm.onnx` and `ddpm.onnx.data`, plus
a Windows Python environment with `onnxruntime-directml`. Both can be selected;
the FP32 model is about 1.04 GB and FP16 about 521 MB. The shared OpenVINO
AudioSR assets are about 2.05 GB and are counted once. Setup validates the
selected files before changing the extension and registers only those selected
precision variants in the effect menu. The DirectML files are separately supplied.
The component descriptions show approximate sizes of external
model assets measured from a complete test asset set. The Select Effects page right-aligns rounded model reference sizes and updates a selected-model storage estimate. DeepFilterNet2, DeepFilterNet3, and DenseUNet can be selected independently. Whisper Base, Small, Small English, Medium, or Large v1/v2/v3 can be selected. Speaker turns require Small English. MusicGen Small mono and stereo can also be selected separately; the current worker requires Small mono even when stereo is enabled. RC30 downloads missing selected OpenVINO models into the chosen model directory with pinned checksums. Existing files are reused. AMD DirectML conversion assets and Python dependencies are separate. Transcription may fetch
the verified speaker matching model when speaker turns are selected and it is absent. The setup
disk-space figure in the wizard estimates selected external model assets. The
actual EXE payload is much smaller. Python dependency downloads vary by selected
effects and existing environments. MusicGen stereo is a setup
component and requires stereo model files.
The interactive wizard configures the chosen effects before reporting success. The configuration step
downloads selected missing OpenVINO models and Python packages. It does
not modify the Audacity program files. The Start menu also contains a
`Configure OpenVINO Bridge for Audacity 4` shortcut for later use.

For a scripted test after installing the EXE, run in PowerShell:

```powershell
$setup = Join-Path $env:LOCALAPPDATA 'OpenVINO-Bridge\package\audacity4-native\setup_package_windows.ps1'
& $setup -Effects MusicGeneration -MusicGenModelRoot 'C:\path\to\openvino-models\musicgen' -MusicGenStereo Enable -CheckOnly
```

Omit `-CheckOnly` to install. AudioSR also needs FFmpeg. Music separation can use
the fetched HTDemucs OpenVINO XML/BIN pair or a separate CPU ONNX model. The
Windows EXE reuses a suitable existing 64-bit Python 3.12, including one without
`py.exe` on PATH. Otherwise it downloads a pinned portable Python 3.12.16 archive,
verifies its SHA-256, and extracts it under `%LOCALAPPDATA%\OpenVINO-Bridge`.
It does not register Python or alter PATH. Python inference packages and model
weights are still downloaded as needed. Setup logs are placed in
`%LOCALAPPDATA%\OpenVINO-Bridge\setup-logs`, starting before path checks and model downloads. RC36 hides the PowerShell console and shows named setup steps in the wizard, with a Show details control for live output. It fixes a Windows model cache filename failure seen during music separation download. If setup fails, the wizard shows the log location and does not report a completed bridge installation. Portable Python is downloaded when needed; a clean installation with full model downloads on another account remains to be tested. Medium and Large MusicGen are not advertised: the worker uses Small decoder shapes and the installed assets contain only Small mono/stereo.
For a portable or nonstandard Audacity installation, pass
`-AudacityExe 'D:\path\to\Audacity4.exe' -ExtensionRoot 'D:\profile\Audacity4\extensions'`
to the configuration script. The wizard has browse fields for both paths.

The Windows EXE registers an uninstaller in Windows Installed Apps. It removes
the setup files and shortcut, and offers to remove the five bridge extension
directories from the selected Audacity 4 profile. The extension removal choice
defaults to No. Model weights, Python environments, generated audio, and job
logs are kept. Close Audacity before uninstalling. Silent uninstall keeps the
extensions. The Linux DEB/RPM package manager removes the packaged setup files;
per-user extensions and data remain in the Audacity profile.

The RC30 Windows wizard reads existing bridge configuration from the chosen
extensions directory. If it finds configured effects, it opens Custom with
those model choices checked. The Linux terminal setup also defaults to the
effects and variants configured in that profile. Neither check relies on the
presence of model files alone; setup still validates selected assets before
changing an extension. The Windows installer writes an Inno setup log and a
separate bridge setup log under the user's OpenVINO-Bridge setup-logs directory.

## Ubuntu or Debian

```bash
sudo apt install ./openvino-bridge-audacity4-0.1.0-rc28-amd64.deb
openvino-bridge-fetch-models
openvino-bridge-setup --effects audiosr,musicgen \
  --audacity-exe /path/to/audacity-4.AppImage \
  --extension-root "$HOME/.local/share/Audacity/Audacity4/extensions" \
  --musicgen-stereo enable
```

`openvino-bridge-fetch-models` offers Recommended, All, and Custom selections
in an interactive terminal. For unattended use, run
`openvino-bridge-fetch-models --recommended --yes`, `--batch` (all catalog
models), or repeated `--model KEY --yes` choices. `--list` shows keys and
`--dry-run` shows the plan without downloads. Use `--models /path/to/root` to
change the destination. The default is
`~/.local/share/openvino-bridge-runtime/models`; setup detects fetched
AudioSR, Whisper, and MusicGen files there. Downloads use the pinned URLs and
SHA-256 checks from [Intel's Audacity 3 installer](https://github.com/intel/openvino-plugins-ai-audacity/blob/main/tools/windows/audacity_ai_plugins.iss). Compatible existing files
are reused; conflicting files cause an error rather than being replaced.
The displayed GB figure estimates extracted model files; the temporary
download cache needs additional space.
The OpenVINO music separation model pair is included in the catalog. The
custom HTDemucs ONNX and AMD DirectML conversion assets are separate and are
not fetched by this command. Model licenses remain
with their respective upstream providers.

With no arguments, `openvino-bridge-setup` runs in a terminal. It detects or
prompts for the Audacity 4 executable or AppImage and prompts for the user
extensions directory (default `~/.local/share/Audacity/Audacity4/extensions`),
then prompts for effects and model paths. The package manager only installs
files under `/opt` and launchers under `/usr/bin`; user extension files are
created by setup.
The default native Linux AudioSR route is OpenVINO CPU. The Intel OpenVINO GPU
route can be chosen with `--backend openvino --device GPU` where supported.
WSL DirectML uses `--backend upstream-pytorch --device DML` and requires the
Windows DirectML worker setup already documented for development installs.
That PyTorch route uses one checkpoint for its FP32 and experimental FP16
processing choices; it does not have separate FP32/FP16 model downloads.
Linux transcription setup accepts a comma-separated list such as
`--whisper-models base,small-english` or any subset of `base`, `small`,
`small-english`, `medium`, `large-v1`, `large-v2`, and `large-v3`. Every selected
GGML file must be fetched or supplied. The effect menu offers each installed model
for individual transcription jobs.

## RPM distributions

```bash
sudo dnf install ./openvino-bridge-audacity4-0.1.0-0.28.rc28.x86_64.rpm
openvino-bridge-fetch-models --recommended --yes
openvino-bridge-setup --effects musicgen \
  --musicgen-model-root /path/to/openvino-models/musicgen
```

`python3-venv` and the audio runtime prerequisites vary by RPM distribution.
The native RPM package needs a clean-distribution install and effect test
before it can be called supported.

## Build and verification

Build the native libraries, then run
`python audacity4-native/package/build_setup_packages.py` on Windows with
Inno Setup 6's compiler in `release/tooling/InnoSetup6/ISCC.exe`. On Linux,
run `bash audacity4-native/package/build_linux_packages.sh
release/staging/openvino-bridge release`. The build scripts never include
model weights, virtual environments, or local bridge configuration.

Inspect the packages with `dpkg-deb --contents`, `rpm -qpl`, and a silent
Windows extraction to an isolated test directory. Then test a selected effect
from Audacity 4 on each operating system. A successful extraction alone does
not establish an inference result.
