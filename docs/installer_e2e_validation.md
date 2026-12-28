# Audacity 4 installer validation (private candidates)

## Current candidate and hardware checks

RC61 Windows EXE, Linux portable archive, DEB, and RPM were built from the
same staged source. The RC61 Windows wizard's isolated success, failure, and
cancellation simulations passed. An RC60 packaged Intel MusicGen setup check
passed with the Audacity 3 compatible runtime. The RC60 DEB and RPM extracted
successfully, their setup scripts matched the staged source byte for byte,
both parsed in Bash, and both included the setup command. Native Linux
package upgrade and effect-job checks are still pending; RC61 is not yet
release validated.

RC61 removes the duplicate MusicGen duration entry. Audacity's built-in
Generate **Duration** control now supplies the requested 1–300 whole seconds.
The bridge's duration handoff test passes 1, 5, 30, and 300 seconds and rejects
fractional or out-of-range values. RC61 Windows and Linux packages were built;
its Windows success, failure, and cancellation simulation passed. Native GUI
install and effect runs on RC61 remain pending.

Whisper Large v2 loaded its external GGML model and completed a bounded
one-second CPU inference smoke test after the probe was allowed up to eight
threads. With one thread, it exceeded 15 minutes while still computing. The
test host had ample available RAM; the first timeout was due to the probe's
thread setting rather than a model download failure. Large v3 also completed
the bounded CPU inference check. These worker checks do not establish Audacity 4 GUI
inference or transcription quality.

RC58 Windows EXE passed an interactive Windows 10 standard-user installation
after the Microsoft Visual C++ prerequisite credential prompt was approved.
Its selected DeepFilterNet3 extension and native DLL were present, and setup
reported success. The RC58 Linux DEB and RPM were built from the same staged
source. RC56 DEB, RPM, and portable packages had previously completed native
Ubuntu and Fedora GUI inference checks; the newer RC58 Linux packages still
need package upgrade and effect-job checks.

OpenVINO 2026.4.1 enumerated an Intel HD Graphics 620 on Windows 11. AudioSR
Basic, MusicGen T5, Encodec, and an unreshaped short decoder compiled for GPU.
DeepFilterNet3 failed GPU compilation on `GRUSequence` layout for both default
precision and FP32. A one-second MusicGen GPU worker job also failed before
inference: the full decoder's required cache reshape yielded an incompatible
shape at `/layers.0/encoder_attn/Reshape_7`. Compiling an unreshaped short
decoder does not prove that the full worker can run on GPU. RC60 selects the
Audacity 3 era 2024.6.0 runtime for Intel MusicGen to address this failure;
DeepFilterNet3 should use CPU on this GPU because its GPU worker remains slow.

The installed Audacity 3 plugin uses OpenVINO 2024.6.0. An isolated Python
environment with that version, the same model files, and the same HD Graphics
620 compiled all three DeepFilterNet3 stages and the full MusicGen decoder.
With the matching 2024.6.0 tokenizer extension, the bridge's one-second
MusicGen GPU worker completed and wrote a finite 32 kHz WAV. A separate
AudioSR Basic GPU model inference completed with OpenVINO 2026.4.1. A
four-second DeepFilterNet3 CPU worker job completed in eight seconds, but the
same GPU worker exceeded a 240-second limit. The older runtime fixes the model
compile failure, not yet its end-to-end performance. The remaining integration
check is MusicGen GUI inference. RC60 packaged setup completed on that Intel
system with MusicGen selected, installed OpenVINO 2024.6.0 and matching
tokenizers, passed the native ABI check, and recorded the Intel GPU as
available. The installed extension completed a one-second Intel GPU MusicGen
worker job (32,000 float samples at 32 kHz, peak 0.335, all samples finite,
exit code 0). The packaged setup check used an isolated extension directory
and does not yet validate the Audacity menu or GUI workflow. RC60 also
installed with MusicGen stereo selected and reported native stereo models
ready and the Intel GPU available. One-second and five-second stereo GPU
worker jobs completed. The five-second WAV has 160,000 frames at 32 kHz,
two distinct channels, finite samples, peak 0.601, and RMS 0.114; the job
exited 0. RC60 was then installed into the Intel system's actual per-user
Audacity 4 extensions directory with stereo and Intel GPU selected. Setup
exited 0, the manifest was present, and its configuration recorded both
options as available. The MusicGen entry appeared in Audacity 4's Generate
menu. A five-second stereo Intel GPU job in the Audacity 4 GUI completed, and
the user reported clean output on both channels. This validates that specific
in-app route on the tested Intel GPU; it does not establish every Intel effect
or native Linux GPU route.

Stage timing on that GPU showed about 83 seconds to compile the three noise
models, 20 seconds for encoder inference, and 58 seconds for the ERB decoder.
The DF decoder had started but had not completed when the separate 180-second
stage probe expired. CPU is the practical noise choice for this hardware.

On macOS 26.4.1 arm64, the bridge native C++ ABI compiled as a `.dylib` and
exported `extension_dispatch_v0`. Audacity 4.0.2 universal created its per-user
extensions directory. Subsequent package and effect checks are recorded under
the v0.1.0 package check below.

## RC56 release candidate validation

These historical checks used the exact RC56
artifacts and isolated Windows 10 Pro x64 (1803), Windows 11 x64, native Ubuntu
24.04.5, and Fedora 45 systems. The historical RC37–RC53 results below
describe earlier candidates and do not supersede this matrix.

| Package and system | Installation result | Runtime check | Limit |
| --- | --- | --- | --- |
| Windows x64 EXE, Windows 10 Pro 1803 | Recommended setup exited 0, status 0; all five extension directories installed. Missing FFmpeg was acquired and passed a version smoke test. | Four-second DeepFilterNet3 CPU job produced a valid 16 kHz mono WAV. | No interactive standard-user UAC or GPU inference check. |
| Windows x64 EXE, Windows 11 | Recommended setup exited 0, status 0; all five extension directories installed. | Four-second DeepFilterNet3 CPU job produced a valid 16 kHz mono WAV. | No fresh full-length inference test of every effect. |
| Ubuntu 24.04.5 amd64 DEB | A fresh VM installed through APT; `dpkg -V` reported no altered package files and the installed setup entry point answered `--help`. In a separate GUI VM, the exact DEB payload was extracted and its setup script configured DeepFilterNet3. | Audacity 4.0.2 completed a four-second CPU denoise job from the DEB payload and produced an output WAV. | The GUI VM did not install the DEB through APT because its test account lacked sudo; APT installation was verified in the separate fresh VM. |
| Fedora 45 x86_64 RPM | DNF upgraded to RC56; `rpm -V` reported no altered files. Setup selected Python 3.12 because Fedora's system Python is 3.15, installed DeepFilterNet3 and passed the native ABI smoke test. | Audacity 4.0.2 GUI completed a four-second DeepFilterNet3 CPU job. Its 48 kHz mono WAV was valid; the log recorded power request acquisition, success, and release. A direct worker test also produced a valid 16 kHz mono WAV. | No other Fedora effect or GPU inference job has run. |
| Linux x86_64 portable tarball, native Ubuntu 24.04.5 | Extracted and ran packaged setup against Audacity 4.0.2; noise extension installed and native ABI smoke passed. | Audacity GUI completed a four-second DeepFilterNet3 job and produced an output WAV. | Not tested on other Linux distributions. |

The final Windows Inno simulation passed success (exit 0), worker failure with
rollback (exit 20), and cancellation with rollback (exit 21). This simulation
uses disposable extension directories. The real Windows installs above used
the selected models and profiles. All artifacts remain unsigned private release
candidates. A public installer release still requires interactive standard-user
prerequisite elevation, cancellation through the visible wizard, and broader
model and GPU inference checks. Model downloads require network access.
The separate launcher test also passed success, failure restoration, and
cancellation restoration on the final source.

## RC57 and RC58 standard-user follow-up

The interactive Windows 10 standard-user run reached the visible installer
progress page with only DeepFilterNet3 selected. Setup detected the missing
Microsoft Visual C++ runtime and displayed a Windows credential prompt naming
Microsoft Corporation as verified publisher. After approval with the isolated
VM's temporary administrator account, the runtime registered successfully.
The visible Cancel install button then stopped setup, restored the previous
extension, and wrote failure status 1. RC56 presented a generic failure popup
after cancellation; RC57 changed that to a clear cancellation finish page.
Inno's isolated RC57 success, failure, and cancellation simulations exited
0, 20, and 21 and restored files in both non-success cases.

An RC57 standard-user retry reached DeepFilterNet3 dependency setup but failed
on a transient setup-log file lock; rollback succeeded. RC58 adds bounded
retries to setup-log writes. Its isolated installer simulations again passed
success, failure, and cancellation. The exact RC58 EXE then completed a full
standard-user Windows 10 noise-only installation with status 0; the extension
directory and native DLL were present. The VM's original UAC secure-desktop
policy was restored after the test. Optional model and GPU jobs still need
their own validation before the installer release gate passes.

This record covers the Windows x64 EXE, Ubuntu WSL2 setup, and clean Ubuntu
24.04.5 and Fedora 45 package guests. Earlier DEB and RPM candidates were
installed on their respective native Linux guests. A native Ubuntu GUI noise
suppression job completed with both RC52 and RC53 packaged extensions.
Earlier extension installs below used isolated Audacity 4
profile directories; the Audacity program files and live user profiles were
not replaced.

| Selection | Windows installed configuration | Linux installed configuration | Inference or menu evidence |
| --- | --- | --- | --- |
| AudioSR Basic and Speech | Both model choices configured; FP32 and FP16 DirectML paths registered when selected | CPU OpenVINO setup completed from the DEB | Native ABI test and menu contract passed; prior Audacity 4 audio jobs passed listening review, but this candidate was not used for another full song |
| DeepFilterNet2 and DeepFilterNet3 | Noise extension installed with exactly these two choices | Noise-only setup installed exactly these two choices and preserved the AudioSR extension | Both installed menus expose only the selected models; earlier short denoise outputs passed listening review |
| HTDemucs music separation | CPU OpenVINO extension installed from the model XML/BIN pair | CPU OpenVINO extension installed from the same pair | A 7.8-second stereo CPU probe produced four finite 44.1 kHz stems; their sum matched the source with 0.000642 RMSE |
| Whisper Base | Extension installed after a real model-load smoke test | Extension installed after a one-second CPU inference smoke test | Both installed menus expose Base; larger variants were rejected by preflight when their files were absent |
| MusicGen Small mono and stereo | Stereo-enabled extension installed | Stereo-enabled extension installed from the DEB | Both installed menus expose mono and stereo, with a 300-second limit; previous Audacity 4 outputs passed listening review, but this candidate did not generate new audio |

The DEB's packaged setup passed a five-effect preflight, then completed
isolated AudioSR-only, noise-only, and transcription plus MusicGen installs.
An empty-runtime preflight also passed for AudioSR, noise, and music
separation: it validated the model files and correctly deferred the music
Python check until AudioSR setup creates that environment.
Installing AudioSR alone did not add noise suppression. Installing noise alone
left the existing AudioSR extension in place. The Windows packaged setup
passed a five-effect fresh-profile preflight using supplied models; direct
installers completed isolated installs for all five effects. The EXE compiled
successfully with Inno Setup 6.7.4. Setup now waits for configuration and
reports a nonzero configuration exit as a setup failure.

The model fetch catalog's checksum and selection tests passed. A missing
Whisper Large v3 model was rejected before installation, and the isolated
target extension remained absent. The native ABI,
JavaScript menu contract, and package SHA-256 checks passed.

Current release checks and limitations are listed in the RC56 matrix above.

## RC37 Windows installer interaction

The RC36 installer copied its payload and streamed worker output but blocked
the wizard while waiting for the worker. Its Show details button could not be
clicked, and the installation page lacked a usable Cancel control. RC37 runs
the worker asynchronously, pumps wizard messages, shows live details, and
provides a Cancel install button. Cancellation restores snapshots of the
selected Audacity extension directories. Model downloads and Python package
caches remain available for the next attempt.

The supplied RC36 log stops after the AudioSR OpenVINO pip installation. The
next candidate treats pip stderr notices as diagnostic output, checks pip's
exit status, and labels the following PyTorch stage. A full run on the affected
system is still required to confirm that this resolves the failure.

`python tests/test_windows_installer_launcher.py` passed isolated success,
failure, and cancellation cases, including restoration of the prior extension.
The RC37 Inno Setup EXE compiled. The wizard buttons and full installation
still need interactive verification on the affected Windows system.

## RC38 Windows runtime correction

The first RC37 GUI run stopped during Inno's post-install hook with
`Runtime error at (107:496): Type Mismatch` before showing the bridge progress
page. The newly added `GetDateTimeString` call passed empty strings for its
date and time separators. Inno's Pascal runtime requires `Char` arguments
there; RC38 passes single-character separators. A minimal compiled Inno
runtime probe now exercises the exact expression and passes.

## RC39 Windows installer simulation

On the Windows 11 development host (OS build 26300.9974),
`python tests/simulate_windows_setup.py` compiled the actual Inno script with
only its destinations, AppId, and worker replaced for isolation. It then ran
the resulting EXE and the real PowerShell launcher in three cases. The mock
worker reports task progress and changes a marker in a disposable extension
directory. No model download or live Audacity profile change occurs.

| Simulated case | Setup exit | Worker status | Extension marker |
| --- | ---: | ---: | --- |
| Success | 0 | 0 | New extension installed |
| Worker failure | 20 | 1 | Previous extension restored |
| Details and Cancel button messages | 21 | 1 | Previous extension restored |

This exercise found two more defects: an unsuppressible failure dialog blocked
silent setup, and `Abort` inside `CurStepChanged(ssPostInstall)` returned setup
exit code 0 despite worker failure. RC39 uses suppressible dialogs, reports a
custom nonzero exit code, and marks the finish page as incomplete. The details
and cancellation buttons were activated through Windows button messages in the
silent simulation; a person still needs to test their visible behavior in the
wizard. `python tests/test_windows_installer_launcher.py` also passed its
independent success, failure, and cancel rollback cases.

RC39 still needs an interactive install on the target Windows 11 system with
selected real models, progress and log inspection, a cancellation check, and
Audacity 4 effect launches. The simulation does not establish that the target
machine can download models or satisfy every inference dependency.

## RC40 Windows details and dependency handling

The target machine's RC39 screenshot showed raw pip and build diagnostics in
the Details pane. RC40 timestamps and labels stage, task, and download lines;
it omits routine cached-package notices and irrelevant build-tool checks from
the on-screen stream. The launcher log retains the unfiltered output. The
setup log now uses UTF-8 throughout, so pip output remains readable beside
PowerShell messages.

The supplied RC39 run ended with status 1 at the noise suppression OpenVINO
pip command. The log shows pip reported a successful package install, followed
by a PowerShell `RemoteException` at that command. RC40 handles native pip
stderr as diagnostic output and checks pip's process exit code. A full target
install is still needed to verify that it proceeds past noise dependencies.

The RC40 Inno script compiled, and the isolated Windows success, failure,
and Details/Cancel simulations passed with exit codes 0, 20, and 21. The
launcher tests also passed all three cases and verified that the Details stream
renders a Python package download while filtering routine pip notices. The
Inno button simulation also verified the displayed stage and download labels.

## Remote Windows and Ubuntu WSL package checks

On a separate Windows 11 Pro x64 test installation, Audacity 4 was found in its
standard program location and was closed before setup. RC40's recommended
setup failed because Windows PowerShell 5.1 does not support
`Tee-Object -Encoding`. RC41 passed that stage but treated a successful pip
install's stderr notice as a terminating transcription error. RC42 corrected
that handling; its Whisper source build then failed because the test machine
has no AVX2 and no Visual Studio. Its custom install without Whisper reached
MusicGen, where the same pip notice issue appeared.

RC43's custom setup for AudioSR, DeepFilterNet2/3 noise suppression, music
separation, and mono MusicGen exited 0. All four extensions were present in
Audacity 4; MusicGen appeared in Generate. This checks installation and menu
discovery, not the output quality of new inference jobs on that machine.

A pywhispercpp 1.5.1 wheel was compiled with native tuning and AVX2 disabled.
Installed directly in the older test CPU's transcription environment, it
imported and loaded the Whisper Base model successfully. RC44 packages this
wheel and verifies its hash before use. Its binary build paths were sanitized
before packaging; the wheel's RECORD hashes were updated.

RC44's unattended run exited 0, but existing-component detection silently
replaced the recommended preset, omitting Whisper. RC45 preserved explicit
`/TYPE` and `/COMPONENTS` choices. Its focused Whisper install exposed a pip
upgrade from NumPy 1.26.4 to an incompatible 2.x release. RC46 pins the
dependencies and installs the bundled wheel without dependency resolution.
It then exposed PowerShell 5.1 treating the Whisper model loader's normal
stderr diagnostics as an error. RC47 checks the model loader's exit code and
successfully installed and loaded Whisper Base on the older CPU (exit 0).

RC48 preserves the recommended preset during unattended installs. Its full
recommended run on the Windows 11 x64 test machine selected AudioSR, noise
suppression, music separation, Whisper transcription, and MusicGen. Setup
exited 0, its status file contained 0, and all five extension directories were
present. The transcription environment contained NumPy 1.26.4, SciPy 1.14.1,
and pywhispercpp 1.5.1. All five effects were visible in Audacity 4, with
MusicGen in Generate and Whisper in Effect. A new inference job on that machine
remains to be done.

The Windows package targets x86_64 Windows 10 and 11. The Windows 10 installer
test described below now covers a clean VM, although an effect inference smoke
test there remains. Audacity's ARM64 build does not support plugins, and OpenVINO 2026
lists Windows 10/11 64-bit as supported Windows platforms.
See [Audacity Windows downloads](https://www.audacityteam.org/download/windows/)
and [OpenVINO system requirements](https://docs.openvino.ai/2026/about-openvino/release-notes-openvino/system-requirements.html).

An Ubuntu 24.04 WSL2 distribution built the RC43 DEB and installed it with
`dpkg` (exit 0). Its packaged setup script passed a Bash syntax check. A
separate package build with `rpmbuild` produced the matching RC43 RPM.

Clean Ubuntu 24.04.5 and Fedora 45 Hyper-V cloud guests booted, completed
cloud-init, and accepted nonadministrative SSH access. The packaged Linux
native ABI smoke test passed in both guests, covering the Audacity 4 C ABI,
lossless float WAV handoff, automatic thread handling, and checkpoint lookup.
The RC43 DEB was inspected and extracted in Ubuntu; its native library,
executable setup entry point, and `--help` path passed. The RC43 RPM passed
the equivalent extracted-payload checks in Fedora. These checks did not run
Audacity 4 inside either guest.

Fedora's enabled repositories provide `/usr/bin/ffmpeg` through
`ffmpeg-free`, but do not provide a package named `ffmpeg`. The RPM now
requires the executable path. A Fedora 45 DNF dry run resolved the corrected
RPM and its dependencies without an unsatisfied dependency. A fresh Fedora 45
cloud guest then installed that RPM through DNF with exit 0. The RPM database
reported version `0.1.0-0.43.rc43`; `rpm -V` reported no changed files, both
installed CLI entry points responded to `--help`, the installed native ABI
smoke test passed, and `python3 -m venv` succeeded. The RPM build sets a
generic BuildHost so package metadata does not include the build machine's
hostname. AppImage/portable tarball and Audacity 4 GUI inference in a native
Linux guest remain to be tested.

A separate clean Ubuntu 24.04.5 cloud guest installed the RC43 DEB through
APT with exit 0. Its package database reported `0.1.0~rc43`; `dpkg -V`
reported no changed files, both installed CLI entry points responded to
`--help`, the installed native ABI smoke test passed, and `python3 -m venv`
succeeded. The guest package installation did not download model weights or
run an Audacity 4 inference job.

## RC52 prerequisite checks

An isolated Windows 10 Pro x64 (1803) guest installed official Audacity 4.0.2.
That Windows build has no `tar.exe`. RC48 therefore failed while unpacking the
portable Python distribution. Setup now falls back to a path-checked managed
GZip/TAR extractor. The same archive extracted to 3,348 files on Windows 10;
Python 3.12 started, pip ran, and a temporary virtual environment with pip was
created. Setup verifies these capabilities before installing effects.
The focused Windows bootstrap test also hid `tar.exe` from `PATH`, then
extracted the archive, created a virtual environment, and imported pip from
that environment successfully.

The clean guest also lacked the Microsoft Visual C++ runtime needed by the
OpenVINO and PyTorch wheels. RC52 checks for the x64 runtime, downloads the
official Microsoft redistributable when absent, verifies its Authenticode
signature, and installs it before Python dependencies. For this test the
runtime was removed from the isolated guest before setup. The RC52 noise-only
installer exited 0, registered the runtime, and installed the noise extension.
It did not run Audacity inference in this Windows 10 guest. Its EXE is an
unsigned private candidate, not a published release.

A separate native Ubuntu 24.04.5 GUI guest launched Audacity 4.0.2 under Xvfb
with only noise suppression installed. A four-second DeepFilterNet3 CPU job
reached progress 1.0 and exited 0. This exposed a missing PyTorch dependency
in the noise-only Linux setup; it is included in the updated source. The job
reported an inhibitor cleanup warning despite successful inference; the Linux
sleep-holder command now treats normal EOF during release as success. The
RC52 packaged extension's GUI retry initially exited 137 when the dynamic
memory guest had only 1.5 GB available and no swap. After raising its minimum
to 4 GB, the same four-second job created an output WAV and logged start,
acquire, success, and release with exit code 0. The updated Linux package
entry point also verifies 64-bit Python 3.10+, SSL, `venv`, and pip in a
temporary virtual environment before installation.

## RC53 matched private packages

RC53 adds a UAC elevation path for installing the Microsoft Visual C++
runtime from a nonadministrator Windows account. The main bridge setup remains
per-user. This UAC branch still needs an interactive standard-user test. The
signed redistributable is verified before launch. In the isolated Windows 10
guest with the runtime removed, RC53 setup installed the prerequisite, exited
0, and left the noise extension present. This guest test used an administrator
account; no Windows 10 Audacity inference job has run yet.

Matching RC53 DEB and RPM artifacts were built. A fresh native Ubuntu 24.04.5
VM installed the DEB through APT, reported `0.1.0~rc53`, passed `dpkg -V`,
and exposed the setup command. In a separate native Ubuntu GUI VM, the DEB
payload's packaged setup configured DeepFilterNet3, passed the native ABI
test, and completed a four-second Audacity 4.0.2 CPU job. Its log showed
inhibitor acquisition and clean release with exit code 0.

A fresh native Fedora 45 VM installed the RC53 RPM through DNF, reported
`0.1.0-0.53.rc53`, passed `rpm -V`, and exposed the setup command. Fedora's
`cloud-init status` crashed in its Python 3.15 environment after the install;
the DNF log and independent package checks showed that installation itself
completed. Fedora Audacity GUI inference has not been run.

The RC53 Linux x86_64 portable tarball includes the same staged bridge source
and prebuilt native library, plus portable installation instructions. It was
extracted in the native Ubuntu GUI VM, its packaged setup configured
DeepFilterNet3, and a four-second Audacity 4.0.2 CPU job produced an output
WAV. The job log reported success and clean inhibitor release.

The Windows 11 x64 test host ran RC53's recommended unattended setup with
Audacity closed. It exited 0, the status file contained 0, and all five
extension directories were present. RC53's all-effect install on Windows 10,
an interactive standard-user UAC test, and additional GPU-specific checks
remain. None of these private candidates has been published as a GitHub
release.

## RC61–RC63 release check

The final prerelease check used short jobs and representative installer
selections. Large-model downloads and stereo listening checks were not repeated
on every system.

| Platform | Package and check | Result |
| --- | --- | --- |
| Windows 10 x64 guest | RC61 EXE, noise only; one-second DeepFilterNet3 CPU worker; silent uninstall | Install exit 0, valid WAV, uninstall exit 0; package and uninstall entry removed. |
| Windows 11 x64, Intel HD Graphics 620 | RC63 EXE, MusicGen mono and stereo selected; one-second installed mono GPU worker | Install exit 0, native DLL present, registered version RC63, 128,044-byte RIFF WAV. No duplicate duration parameter. |
| Ubuntu 24.04 x86_64 guest | RC61 DEB first-boot install and `dpkg -V` | Install passed, package version 0.1.0~rc61, verification clean. |
| Ubuntu 24.04 x86_64 GUI guest | RC61 portable package; Audacity 4 noise effect | Menu and dialog appeared; four-second CPU job produced an output WAV. |
| Fedora 45 x86_64 guest | RC61 RPM upgrade, package verification, short noise worker, DNF removal | Upgrade and verification passed, valid WAV, removal passed. |
| Windows installer launcher | Isolated success, failure, and cancellation paths | Success retained the new extension; failure and cancellation restored the previous extension. |

The RC63 DEB and RPM built successfully from the same Linux setup code as
RC61; the Linux package build-script changes were version updates. Windows
RC63 repaired the portable Python virtual-environment prerequisite check that
blocked RC61/RC62 on the Intel test system. The test VMs and temporary system
awake request were removed after validation. See the
[installer release notes](installer_release_notes.md) for scope and limitations.

## Post-RC63 Intel AudioSR source check

On Windows 11 x64 with Intel HD Graphics 620, the RC63 AudioSR Basic setup
preflight and installation passed using existing model assets. Audacity 4
displayed the OpenVINO Super Resolution menu entry after installation.
OpenVINO 2026.5.1 detected the GPU. The GPU inference below was a worker job
with temporary configuration, not a GUI job. The unmodified RC63 runner sent `NUM_STREAMS=1`
to the GPU plugin, which rejected it and caused CPU fallback. A source change
keeps that property on CPU and uses the GPU plugin default. With that change,
a one-second mono, one-step worker job compiled the conditioner, diffusion
model, post-quantization convolution, decoder, and vocoder on GPU. It wrote a
one-second, 48 kHz float32 mono WAV with a nonzero finite peak, then released
the Windows system-sleep request. A regression test checks the per-device
compile properties. This source change is **not in the RC63 installer**.

## v0.1.0 package check

The v0.1.0 Windows EXE includes the corrected AudioSR runner. A silent
AudioSR install on Windows 11 exited 0, its setup status was 0, and the
installed runner matched the source. The installer launcher simulations
passed success, failure rollback, and cancellation rollback. The package
compiled with Inno Setup 6.7.4.

The v0.1.0 DEB installed in Ubuntu 22.04 under WSL 2 and registered as
`install ok installed`. Its installed `openvino-bridge-setup` passed an
AudioSR preflight against Audacity 4. The RPM built and its payload includes
the native library and runner. An earlier RPM package installed, ran a short
noise worker, and uninstalled in Fedora 45; the v0.1.0 RPM was not installed
in Fedora again.

On macOS 26.4.1 Apple Silicon, Audacity 4.0.2 Universal displayed the
bridge menu. The Universal `.dylib` exported `extension_dispatch_v0` and
passed native ABI, WAV handoff, thread, and checkpoint tests. A one-second
DeepFilterNet3 CPU worker job passed. The `.pkg` completed through the Mac
Installer GUI; its package receipt, system payload, per-user extension, and
Python environment were verified. Running the installed noise bridge
command on a one-second synthetic WAV produced an output WAV. A one-second
DeepFilterNet3 CPU job in the Audacity 4 GUI added a processed track; its job
log recorded exit code 0. During this check, a stale backup extension caused
an extra `manifest.json` menu entry. The backups were moved out of Audacity's
extensions directory and the installer was changed to store future backups
outside that directory. Intel Mac inference remains untested. The Mac package
contains only CPU DeepFilterNet3 noise suppression; the other four effects
are not offered on macOS in v0.1.0.
