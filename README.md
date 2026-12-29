# OpenVINO Bridge for Audacity 4

OpenVINO Bridge brings five audio tools to Audacity 4 on Windows, Linux, and
macOS:

- **Improve audio:** AudioSR super resolution and DeepFilterNet noise suppression.
- **Work with music:** HTDemucs stem separation and MusicGen music generation.
- **Work with speech:** Whisper transcription, with optional speaker matching.

**[Download the latest release](https://github.com/nshid/openvino-bridge-audacity/releases/latest)**
· [Installation](#installation) · [Device support](#effects-and-device-support)

Audacity 4 workflows have been tested on Windows and Ubuntu under WSL 2. The
macOS installer offers CPU choices for all five tools; DeepFilterNet3 also
passed short Apple Silicon CPU and GPU tests. See the
[v1.1.1 release notes](docs/release_v1.1.1.md) for the current update and
tested routes.

This is an independent project and is not affiliated with Audacity, Intel, or
AudioSR.

## Contents

- [Effects and device support](#effects-and-device-support)
- [Installation](#installation)
- [Audacity 4 menus](#audacity-4-menus)
- [Using AudioSR](#using-audiosr)
- [Noise suppression](#noise-suppression)
- [Music separation development](#music-separation-development)
- [Music generation development](#music-generation-development)
- [Whisper transcription](#whisper-transcription)
- [Validation and limitations](#validation-and-limitations)
- [Release readiness](#release-readiness)
- [Release packages](#release-packages)
- [Source archive](#source-archive)
- [Documentation and development](#documentation-and-development)
- [Support the project](#support-the-project)
- [License](#license)
- [Upstream projects](#upstream-projects)

## Effects and device support

| Effect | Windows | Linux | AMD CPU | AMD GPU | Intel GPU |
| --- | --- | --- | --- | --- | --- |
| AudioSR Basic | Audacity 4 adapter working | Audacity 4 source build working; WSL 2 DirectML full-song CLI tested | CPU route available; full-song CPU test pending | DirectML on Windows and WSL 2; RX 550 tested | A one-second worker job completed on HD Graphics 620 with OpenVINO 2026.5.1 after the compile fix included in v0.1.0; the effect dialog does not expose an Intel GPU choice yet |
| AudioSR Speech | Audacity 4 adapter available | OpenVINO CPU source build available | CPU route available; validation pending | GPU route not validated | This bridge currently runs the Speech model on CPU; Intel GPU Speech inference is not validated |
| DeepFilterNet3 noise suppression | Short Audacity 4 CPU job completed; output passed listening review | WSL 2 Audacity 4 CPU job completed; short output passed listening review | AMD A6-5400K CPU job completed under WSL 2 | AMD GPU route unavailable through OpenVINO | Audacity 3's OpenVINO 2024.6.0 compiled all three stages on HD Graphics 620, but a four-second GPU worker job exceeded 240 seconds; CPU finished in eight seconds. Use CPU on that GPU |
| HTDemucs music separation | Short Audacity 4 AMD GPU job added four stems; RX 550 DirectML full-song standalone test passed | WSL 2 Audacity 4 CPU job completed; Windows DirectML handoff available for AMD GPU trial | ONNX CPU two-window four-stem output validated on Windows and WSL 2 | Windows RX 550 Audacity 4 short job passed; WSL 2 AMD GPU GUI test pending | OpenVINO GPU choice wired when models and runtime are installed; Audacity 4 Intel hardware validation pending |
| Whisper transcription | CPU transcription, timed labels, and returning-speaker matching tested in Audacity 4 | CPU transcription and returning-speaker matching tested in Ubuntu WSL 2 Audacity 4 | Tested on an AMD CPU under WSL 2 | No GPU route validated | OpenVINO GPU binding pending |
| Music generation | Five-minute mono CPU output reviewed; 60-second stereo AMD GPU Audacity 4 job passed listening review | Ubuntu WSL 2 CPU tests and a 60-second stereo AMD GPU Audacity 4 job completed; final GPU WAV matched Windows byte for byte; native Linux GPU pending | CPU route accepts up to five minutes | Stereo DirectML route tested in Windows and WSL 2; the WSL job took about three times as long on the tested system | One-second mono plus one- and five-second stereo GPU worker jobs completed on HD Graphics 620 with OpenVINO 2024.6.0. A five-second stereo Audacity 4 GPU job passed listening review, and the RC63 installer produced a one-second mono GPU WAV. The 2026.4.1 runtime failed decoder shape inference on that GPU |

On WSL 2, AudioSR Basic uses PyTorch with DirectML on the tested AMD GPU; the
Windows bridge uses compiled DirectML models. WSL 2 reaches the Windows GPU
driver through DirectML; this does **not** establish AMD GPU support on native
Linux. OpenVINO detects Intel GPUs, but model support depends on the GPU, model,
and runtime version. On HD Graphics 620, AudioSR Basic completed a one-second
GPU worker job with the post-RC63 source fix; with the Audacity 3 OpenVINO
2024.6.0 runtime, DeepFilterNet3
compiled but exceeded the bounded worker runtime, while MusicGen completed a
short GPU worker job. Other
device and precision combinations are described in the
[Linux development notes](docs/linux.md).

| macOS package | Available now | Validation and limits |
| --- | --- | --- |
| Noise suppression | DeepFilterNet2, DeepFilterNet3, and DenseUNet CPU choices; Apple GPU for DeepFilterNet3 on Apple Silicon | v1.1.0 package installed both routes; four-second CPU and Apple GPU jobs and a short Audacity 4 GPU job passed |
| AudioSR | Basic and Speech CPU choices | Mac inference and listening review pending |
| Music separation | HTDemucs CPU choice | Mac inference and listening review pending |
| Whisper transcription | Base, Small, Small English, Medium, Large v1/v2/v3, and optional speaker matching | Mac inference and label review pending |
| Music generation | Small mono and stereo CPU choices | Mac inference and listening review pending |

The macOS package is Universal for Apple Silicon and Intel Macs. Other Mac
effects use CPU; AMD DirectML precision choices apply to Windows and WSL 2.
See [Mac installation](docs/macos_installer.md).

## Installation

Install [Audacity 4](https://www.audacityteam.org/download/) first. The
[v1.1.1 release](https://github.com/nshid/openvino-bridge-audacity/releases/tag/v1.1.1)
provides a Windows x64 setup EXE, Linux x86_64 DEB, RPM, and portable archive,
and a macOS Universal PKG. The Mac package offers CPU choices for all five
effects and Apple GPU for DeepFilterNet3. The v1.1.1 release carries forward
the v1.1.0 Mac PKG; the new mono music-separation input is available in the
v1.1.1 Windows and Linux packages only.
It downloads selected models and Python dependencies during setup; the small
installer files are not offline bundles. See the
[v1.1.1 release notes](docs/release_v1.1.1.md) for tested systems,
prerequisites, and limits. Development bundle entry points are also available:

- **Windows:** Run `audacity4-native/install_bridge.ps1 -CheckOnly` from an x64
  Visual Studio Developer PowerShell, then run it without `-CheckOnly`. The
  existing AudioSR extension is preserved. See the
  [bundle installation guide](docs/install_bundle.md) for model paths and
  effect selection.
- **Linux:** Follow the [Linux setup guide](docs/linux.md) to install AudioSR,
  then run `bash audacity4-native/install_bridge.sh --check-only` and repeat
  without `--check-only`. The bundle can refresh AudioSR and install the other
  effects. Native Linux AMD and NVIDIA GPU routes still need hardware validation.

Close Audacity before installing or updating the extension. Model weights,
drivers, and job files live outside the repository and are not bundled here.

## Audacity 4 menus

Audio effects appear under **Effect → Extension → OpenVINO Bridge**:

![OpenVINO Bridge effects in Audacity 4](docs/images/audacity4-effect-menu.png)

Music generation appears under **Generate → Extension → OpenVINO Bridge** and
does not require an existing audio track:

![OpenVINO Bridge music generation in Audacity 4](docs/images/audacity4-generate-menu.png)

## Using AudioSR

In Audacity 4, select audio and open **Effect → Extension → OpenVINO Bridge →
OpenVINO Super Resolution**. Choose **Basic** for general audio, including
music, or **Speech** for voice. The dialog offers steps, guidance, seed,
precision where installed, **Match source RMS**, and **Prevent system sleep**.
The effect writes a new 48 kHz track so you can compare it with the original.
See the [usage guide](docs/Usage.md) before processing a full song.

The default-on sleep option holds a request only while the job runs. The display
may still turn off. The local `bridge_config.json` controls the default and the
maximum job duration; it does not permanently change the system power plan.

## Noise suppression

The DeepFilterNet3 speech noise suppression adapter adds a new track at the
source sample rate. The CPU worker and native handoff passed short synthetic
checks; short Windows and WSL Audacity 4 CPU clips passed listening review. Intel GPU validation remains. See the
[noise suppression guide](docs/noise_suppression.md) for models and setup.

## Music separation development

The HTDemucs Audacity 4 extension adds stereo drums, bass, other, and vocals
tracks from a selected 44.1 kHz mono or stereo track. Mono input is duplicated
to stereo for the model. Windows offers CPU, AMD GPU, and an
Intel GPU route when OpenVINO assets are configured. Linux offers CPU and can
expose Intel GPU when the same assets are available. WSL 2 can expose AMD GPU
when the installed Windows DirectML worker passes an interop preflight; this
uses the Windows driver and is not native Linux AMD GPU support. The Windows AMD GPU
Audacity 4 short job added four tracks. The Windows DirectML worker completed a
136.68-second standalone song, and a short WSL 2 CPU output matched the
Windows CPU output sample for sample. The Linux CPU GUI job completed; WSL 2
AMD GPU and Intel GPU hardware tests remain. The fixed 7.8-second model input makes even short CPU
trials costly. See the [music separation notes](docs/music_separation.md) for
setup and limits.

## Music generation development

MusicGen generates one to 300 seconds of mono or stereo, 32 kHz audio from a
text prompt. A five-minute Windows CPU mono run completed and passed listening
review. The Windows and Ubuntu WSL 2 Audacity 4 GUI extensions completed
60-second stereo AMD GPU jobs; the listener approved the Windows output and
found the Linux output acceptable. The two final WAV files were byte-identical.
Both routes use a Windows DirectML decoder with OpenVINO CPU stages; the WSL
route launches a persistent Windows worker and is not native Linux AMD GPU
inference. The Windows job took about 81 minutes and the WSL-launched job about
247 minutes on the tested system. Native Linux MusicGen supports CPU and can
select a detected Intel OpenVINO GPU for decoding without WSL; the Intel GPU
route also exists on Windows. The development installers expose that device
only when OpenVINO detects it. The tested Intel GPU route uses OpenVINO
2024.6.0; native Linux Intel GPU hardware remains unvalidated for MusicGen. See the
[music generation guide](docs/music_generation.md) for installation and tests.

## Whisper transcription

The transcription extension adds timed labels to the project. Ordinary
transcription and optional returning-speaker matching completed in Windows
and Ubuntu WSL 2 Audacity 4 on a reviewed two-speaker recording. The matching
option reused the correct speaker numbers when voices returned. The current
installer uses CPU inference; Intel GPU transcription still requires an
OpenVINO-enabled Whisper binding and hardware validation. See the
[transcription guide](docs/transcription.md) for installation and limitations.

## Validation and limitations

AudioSR Basic completed a 136.68-second stereo WSL 2 DirectML run on Ubuntu
22.04 and a Radeon RX 550 with FP32, 100 steps, guidance 2.6, and 5.12-second
windows. The output passed file and level checks, and a listening review found
it sounded good. This was a checkpointed CLI run. A full-song Audacity effect
run and native Linux GPU run remain to be done. See
the [full-song test notes](docs/linux.md#full-song-wsl-directml-basic-check).

AudioSR can change the texture of music. Compare the generated track with the
source before using it in a final master.

## Release readiness

Earlier packages passed representative installation and short-job checks; the
v1.1.0 packages were rebuilt from one source revision and passed package
metadata checks. See the [v1.1.0 release notes](docs/release_v1.1.0.md) for
which installer flows were exercised on that exact build.
Hardware and model combinations beyond the tested routes remain open work;
see the release notes before choosing them.

| Deliverable | Current evidence | Remaining check |
| --- | --- | --- |
| Source release candidate | Audacity 4 effects ran on Windows and Ubuntu under WSL 2 using development setup scripts and external models. | Source archive setup on more systems. |
| Windows EXE setup | Noise-only install and uninstall passed in Windows 10; MusicGen installed on Windows 11 with an Intel GPU and produced a one-second mono GPU WAV. The v0.1.0 EXE installed AudioSR successfully. Installer success, failure, and cancel rollback simulations passed. | Broader GUI and optional-model coverage; trusted signing. |
| Linux DEB/RPM setup | DEB installed on Ubuntu 24.04; portable setup produced a four-second Audacity 4 GUI noise output. RPM installed, ran a short CPU noise job, and uninstalled on Fedora 45. The v0.1.0 DEB installed in WSL 2; its setup preflight passed. | More distributions and native GPU hardware checks. |
| Optional models | DeepFilterNet2 and DenseUNet passed short Windows/Linux CPU comparisons. Whisper Small, Small English, Medium, and Large v1–v3 passed worker inference checks; MusicGen Small mono/stereo has targeted tests. | Run Audacity 4 GUI jobs for selected optional variants. |
| GPU coverage | AMD DirectML routes were tested on Windows and WSL 2 for specific effects. Intel HD Graphics 620 completed an AudioSR Basic GPU model inference and short mono and stereo MusicGen GPU worker jobs from the RC60 packaged extension with OpenVINO 2024.6.0. Its five-second stereo MusicGen Audacity 4 GUI job passed listening review. DeepFilterNet3 compiled on that runtime but timed out during its short GPU job. | Check other Intel effect routes and native Linux GPU routes. Virtual machines without GPU access cannot establish this. |
| macOS | The v1.1.0 Universal PKG installed DeepFilterNet3 CPU and Apple GPU on Apple Silicon; four-second packaged jobs and a short Audacity 4 GPU GUI job passed. All choice-to-effect mappings passed contract checks. | Mac GUI and listening tests for the other model choices; Intel Mac inference and other Apple GPU backends. |

The [installer validation matrix](docs/installer_e2e_validation.md) and
[public readiness checklist](docs/public_readiness.md) track the release gates.
A source archive does not include model weights or a packaged installer.

## Release packages

The [v1.1.1 release](https://github.com/nshid/openvino-bridge-audacity/releases/tag/v1.1.1)
contains installers for Windows, Linux, and macOS together.
The macOS installer is the unchanged v1.1.0 package, labeled with its original
version; the focused v1.1.1 fix is in the Windows and Linux packages.
Windows and Mac installers are unsigned. Models and Python packages download
during setup, so allow enough disk space and a stable connection. Read the
[v1.1.1 release notes](docs/release_v1.1.1.md) and
[Mac installation guide](docs/macos_installer.md) for the exact test matrix.

## Source archive

GitHub's source ZIP and tarball for a tagged release contain the bridge
source and development scripts. Follow [development bundle installation](docs/install_bundle.md)
and the [Linux setup guide](docs/linux.md). Read the
[source notes](docs/source_release_notes.md) for tested configurations,
external dependencies, and known limits before installing.

## Documentation and development

`audacity4-native/` contains the Audacity extension, `effects/` the model
workers, `tests/` the automated checks, and `docs/` the guides. Isolated trials
live in `experiments/`. Workstation-specific scripts and job data are excluded
from Git. See [effect status](docs/effects.md),
[contributing](CONTRIBUTING.md), and the
[public readiness checklist](docs/public_readiness.md). The wiki Home source is
in `docs/Home.md` and is published in the GitHub wiki.

## Support the project

Support development through [Buy Me a Coffee](https://buymeacoffee.com/nshidbaby)
or visit [Darkhorse AI Music](https://www.youtube.com/@darkhorseaimusic) on
YouTube.

## License

The bridge source is licensed under [GNU GPL version 3 only](LICENSE).
Audacity, model weights, and other dependencies have their own licenses.

## Upstream projects

- [Audacity downloads](https://www.audacityteam.org/download/), including
  Windows installer and portable builds
- [Intel's OpenVINO Audacity plugin](https://github.com/intel/openvino-plugins-ai-audacity)
- [OpenVINO](https://github.com/openvinotoolkit/openvino)
- [AudioSR](https://github.com/haoheliu/versatile_audio_super_resolution)
