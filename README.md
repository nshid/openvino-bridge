# OpenVINO Bridge for Audacity 4

An independent project bringing OpenVINO audio effects to Audacity 4 on Windows
and Linux. AudioSR Super Resolution, DeepFilterNet3 noise suppression,
HTDemucs music separation, Whisper transcription, and MusicGen have passed
Audacity 4 tests on Windows and Ubuntu under WSL 2. This
project is in development; release installers will appear on
[Releases](https://github.com/nshid/openvino-bridge/releases) after clean-machine
testing. The project is not affiliated with Audacity, Intel, or AudioSR.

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
- [Source release candidate](#source-release-candidate)
- [Documentation and development](#documentation-and-development)
- [Support the project](#support-the-project)
- [License](#license)
- [Upstream projects](#upstream-projects)

## Effects and device support

| Effect | Windows | Linux | AMD CPU | AMD GPU | Intel GPU |
| --- | --- | --- | --- | --- | --- |
| AudioSR Basic | Audacity 4 adapter working | Audacity 4 source build working; WSL 2 DirectML full-song CLI tested | CPU route available; full-song CPU test pending | DirectML on Windows and WSL 2; RX 550 tested | OpenVINO GPU route available |
| AudioSR Speech | Audacity 4 adapter available | OpenVINO CPU source build available | CPU route available; validation pending | GPU route not validated | OpenVINO GPU route available |
| DeepFilterNet3 noise suppression | Short Audacity 4 CPU job completed; output passed listening review | WSL 2 Audacity 4 CPU job completed; short output passed listening review | AMD A6-5400K CPU job completed under WSL 2 | AMD GPU route unavailable through OpenVINO | OpenVINO GPU route implemented; hardware validation pending |
| HTDemucs music separation | Short Audacity 4 AMD GPU job added four stems; RX 550 DirectML full-song standalone test passed | WSL 2 Audacity 4 CPU job completed; Windows DirectML handoff available for AMD GPU trial | ONNX CPU two-window four-stem output validated on Windows and WSL 2 | Windows RX 550 Audacity 4 short job passed; WSL 2 AMD GPU GUI test pending | OpenVINO GPU choice wired when models and runtime are installed; Audacity 4 Intel hardware validation pending |
| Whisper transcription | CPU transcription, timed labels, and returning-speaker matching tested in Audacity 4 | CPU transcription and returning-speaker matching tested in Ubuntu WSL 2 Audacity 4 | Tested on an AMD CPU under WSL 2 | No GPU route validated | OpenVINO GPU binding pending |
| Music generation | Five-minute mono CPU output reviewed; 60-second stereo AMD GPU Audacity 4 job passed listening review | Ubuntu WSL 2 CPU tests and a 60-second stereo AMD GPU Audacity 4 job completed; final GPU WAV matched Windows byte for byte; native Linux GPU pending | CPU route accepts up to five minutes | Stereo DirectML route tested in Windows and WSL 2; the WSL job took about three times as long on the tested system | OpenVINO GPU decoder route wired when an Intel GPU is detected; Audacity 4 hardware validation pending |

On WSL 2, AudioSR Basic uses PyTorch with DirectML on the tested AMD GPU; the
Windows bridge uses compiled DirectML models. WSL 2 reaches the Windows GPU
driver through DirectML; this does **not** establish AMD GPU support on native
Linux. OpenVINO already supports Intel GPUs; the bridge exposes its GPU device
route. An optional bridge check on Intel GPU hardware can be done later. Other
device and precision combinations are described in the
[Linux development notes](docs/linux.md).

## Installation

No release installer is published yet. Install
[Audacity 4](https://www.audacityteam.org/download/) first. Development bundle
entry points install the selected effects into an existing AudioSR bridge:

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

The HTDemucs Audacity 4 extension adds drums, bass, other, and vocals tracks
from a selected 44.1 kHz stereo track. Windows offers CPU, AMD GPU, and an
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
only when OpenVINO detects it. Intel GPU inference and native Linux hardware
remain unvalidated for MusicGen. See the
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

This project has completed selected Audacity 4 effect runs on Windows and
Ubuntu under WSL 2. A source release candidate records that tested work.
The installers are separate candidates with their own validation gates.

| Deliverable | Current evidence | Remaining check |
| --- | --- | --- |
| Source release candidate | Audacity 4 effects ran on Windows and Ubuntu under WSL 2 using development setup scripts and external model files. | Test installation from the tagged source archive on another Windows 11 system and native Linux. |
| Windows EXE setup | Installer logic passed isolated success, failure, and cancellation simulations on Windows 11. | Complete a real Audacity 4.04 install, selected model downloads, effect jobs, upgrade, and uninstall on the target system. |
| Linux DEB/RPM setup | Development installation and WSL 2 effect runs passed; package candidates were built. | Complete native DEB and RPM installation, upgrade, effect jobs, and removal. |
| GPU coverage | AMD DirectML routes were tested on Windows and WSL 2 for specific effects. | Validate Intel GPU and native Linux GPU routes on their target hardware. |

The [public readiness checklist](docs/public_readiness.md) tracks the release
gates. A source archive does not include model weights or a packaged installer.

## Source release candidate

GitHub's source ZIP and tarball for a tagged candidate contain the bridge
source and development scripts. Follow [development bundle installation](docs/install_bundle.md)
and the [Linux setup guide](docs/linux.md). Read the
[source candidate notes](docs/source_release_notes.md) for tested configurations,
external dependencies, and known limits before installing.

## Documentation and development

`audacity4-native/` contains the Audacity extension, `effects/` the model
workers, `tests/` the automated checks, and `docs/` the guides. Isolated trials
live in `experiments/`. Workstation-specific scripts and job data are excluded
from Git. See [effect status](docs/effects.md),
[contributing](CONTRIBUTING.md), and the
[public readiness checklist](docs/public_readiness.md). The wiki Home source is
in `docs/Home.md`; a GitHub wiki will follow when the repository becomes public.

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
