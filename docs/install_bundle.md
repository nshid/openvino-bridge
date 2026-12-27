# Audacity 4 development bundle installer

The bundle installers run the existing effect installers in order. They do not
bundle model weights or Audacity itself. Close Audacity before installation.
The current Windows bundle requires an existing AudioSR bridge configuration;
the Linux bundle also uses the existing AudioSR configuration and can refresh
that extension. These are development installers. The MusicGen selection passed
tests from private release candidate archives on both platforms; clean-machine
bundle installation remains untested.

## Windows

Use an x64 Visual Studio Developer PowerShell with the Windows SDK. The
`-VsDevShell` option can activate one in the same session. From the repository
root, check MusicGen prerequisites and then install:

```powershell
& .\audacity4-native\install_bridge.ps1 `
  -Effects MusicGeneration `
  -MusicGenModelRoot '<path-to-musicgen-models>' `
  -VsDevShell '<path-to-Launch-VsDevShell.ps1>' -CheckOnly
& .\audacity4-native\install_bridge.ps1 `
  -Effects MusicGeneration `
  -MusicGenModelRoot '<path-to-musicgen-models>' `
  -VsDevShell '<path-to-Launch-VsDevShell.ps1>'
```

To select other effects, pass an array such as
`-Effects NoiseSuppression,MusicSeparation,Transcription,MusicGeneration`.
The default is all effects. Music separation needs `-MusicCpuModel` pointing
to the ONNX export and its adjacent external weight data. Optional
`-MusicDmlModel` supplies the DirectML export. `-WhisperModelRoot` overrides
the Whisper model directory. `-RuntimeDir` and `-ExtensionRoot` override the
user profile defaults. Windows AudioSR is detected and preserved; the bundle
does not yet bootstrap it on a clean Windows machine.
MusicGen accepts `-MusicGenIntelGpu Auto|Enable|Disable` and
`-MusicGenAmdGpu Auto|Enable|Disable`. Intel decoding uses the OpenVINO device
reported at installation; `Enable` requires that device to be present.

## Linux

Install the AudioSR bridge first using the [Linux guide](linux.md). From the
repository root, check MusicGen prerequisites and then install:

```bash
bash audacity4-native/install_bridge.sh --effects musicgen \
  --musicgen-model-root '/path/to/musicgen' --check-only
bash audacity4-native/install_bridge.sh --effects musicgen \
  --musicgen-model-root '/path/to/musicgen'
```

Use `--effects audiosr,noise,music,transcription,musicgen` for the complete
development bundle. `audiosr` or `noise` refreshes the base Linux installer,
which installs noise suppression too. Music separation requires
`--music-model /path/to/htdemucs_fwd.onnx` and its adjacent external weight
data. `--whisper-model-root` and `--runtime-dir` override their defaults.
For native Linux Intel GPU, pass `--musicgen-intel-gpu enable` and
`--musicgen-amd-gpu disable`; for native Linux CPU only, disable both GPU
routes. The default `auto` exposes an Intel GPU only when OpenVINO detects one.
AMD DirectML is available only through the configured Windows worker on WSL 2.
Check-only mode reports selected assets without changing an extension. Each effect
installer backs up its prior extension during an actual install.

## Bundle validation

The MusicGen selection completed a check-only and an actual reinstall through
both bundle entry points on Windows and Ubuntu WSL 2. The same checks and
actual reinstalls passed after extracting the `0.1.0-rc2` Windows ZIP and
Linux tar.gz. Both installed native
libraries passed the Audacity 4 ABI and WAV handoff checks. Both also accepted
the 15,000-token (300-second) setting boundary and rejected out-of-range
values before launching a worker. The Windows all-effects check-only path
completed with the current model assets. The Linux all-effects check-only path
did not run because WSL timed out while creating its VM; the Linux MusicGen
selection had already installed successfully. The earlier `0.1.0-rc1` Linux
archive exposed CRLF shell scripts and could not run. The candidate packager
now rejects CRLF scripts; the corrected `0.1.0-rc2` archive installed.
These installer checks do not establish a completed 300-second generation.

## MusicGen duration and test status

The Windows and Linux MusicGen dialogs use Audacity's built-in **Duration**
control at the bottom of the Generate dialog. Set it to a whole number of
seconds from **1–300**. Both installers set a 36-hour maximum job duration.
These are configured limits.
Completed tests include a 300-second Windows CPU mono job, 60-second stereo
AMD GPU jobs in the Windows and Ubuntu WSL 2 Audacity 4 GUIs, and shorter CPU
and stereo continuation checks. The two 60-second GPU outputs were byte-identical
and passed listening review. WSL launched a Windows DirectML worker; this is
not a native Linux AMD GPU test. On the tested system the Windows GPU GUI job
took about 81 minutes and the WSL-launched job about 247 minutes. The cause of
that speed difference is not established. Native Linux GPU hardware and a
300-second stereo GPU job remain untested. Allow ample time for long jobs.

Restart Audacity after installing. The four audio effects are under
**Effect → Extension → OpenVINO Bridge**; MusicGen is under
**Generate → Extension → OpenVINO Bridge**.

## Release candidate archive check

After committing source changes, package a private candidate with:

```powershell
python audacity4-native/package_release.py --version 0.1.0-rc2 `
  --allow-unlicensed-candidate
```

The ignored `release/` directory receives a Windows ZIP, Linux tar.gz,
`SHA256SUMS`, and `SOURCE_COMMIT`. Extract each archive to a fresh directory,
run the check-only command from that directory, then test a selected effect
installation. The archives use external model directories and still require
the platform build prerequisites listed above. They are private test assets
until licensing, clean-machine installation, and release validation are done.
