# Audacity 4 transcription bridge

The separate transcription extension turns a selected mono or stereo audio
range into a timed Audacity label track. It uses the existing `ggml-base.bin`
Whisper model for ordinary transcription. Enabling **Speaker labels** switches
to `ggml-small.en-tdrz.bin` and prefixes labels such as `Speaker 1: Hello`.
**Speaker labels is off by default.** The speaker name prefix is editable.

The tinydiarize model detects **speaker turns**, not persistent voice identities.
It assigns sequential speaker numbers after predicted turns, with no fixed speaker
limit. A returning speaker or missed turn can be mislabeled. The `-tdrz` model is
English only; ordinary transcription uses the multilingual base model.
Review generated labels before relying on them. No audio track is changed.

**Match returning speakers** is a separate default-off option. It
uses WeSpeaker voice embeddings for each transcribed segment to reuse a
speaker number when that voice returns, including when tinydiarize misses a
turn. There is no fixed speaker limit. Very brief or quiet speech and ambiguous
matches use `Speaker ?:`; segments shorter than 1.5 seconds can match known
voices but cannot create a new speaker. Similarity thresholds are provisional.
Segments containing multiple voices or overlapping speech can still be mislabeled.

## Validation

Windows and Ubuntu under WSL 2 Audacity 4 completed ordinary and
returning-speaker transcription on a reviewed 58-second, two-speaker recording.
The returning-speaker output assigned both voices consistently across 13 timed
segments. Linux Audacity exported the label files to its own home directory;
`~/Documents` inside WSL 2 is separate from Windows Documents. Native Linux
outside WSL 2 and Intel GPU transcription remain untested.

## Installer smoke test

Close Audacity 4 before installation. The development installers build the
native bridge and create an isolated CPU Whisper Python environment. They
keep model weights outside the extension directory and back up any previous
transcription extension. The Python environment requires network access for
its first dependency install.
On Windows CPUs without AVX2, the installer builds the Whisper binding from
source with compatible CPU flags and checks that it can load the base model
before replacing the Audacity extension. This can take several minutes.
The installer also downloads the 26.5 MB WeSpeaker ONNX model to the private
runtime directory and verifies its SHA-256. Model weights remain outside Git.
Pass `-SpeakerModel` or `--speaker-model` to verify an existing copy elsewhere.

In a Windows x64 Visual Studio Developer PowerShell with the Windows SDK:

```powershell
$project = 'C:\path\to\openvino-bridge'
& "$project\audacity4-native\install_windows_transcription.ps1" -CheckOnly
& "$project\audacity4-native\install_windows_transcription.ps1"
```

On Linux or WSL 2:

```bash
cd /path/to/openvino-bridge
bash audacity4-native/install_linux_transcription.sh --check-only
bash audacity4-native/install_linux_transcription.sh
```

The Linux installer runs a Whisper model-load and inference smoke test before
replacing the extension. If the installed Whisper binding exits with an illegal
CPU instruction (exit 132), it rebuilds that binding from source with portable
CPU settings and repeats the smoke test. The build tools are installed in the
isolated transcription environment. If Python development headers are missing
on an apt-based system, the installer prompts through sudo to install the
matching `pythonX.Y-dev` package. This can take several minutes.
For source builds, the Linux installer also configures the transcription
launcher to find Whisper's shared libraries inside its isolated environment.

The default model root is discovered from the existing AudioSR bridge config.
Pass `-ModelRoot` (PowerShell) or `--model-root` (Bash) if models live elsewhere.
Both `ggml-base.bin` and `ggml-small.en-tdrz.bin` are required for the full
dialog. The installer does not modify the existing AudioSR, denoiser, or
music separation extensions.

If an earlier Windows transcription install appeared under Analyze, close
Audacity 4 and run `audacity4-native/repair_windows_transcription_registry.ps1`
in PowerShell. Audacity can keep the old Analyzer category after a plugin
rescan. The repair removes only the cached transcription entry, backs up the
plugin registry, and lets Audacity discover the installed Effect entry on
next launch.

For an earlier Linux install cached under Analyze, close Audacity 4 and run
`python3 audacity4-native/repair_linux_transcription_registry.py` from the
repository root, then restart Audacity. The repair backs up the plugin registry
and removes only the stale transcription entry; Audacity rediscovers the Effect.

After restarting Audacity 4, select speech audio and run **Effect → Extension
→ OpenVINO Bridge → OpenVINO Whisper Transcription**. First test with Speaker
labels off, then with it on.
Finally enable Match returning speakers on a recording where the first voice
returns after another voice. Check timing, text, and prefixes in the new label
track. Jobs retain `input.wav`, `transcript.json`,
and a process log in the configured job directory for diagnosis.

## Current inference routes

The initial installer enables CPU inference on Windows and Linux. The worker
has a conditional Intel OpenVINO encoder path, but the ordinary prebuilt
`pywhispercpp` wheels are CPU builds. Intel GPU will require an OpenVINO-enabled
build of the binding plus validation before the GPU option is enabled. No AMD
GPU route is claimed for transcription yet. These routes are separate from
the already working AMD GPU music separation bridge.

WeSpeaker matching currently uses ONNX Runtime CPU on both operating systems.
Its [reference inference path](https://github.com/wenet-e2e/wespeaker/blob/master/wespeaker/bin/infer_onnx.py)
defines the 16 kHz, 80-bin Kaldi filterbank input. The [model and checksum](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34/blob/main/voxceleb_resnet34.onnx)
are pinned in the downloader.
