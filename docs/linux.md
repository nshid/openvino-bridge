# Linux development port (Audacity 4, x86_64)

This is a source build for testing, not a Release installer. It retains the
Basic and Speech interface. Models, Python environments, and drivers are not
bundled. The installer builds a native extension, checks the selected GPU, and
places job files in a writable runtime directory. Close Audacity before an
install or update.

Audacity 4.0.2's x86_64 AppImage was checksum-verified and launched on WSL 2.
Basic FP32 DirectML completed a 100-step, 136.68-second stereo CLI job on the
RX 550 at 5.12-second windows. A 50-step mono job sounded good, while a
two-step operation check sounded squeaky.

| Linux backend | Device | Hardware | Status |
| --- | --- | --- | --- |
| OpenVINO | `CPU` | x86_64 CPU | Source build and CLI tested |
| OpenVINO | `GPU` or `GPU.N` | Intel graphics | OpenVINO Intel GPU route available; bridge-specific run can be checked later |
| Upstream PyTorch | `CUDA` | NVIDIA | Experimental; hardware test pending |
| Upstream PyTorch | `ROCM` | AMD | Experimental; hardware test pending |
| Bounded PyTorch stages | `DML` | AMD, Intel, or NVIDIA in WSL 2 | Experimental Basic path; RX 550 FP32 full-song CLI job completed after resume |

WSL DirectML uses `torch-directml` with the **Windows GPU driver**. It is a
tested option on this RX 550, and it still uses PyTorch for the AudioSR models.
DirectML is the GPU execution backend, not a separately trained AudioSR model.
The model checkpoint and the bridge's conditioning, seed, diffusion-step,
vocoder, and output-level choices determine the audio; changing the GPU backend
alone does not guarantee a quality change.
Native Ubuntu with Wine is a separate, unvalidated experiment: Wine would need
to run a Windows Python/DirectML worker, and its Direct3D 12 implementation
would translate GPU calls to Vulkan. This has not been shown to run AudioSR or
match Windows output, and the Linux installer does not offer Wine as a device.
Testing Wine inside WSL would not validate native Ubuntu because it would
still depend on the WSL graphics stack.

OpenVINO's GPU device targets Intel graphics. CUDA and ROCm use the upstream
PyTorch pipeline. WSL DirectML Basic uses separate conditioner, DDIM, VAE,
and vocoder processes, loading one GPU model at a time and writing checkpoints
for resume. The 1.28-second DML window is experimental; the RX 550 jobs above
used 5.12-second windows. One full-song WSL DirectML CLI job completed after
checkpointed resume; a full-song Audacity effect run remains unverified. The
effect defaults to FP32; FP16 DDIM inference
is experimental. FP16 keeps the DDIM state and saved checkpoints in FP32. A
20-step stereo FP16 trial completed, but listening and longer runs are pending.
The effect's **Prevent system sleep** checkbox defaults on and applies to each
job; clearing it leaves the machine's normal sleep behavior in place.

## Open Audacity 4 on Ubuntu or WSL 2

The bridge extension needs a **Linux Audacity 4 process**. The Windows Audacity
installation cannot load the Linux `.so` extension. On WSL 2, WSLg displays the
Linux application on the Windows desktop. Install the official x86_64 AppImage
in the Linux home directory and launch it from the Ubuntu shell:

```bash
sudo apt update
sudo apt install -y curl libfuse2 libasound2 libopengl0 libjack-jackd2-0 libnss3
mkdir -p "$HOME/Applications"
curl -fL 'https://github.com/audacity/audacity/releases/download/Audacity-4.0.2/audacity-linux-4.0.2-x86_64.AppImage' \
  -o "$HOME/Applications/audacity-4.0.2-x86_64.AppImage"
printf '%s  %s\n' \
  'a5f8787aa13cdb500a60fc013403b986776876b960cca962bc6e7fff066172f3' \
  "$HOME/Applications/audacity-4.0.2-x86_64.AppImage" | sha256sum -c -
chmod +x "$HOME/Applications/audacity-4.0.2-x86_64.AppImage"
"$HOME/Applications/audacity-4.0.2-x86_64.AppImage" --version
"$HOME/Applications/audacity-4.0.2-x86_64.AppImage"
```

The checksum and download are from the [official Audacity Linux download
page](https://www.audacityteam.org/download/linux/). If WSL does not show the
window, verify WSLg with the [Microsoft GUI application
guide](https://learn.microsoft.com/en-us/windows/wsl/tutorials/gui-apps).
Close Audacity before running the bridge installer; launch the same AppImage
again after installation. Keep the Linux project, virtual environment, and job
directory on the Linux filesystem for normal use.

### WSLg playback

WSLg sends sound through PulseAudio. If Audacity imports audio but does not
play it, install the ALSA-to-Pulse bridge and set Pulse as ALSA's default:

```bash
sudo apt install -y libasound2-plugins pulseaudio-utils alsa-utils
printf 'pcm.!default pulse\nctl.!default pulse\n' > "$HOME/.asoundrc"
pactl get-default-sink
```

The sink should be `RDPSink`. Restart Audacity after this change, open **Audio
setup**, and choose the Pulse or default playback device. Test with a short
generated tone before testing the effect. This is a WSLg audio configuration;
it is not needed for a normal Linux desktop with a working audio device. See
[Microsoft's WSLg audio architecture](https://github.com/microsoft/wslg#pulse-audio-plugin).

## Prerequisites

On Ubuntu, the installer can install `build-essential`, `ffmpeg`, and
`python3-venv` through `sudo`, then create an isolated Python environment.
Other distributions should provide these tools first. Close Audacity before
running the installer.

The default OpenVINO CPU install prepares `numpy`, `openvino`, `torch`, and
`torchaudio` in its own virtual environment. Supply the official OpenVINO
AudioSR model tree if it is not found automatically. Pass the parent of
`audiosr` as `--models`. Both `basic/ddpm.xml` and `speech/ddpm.xml`, their
`.bin` files, shared models, and `mel_24000_cpu.raw` must be present. For
Intel GPU, install the [Intel graphics runtime](https://docs.openvino.ai/2026/get-started/install-openvino/configurations/configurations-intel-gpu.html)
first and verify `ov.Core().available_devices` includes a GPU.

For NVIDIA and AMD ROCm, prepare a matching PyTorch and `audiosr` environment
using the [official PyTorch selector](https://pytorch.org/get-started/locally/)
and pass `--python` and a local upstream Basic `--checkpoint`. For WSL DirectML,
the Ubuntu installer can provision its own experimental environment and
download the upstream Basic checkpoint. Check model distribution
terms before redistributing weights. The installer refuses a vendor wheel that
cannot see its GPU. For WSL NVIDIA, first follow the
[NVIDIA WSL driver instructions](https://docs.nvidia.com/cuda/wsl-user-guide/).
ROCm in WSL and Intel graphics in WSL depend on your driver and WSL setup;
these combinations have not been tested here.

For WSL DirectML, use Windows 11, WSL 2, and a Windows DirectX 12 GPU driver.
The installer
checks `/dev/dxg` and executes a small DirectML convolution before changing
the extension. The RX550 WSL probe passed this check, but a full model load
exhausted the test WSL instance's RAM and swap before inference. The
Basic checkpoint holds about 5.75 GiB of model tensors, exceeding this RX550's
4 GiB local VRAM when loaded as one PyTorch model. The bounded backend loads
only one neural stage at a time, reusing its model for up to four windows.
The DirectML route
does not work on a native Linux installation. See
[Microsoft's WSL PyTorch DirectML guide](https://learn.microsoft.com/en-us/windows/ai/directml/pytorch-wsl).

The [upstream installation guide](https://github.com/haoheliu/versatile_audio_super_resolution#installation)
lists `audiosr==0.0.7`. Its dependency pins are old; the experimental DML
bootstrap uses Python 3.10 and a matching Torch/DirectML build. Isolated stage
inference has been validated on the RX550 as described below. The installed
effect routes DirectML Basic to bounded stages. A later Audacity test reached
the vocoder stage but the Windows host restarted with bugcheck `0x1CA` before
the first vocoder window completed. This does not identify the faulty driver.

### Bounded DirectML stage probes

On an RX550 under WSL 2, four isolated stage probes loaded only the weights
they needed and completed DirectML inference. They used synthetic tensors,
separate model processes, a host RAM floor, and a timeout. The tests compare
the same stage on CPU and GPU; the relative errors are numerical differences,
not listening scores.

| Stage and input | GPU call | CPU call | Relative RMSE |
| --- | ---: | ---: | ---: |
| Conditioner encoder, one synthetic window | 2.01 s | 12.76 s | 8.5e-7 |
| Diffusion UNet, one small synthetic call | 6.88 s | 6.04 s | 3.0e-6 |
| VAE decoder, 1.28 s latent | 31.69 s including load | 35.16 s including load | 1.7e-6 |
| Vocoder, 128 mel frames | 7.48 s | 119.11 s | 3.1e-5 |

In a separate reuse trial, one DirectML vocoder model processed two sequential
128-frame tiles with 64-frame context in 68.68 s wall time, including startup,
model loading, inference, and checkpoint writes. The tile calls took 11.25 s
and 8.79 s. Both output checkpoints had the expected 61,440 samples and finite
values. This confirms bounded sequential reuse for the vocoder alone.

The diffusion result is slower on GPU at this small shape. These synthetic
probes alone do not establish speed for a full DDIM loop or a completed audio
job. The trial scripts are in `tests/`; they do not install or update the
Audacity effect.

A separate 1.28-second **real mono audio** trial passed through preparation,
DirectML conditioning, two checkpointed DDIM steps, DirectML VAE decoding,
low-band mel replacement, DirectML vocoding, and upstream-style waveform
postprocessing. Each neural model ran in its own process and exited before the
next model loaded. The output contained 61,440 finite samples at 48 kHz, with
a 0.50 peak; the total stage wall time was about 249 seconds. The trial used
`tests/run_linux_bounded_audio_sr_trial.py` and did not alter the installed
effect. Its two-step output is only a compatibility fixture, not a quality
setting. This test does not validate normal 5.12-second windows, stereo,
50/100-step quality, VRAM headroom, or output parity with upstream AudioSR.
The DDIM stage wrote checkpoints, but resuming from them has not been tested.

The same real excerpt also passed at **50 DDIM steps** with guidance 2.6. The
diffusion stage took 199.52 s and all stages together took about 363 s. The
48 kHz output had 61,440 finite samples, a peak of 0.50, and no clipped
samples. Host RAM stayed above the trial's 2.5 GiB running floor; DirectML
local VRAM usage was not measured. Listening review and a standard 5.12-second
window test are still required.

The bounded backend also accepts explicit 2.56- and 5.12-second windows for
isolated trials. These use 128-frame vocoder tiles with 64 frames of adjacent
context, as in the Windows bridge, and save each finished tile before the next
one. Both sizes completed a one-window, two-step FP32 DirectML trial on the
RX550. The 5.12-second log confirms all four vocoder tiles ran on DirectML
without CPU fallback; its assembled output contained 245,760 finite samples
and no values above full scale. A subsequent six-second mono, two-window,
100-step FP32 trial completed with no values above full scale, and its listening
review found no scratchiness. A matching 50-step trial on the exact same six
seconds of mono source completed in 673.5 s; its diffusion stage took 295.4 s.
The 100-step trial's stage times summed to about 801 s, including 490.6 s of
diffusion. Listening review found the 50-step output free of scratchiness too.
A second 50-step, six-second trial with guidance 3.5 completed in 877.0 s;
its diffusion stage took 431.0 s, compared with 295.4 s for guidance 2.6.
Both outputs were mono at 48 kHz with 288,000 samples. Their peaks were
0.7335 and 0.7288 respectively, and their RMS values were both about 0.1820.
The timing difference is not yet attributable to guidance without a repeat
under comparable system load. The 3.5 output still needs listening review.
The saved Windows stereo comparison found its first difference in input
conditioning. The bounded Linux backend now reproduces Windows per-window
normalization, cutoff, Butterworth filtering, rounded 1 kHz resampling, and mel
projection. A CPU-only reconstruction matched the first saved Windows window
exactly on Windows and WSL. In the next isolated 50/100-step GPU trial, all
four prepared waveforms differed by at most 3.16e-7 relative RMSE and mel
features by at most 1.06e-5. Conditioner outputs differed by about 0.05%,
but DDIM diverged substantially and final audio differed by 48.6% at 50 steps
and 6.3% at 100 steps. These figures are for saved 5.12-second windows and do
not establish parity for the installed 1.28-second window path.

The next mismatch was the random stream: Windows generates conditioner noise
with NumPy, then begins DDIM on the second CPU PyTorch draw. Linux had used a
second PyTorch draw for the conditioner and began DDIM on the third. Source now
uses the Windows sequence. The saved-fixture CPU check passed: conditioner
noise and DDIM schedule are exact; PyTorch start and step noise differ by at
most 2.38e-7 across the two operating systems. The preflight enforces a 1e-6
tolerance for those draws. A later saved 100-step, four-window stereo trial
measured a maximum relative RMSE of 0.0244% at the final DDIM latent. The
raw VAE mel differed by at most 0.0131%, the vocoder input mel by 0.0130%,
and the vocoder waveform by 0.0608%. The earlier 6.3% comparison included
an unmatched random stream and did not compare the same VAE mel stage.

Windows finishes each vocoder window with CPU Torch STFT, RMS gain, and peak
normalization. Linux previously used a librosa-based finish. Reassembling the
same saved Linux GPU waveforms with the Windows Torch finish reduced the
full stereo excerpt's relative RMSE against the saved Windows output from
0.5714% to 0.0122%. This is an offline comparison of saved 5.12-second
windows; the later full-song CLI run used the updated finish, while a
full-song Audacity effect run remains unverified.
The mel matrix is generated from librosa, so the repository does not embed a
machine-specific model path.

These earlier trials did not establish long-run stability. New DML installs default to
5.12-second windows; an existing configuration keeps its selected value. To test a short WAV with the
installed DML environment and checkpoint, from the repository root run:

```bash
source "$HOME/.local/share/openvino-bridge-runtime/venv-dml/bin/activate"
PYTHONPATH=effects/audio_sr python tests/run_linux_window_parity_trial.py \
  --input /path/to/short.wav --window-seconds 2.56 --steps 2
```

After the 2.56-second trial completes, repeat with `--window-seconds 5.12`.
The trial writes to a fresh `trial-output/` path beside the configured job
directory and leaves the installed
effect unchanged. The installer can select the larger DML shape explicitly:
`--dml-window-seconds 5.12`. The value is stored in
`super_resolution.bounded_dml_window_seconds` in the bridge config.
DirectML installs use exact-rate SoX conditioning by default. A paired 100-step
FP32 run with the same source, seed, guidance, windows, and output RMS setting
matched the Windows bridge output within 0.0005% relative waveform RMSE.

An isolated two-step, 10.04-second stereo trial compared four windows in one
cross-channel model group with separate groups per channel. The completed WAVs
were sample-identical (zero RMSE and zero maximum absolute difference). The
grouped arm took about 601 seconds: vocoding 221 seconds, diffusion 136 seconds,
VAE 80 seconds, conditioning 70 seconds, and preparation 55 seconds. The host
restarted during the baseline arm, which later resumed successfully from its
checkpoints. Because the baseline timing spans an interruption and a different
host state, this trial establishes output equivalence but no valid speedup.
Cross-channel grouping remains opt-in through
`super_resolution.cross_channel_group_experimental`.

## Full-song WSL DirectML Basic check

One checkpointed CLI run completed on the RX 550 under Ubuntu 22.04 in WSL 2.
It used the upstream Basic checkpoint, FP32, 100 DDIM steps, guidance 2.6,
seed 42, 5.12-second windows, two vocoder tiles per worker, and Intel-style
per-channel output RMS matching. All 56 windows finished after resuming from
saved checkpoints. The Windows-side system-awake requests were released after
the worker and launcher both exited with code 0.

The output and source both contain 6,560,640 frames of 48 kHz stereo audio
(136.68 seconds). The output is finite, peaks at 0.883393, and contains no
samples above full scale. Output RMS was 0.191237 and 0.192764 for the left and
right channels; source RMS was 0.191243 and 0.192768. A listening review of
the full output found it sounded good, including the peaks. This is one
subjective review, not a Windows waveform-parity or native Linux GPU result.
Earlier long trials on this host were interrupted by unclean Windows restarts;
the cause was not established. This single successful WSL DirectML run does not
validate native Linux GPU drivers, FP16, Speech, or full-song operation through
the Audacity effect dialog. GitHub's Linux smoke workflow runs without a model
or GPU and cannot reproduce this full-song test.

## Optional WSL Windows worker

On WSL, the bounded PyTorch DirectML backend uses eager GPU model calls. A
Windows installation of this bridge can instead run its compiled DirectML
graphs while Linux Audacity remains the editor. This is an opt-in worker route;
native Linux and WSL CPU jobs continue to use their existing backend. Add the
following object to `super_resolution` in the Linux extension's
`bridge_config.json`, replacing each placeholder with an absolute WSL path:

```json
"wsl_windows_bridge": {
  "enabled": true,
  "python": "/mnt/DRIVE/path/to/windows-venv/Scripts/python.exe",
  "script": "/mnt/DRIVE/path/to/windows-extension/ov_bridge.py",
  "config": "/mnt/DRIVE/path/to/windows-extension/bridge_config.json",
  "shared_dir": "/mnt/DRIVE/path/to/writable-work-directory"
}
```

The Windows bridge script must be from a complete current source tree or
installation, including its adjacent `job_sleep_guard.py`, `awake_clock.py`,
and `job_expiry.py`. Its config must point to its own installed models and
DirectML workers. The shared directory must be on a Windows-mounted
drive. Input and output are staged there for each job, then removed. A Windows
Job Object owns the process tree, so cancellation or termination of the WSL
owner closes the job and releases GPU workers. The Windows bridge retains its
own sleep guard and maximum runtime. Inspect the Windows configuration and run
an isolated short trial before enabling this setting in the installed Linux
effect. The route does not support resuming a Windows checkpoint through the
Linux job; resume from the Windows job directory if needed. Windows DirectML
performance is hardware dependent; this route is not a native Linux GPU
performance improvement.

An isolated FP32 Basic trial with 10.04 seconds of stereo input, two DDIM
steps, seed 42, guidance 3.5, and per-channel RMS matching completed through
the WSL Windows worker in 609.6 seconds. It had the same sample count and rate
as the saved bounded Linux result. Relative waveform RMSE was 0.0002772 and
maximum absolute difference was 0.000969. The saved Linux grouped arm took
about 601 seconds in a different host state, so this two-step run establishes
output agreement and lifecycle behavior but no speed benefit. A controlled
50- or 100-step comparison is still needed before selecting this route for
performance.

A following 100-step trial on the same machine failed at fixed-shape DDIM
model setup. ONNX Runtime reported that the DirectML GPU would not respond,
then attempted CPU provider fallback. The trial was cancelled before CPU
processing, and no Windows worker remained. No corresponding display or WHEA
event was found in the recent Windows System log. The cause remains unproven;
do not treat the two-step timing as a production speed result on this GPU.
Failed offload jobs now retain their staged input, process log, and any
checkpoints under `shared_dir` for inspection; successful jobs clean up their
staging directory.

To set these four paths during a Linux update, pass
`--windows-offload-python`, `--windows-offload-bridge`,
`--windows-offload-config`, and `--windows-offload-shared-dir` to
`install_linux.sh` alongside `--backend upstream-pytorch --device DML`.
Omitting these options on a later update preserves the existing offload
configuration if the backend stays DML. Switching the installer to CPU or
another device disables offload. Set `enabled` to `false` in the Linux config
to return to the bounded WSL DirectML worker without reinstalling.

## Install

Run one command from the repository root. It installs the OpenVINO CPU route
by default and looks for existing Basic and Speech models in common locations:

```bash
bash audacity4-native/install_linux.sh
```

For the experimental WSL DirectML route, use one installer invocation with
explicit GPU selection. It downloads the upstream Basic checkpoint into
the bridge runtime directory:

```bash
bash audacity4-native/install_linux.sh --backend upstream-pytorch --device DML
```

The installer keeps separate `venv-cpu` and `venv-dml` environments, so you
can test CPU first and then enable DirectML without replacing CPU packages.
The effect uses the backend selected by the most recent installer invocation;
run the CPU command again to select CPU. Each invocation backs up an existing
extension and preserves its other settings.

If automatic model discovery misses your OpenVINO model tree, pass its parent
directory as `--models`. For Intel OpenVINO GPU use `--backend openvino --device
GPU`. For NVIDIA or ROCm, pass an existing environment with `--python` and a
local `--checkpoint`. The installer validates dependencies and GPU visibility
before replacing the extension.

The default extension destination is
`${XDG_DATA_HOME:-$HOME/.local/share}/Audacity/Audacity4/extensions/openvino-bridge`.
Use `--extension-dir` if your Audacity build uses another user extension path.
By default jobs go in
`${XDG_DATA_HOME:-$HOME/.local/share}/openvino-bridge-runtime/work/audacity4-jobs`.
Use `--runtime-dir` to select another writable location with adequate free
space. Jobs idle for more than 30 days can be cleaned up on the next run. The
installer keeps extension backups in the runtime directory's
`extension-backups` folder, outside Audacity's extension scan path. It also
archives backups left in the scan path by older installer versions. Existing
settings are copied before applying the requested Linux backend and device.
Omit `--backend` and `--device` on a later update to keep those values.

## GPU test

The RX 550 completed Basic FP32 Audacity jobs with 5.12-second windows. A
20-step stereo trial also completed in FP32 and FP16. The DirectML vocoder ran
out of video memory after saving tiles. The bounded WSL route now starts a
fresh DirectML vocoder worker after two saved 128-frame tiles by default;
`super_resolution.vocoder_tiles_per_worker` accepts 1–4, or 0 for the former
continuous-worker behavior. Saved tiles retain the same 64-frame context and
final assembly. A real-mel 5.12-second trial finished with two workers and
matched its saved reference exactly (zero sample difference). The supervisor
also retries a worker after a video-memory error if it saved a new tile. A
host kernel crash cannot be caught by the worker. The installer defaults new
DML configurations to 5.12-second windows; smaller windows remain explicit
options. Speech uses OpenVINO CPU.

For a standalone full-song test from Windows PowerShell, use
`tests/run_linux_full_song.ps1` with `-LinuxPython`, `-LinuxProject`, `-Config`,
`-InputWav`, `-OutputWav`, and a fresh Windows `-LogPath`. It holds a Windows
system-required power request during WSL startup and the job, then releases
it on exit. The bridge holds its own request too. The default limit is 12
hours. If the job times out or the host restarts, keep the same output path,
choose a new log path, and pass `-Resume` to reuse completed checkpoints.
The script's `-DryRun` checks routing without processing audio.

To test in Audacity:

1. Restart Audacity 4. Select 2–3 seconds of a mono WAV and choose **Effect >
   Extension > OpenVINO Bridge > OpenVINO Super Resolution**.
2. Use **Basic** and **Quick test (2)** to check operation. The effect should add
   a 48 kHz track; this preset can sound squeaky and is not for judging quality.
3. Inspect the newest job's `process-*.log`. An Intel GPU test should show
   `stage=openvino-model-compiled ... device=GPU`; DML should show
   `stage=bounded-gpu-ready` and a completed window. CUDA/ROCm show
   `stage=upstream-gpu-ready`. DML requires a visible GPU at startup; if the
   vocoder worker later exits or times out, its CPU fallback is reported in
   the job log. Other GPU stage failures still stop the job.
4. For sound quality, use **Listening (50)** on the same short selection, then
   compare the output against the input. Try a longer selection only after the
   short test succeeds. Cancellation and low memory behavior
   still need hardware validation on each vendor.

CLI preflight after a CPU install:

```bash
"${XDG_DATA_HOME:-$HOME/.local/share}/openvino-bridge-runtime/venv-cpu/bin/python" ov_bridge.py \
  --config "${XDG_DATA_HOME:-$HOME/.local/share}/Audacity/Audacity4/extensions/openvino-bridge/bridge_config.json" \
  diagnostics
```

Please report distro, GPU model and driver, Audacity package type, Python and
PyTorch/OpenVINO versions, and the error log if a test fails. Review logs and
audio before sharing them publicly.
