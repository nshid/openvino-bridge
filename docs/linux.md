# Linux development port (Audacity 4.0.1, x86_64)

This is a source build for testing, not a Release installer. It retains the
Basic and Speech interface. Models, Python environments, and drivers are not
bundled. The installer builds a native extension, checks the selected GPU, and
places job files in a writable runtime directory. Close Audacity before an
install or update.

| Linux backend | Device | Hardware | Status |
| --- | --- | --- | --- |
| OpenVINO | `CPU` | x86_64 CPU | Source build and CLI tested |
| OpenVINO | `GPU` or `GPU.N` | Intel graphics | Implemented; hardware test pending |
| Upstream PyTorch | `CUDA` | NVIDIA | Experimental; hardware test pending |
| Upstream PyTorch | `ROCM` | AMD | Experimental; hardware test pending |
| Upstream PyTorch | `DML` | AMD, Intel, or NVIDIA in WSL 2 | Experimental; RX550 convolution probe passed, AudioSR model test pending |

OpenVINO's GPU device targets Intel graphics. CUDA, ROCm, and WSL DirectML run
the upstream AudioSR PyTorch pipeline with a matching PyTorch build; they do not
run the OpenVINO IR graphs. The PyTorch route uses a separate GPU worker and
does not yet support checkpoint resume. A process failure can therefore lose
its current job. No claim of output parity, speedup, or full song stability is
made for the untested hardware paths.

## Open Audacity 4 on Ubuntu or WSL 2

The bridge extension needs a **Linux Audacity 4 process**. The Windows Audacity
installation cannot load the Linux `.so` extension. On WSL 2, WSLg displays the
Linux application on the Windows desktop. Install the official x86_64 AppImage
in the Linux home directory and launch it from the Ubuntu shell:

```bash
sudo apt update
sudo apt install -y curl libfuse2 libasound2 libopengl0 libjack-jackd2-0 libnss3
mkdir -p "$HOME/Applications"
curl -fL 'https://github.com/audacity/audacity/releases/download/Audacity-4.0.1/audacity-linux-4.0.1-x86_64.AppImage' \
  -o "$HOME/Applications/audacity-4.0.1-x86_64.AppImage"
printf '%s  %s\n' \
  'ca2f04f172124d1f18ac608749854c5d31f04ab266a758c348190c05d9b2087c' \
  "$HOME/Applications/audacity-4.0.1-x86_64.AppImage" | sha256sum -c -
chmod +x "$HOME/Applications/audacity-4.0.1-x86_64.AppImage"
"$HOME/Applications/audacity-4.0.1-x86_64.AppImage" --version
"$HOME/Applications/audacity-4.0.1-x86_64.AppImage"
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
download the upstream Basic and Speech checkpoints. Check model distribution
terms before redistributing weights. The installer refuses a vendor wheel that
cannot see its GPU. For WSL NVIDIA, first follow the
[NVIDIA WSL driver instructions](https://docs.nvidia.com/cuda/wsl-user-guide/).
ROCm in WSL and Intel graphics in WSL depend on your driver and WSL setup;
these combinations have not been tested here.

For WSL DirectML, use Windows 11, WSL 2, and a Windows DirectX 12 GPU driver.
The installer
checks `/dev/dxg` and executes a small DirectML convolution before changing
the extension. The RX550 WSL probe passed this check; model loading, operation
coverage, memory use, and audio output still need testing. The DirectML route
does not work on a native Linux installation. See
[Microsoft's WSL PyTorch DirectML guide](https://learn.microsoft.com/en-us/windows/ai/directml/pytorch-wsl).

The [upstream installation guide](https://github.com/haoheliu/versatile_audio_super_resolution#installation)
lists `audiosr==0.0.7`. Its dependency pins are old; the experimental DML
bootstrap uses Python 3.10 and a matching Torch/DirectML build. GPU model
inference has not yet been validated on the RX550.

## Install

Run one command from the repository root. It installs the OpenVINO CPU route
by default and looks for existing Basic and Speech models in common locations:

```bash
bash audacity4-native/install_linux.sh
```

For the experimental WSL DirectML route, use one installer invocation with
explicit GPU selection. It downloads both upstream AudioSR checkpoints into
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

## First GPU test

1. Restart Audacity 4. Select 2–3 seconds of a mono WAV and choose **Effect >
   Extension > OpenVINO Bridge > OpenVINO Super Resolution**.
2. Use **Basic** and **Compat (2)** first. The effect should add a 48 kHz track.
   Then try Speech if its model/checkpoint is installed.
3. Inspect the newest job's `process-*.log`. An Intel GPU test should show
   `stage=openvino-model-compiled ... device=GPU`; CUDA/ROCm/DML should show
   `stage=upstream-gpu-ready` and a completed window. With `require_gpu`, a
   missing or failed GPU causes an error instead of a silent CPU run.
4. Compare the output against the input by listening. Try a longer selection
   only after the short test succeeds. Cancellation and low memory behavior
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

