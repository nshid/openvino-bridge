# Linux development port (Audacity 4.0.1, x86_64)

This is a source build for testing, not a GitHub Release installer. The Audacity
4 extension uses the same Basic and Speech AudioSR interface as Windows, with
an OpenVINO CPU pipeline. DirectML, FP16/FP32 ONNX selection, and GPU model
reuse are Windows-specific and are disabled in the generated Linux config.
The model weights are not included in this repository.

## Prepare

Install Audacity 4.0.1 x86_64 for Linux, a C++17 compiler, FFmpeg, and a
Python 3 virtual environment. For Debian or Ubuntu, the system prerequisites
are typically `build-essential`, `ffmpeg`, and `python3-venv`. Install matching
`numpy`, `openvino`, `torch`, and `torchaudio` packages in the environment.
Use the [official PyTorch install selector](https://pytorch.org/get-started/locally/)
for a matching CPU pair of torch and torchaudio.

Prepare an OpenVINO model directory containing `audiosr/basic/ddpm.xml`,
`audiosr/speech/ddpm.xml`, their `.bin` data, the shared AudioSR XML/BIN
models, and `audiosr/mel_24000_cpu.raw`. A copy of a legitimately installed
model tree can be used for this test; verify the model distribution terms
before redistribution. Pass the **parent of `audiosr`** as `--models`.

Close Audacity 4, then run from a clone of this repository:

```bash
python3 -m venv "$HOME/openvino-bridge-venv"
"$HOME/openvino-bridge-venv/bin/python" -m pip install --upgrade pip
# Install matching PyTorch/Torchaudio first using the official selector.
"$HOME/openvino-bridge-venv/bin/python" -m pip install numpy openvino
bash audacity4-native/install_linux.sh \
  --models /absolute/path/to/openvino-models \
  --python "$HOME/openvino-bridge-venv/bin/python" \
  --runtime-dir "$HOME/OpenVINO-Bridge"
```

The default Audacity extension destination is
`${XDG_DATA_HOME:-$HOME/.local/share}/Audacity/Audacity4/extensions/openvino-bridge`.
Use `--extension-dir` if your Audacity build uses another user extension path.
The example places job data at `$HOME/OpenVINO-Bridge/work/audacity4-jobs`;
choose any writable runtime directory with adequate space. Jobs older than 30
idle days are eligible for cleanup on the next AudioSR run. The installer
backs up a prior extension and preserves an existing `bridge_config.json`.
It prints the actual paths after installation.

The installer builds `platform/linux/x86_64/openvino_bridge_native.so`, copies
the effect and Python runner, checks the native ABI and Python imports, and
writes a CPU config for a first install. It does not install Audacity, FFmpeg,
Python packages, or model weights.

## Test in Audacity

1. Restart Audacity 4 and select a 2–3 second mono or stereo WAV segment.
2. Use **Effect > Extension > OpenVINO Bridge > OpenVINO Super Resolution**.
3. Run **Basic**, **Compat (2)** first. The effect should add a new 48 kHz
   track without changing the source. Then test **Speech** with a speech clip.
4. Inspect the printed job directory and the newest `process-*.log` after an
   error. Keep the job to allow checkpoint resume; avoid sharing private audio.
5. Try cancellation on a separate short job, and confirm Audacity remains
   responsive and the worker exits.

For a CLI preflight, run:

```bash
"$HOME/openvino-bridge-venv/bin/python" \
  audacity4-native/test_native.py \
  "${XDG_DATA_HOME:-$HOME/.local/share}/Audacity/Audacity4/extensions/openvino-bridge/platform/linux/x86_64/openvino_bridge_native.so"
"$HOME/openvino-bridge-venv/bin/python" ov_bridge.py \
  --config "${XDG_DATA_HOME:-$HOME/.local/share}/Audacity/Audacity4/extensions/openvino-bridge/bridge_config.json" \
  diagnostics
```

Please report your distro, Audacity version and package type (AppImage or
other), Python package versions, and the error log if a test fails. Do not
publish your input audio, model files, or job logs without reviewing them.
