# DeepFilterNet3 noise suppression

The Audacity 4 adapter processes a selected mono or stereo range and adds a new
track at the original sample rate. It uses Intel's three DeepFilterNet3
OpenVINO models (`enc`, `erb_dec`, `df_dec`) and 30-second model segments with
10-second crossfades. It is intended for speech with background noise.

The adapter is under validation. A short synthetic OpenVINO CPU inference and
the Linux native command handoff passed. Short Windows and WSL Audacity 4 CPU
outputs passed listening review; broader speech quality and Intel GPU hardware
still need testing. Keep the original track for comparison.

An Audacity 4 noise suppression job completed under Ubuntu 22.04 on WSL 2 using
an AMD A6-5400K CPU. The selected audio was 4.0 seconds, mono, 8 kHz; the
30-second static model segment took about 5 minutes 43 seconds. It produced an
output WAV. The listener reported that output was clean and clear of noise.
A short Windows Audacity 4 CPU run also completed, and its output passed listening
review. The dialog's **CPU** choice already selects
the available processor, including AMD CPUs, through OpenVINO.

The signal path follows [Intel's OpenVINO Audacity plugin](https://github.com/intel/openvino-plugins-ai-audacity),
whose DeepFilterNet3 source is licensed GPL-3.0-only. Review the project's
licensing before publishing a release.

## Requirements

- Audacity 4 and the OpenVINO Bridge extension.
- The DeepFilterNet3 `.xml` and `.bin` files in
  `<model_root>/deepfilternet3/`.
- An OpenVINO Python environment with NumPy, PyTorch, and torchaudio.

Set `noise_suppression.openvino_python` in the extension's `bridge_config.json`
to that environment's Python executable. Set `model_root` to the directory
containing `deepfilternet3`. The Linux installer prepares a separate environment
when the AudioSR backend is upstream PyTorch. Choose **CPU** or
**Intel GPU** in the effect dialog; GPU availability depends on OpenVINO and
the installed driver. An AMD GPU backend for noise suppression has not been
implemented, so the dialog does not offer that choice yet.

Close Audacity before installing the extension. After restarting Audacity,
select speech and open **Effect → Extension → OpenVINO Bridge → OpenVINO Noise
Suppression**. Start with a short selection, apply, and compare the new track.
The **Prevent system sleep** option defaults on for the duration of the job.
