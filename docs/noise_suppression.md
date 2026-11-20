# DeepFilterNet3 noise suppression

The Audacity 4 adapter processes a selected mono or stereo range and adds a new
track at the original sample rate. It uses Intel's three DeepFilterNet3
OpenVINO models (`enc`, `erb_dec`, `df_dec`) and 30-second model segments with
10-second crossfades. It is intended for speech with background noise.

The adapter is under validation. A short synthetic OpenVINO CPU inference and
the Linux native command handoff passed. Speech listening quality and Intel GPU
hardware still need testing. Keep the original track for comparison.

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
when the AudioSR backend is upstream PyTorch. Choose **CPU** or **Intel GPU** in
the effect dialog; GPU availability depends on OpenVINO and the installed driver.

Close Audacity before installing the extension. After restarting Audacity,
select speech and open **Effect → Extension → OpenVINO Bridge → OpenVINO Noise
Suppression**. Start with a short selection, apply, and compare the new track.
The **Prevent system sleep** option defaults on for the duration of the job.
