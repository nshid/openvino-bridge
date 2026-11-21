# HTDemucs music separation

The next Audacity 4 bridge target is Intel's OpenVINO HTDemucs v4 model. It
produces drums, bass, other instruments, and vocals as separate stereo WAVs.
The standalone worker is in `effects/music_separation/htdemucs_worker.py`.
Its front end tensor shapes and reconstruction path passed a synthetic probe.
The first bounded OpenVINO CPU trial compiled the model but had not completed
inference when stopped. No Audacity 4 effect or installer for music separation
is offered yet.

## AMD GPU trial

A short 44.1 kHz stereo fixture was tested with an AMD `gfx803` GPU on Windows.
The OpenVINO `GPU` device compiled the HTDemucs graph and completed one model
inference in about 4.7 minutes including startup and compilation. The model's
frequency output contained 11,010,048 nonfinite values, so no stems were
written. A second trial used a real music excerpt spanning a full unpadded
7.8-second model window. Its finite model inputs again yielded entirely
nonfinite frequency and waveform outputs. An FP32 inference-precision build
exited with Windows access violation `0xC0000005` during compilation; enabling
the OpenVINO model cache also caused a compilation crash in a separate trial.
The bridge rejects nonfinite outputs instead of presenting them as audio.

Intel's official HTDemucs ONNX export opened on ONNX Runtime's CPU provider
with the expected two inputs and two outputs. DirectML session initialization
on the same AMD GPU failed with `0x80070057`; disabling ONNX graph optimizations
did not change the result. This does not establish a usable AMD GPU route.
These are model and driver specific observations, not a general limit on
DirectML or AMD GPUs. Intel's Audacity 3 music separation supports OpenVINO
Intel GPUs; the Audacity 4 bridge still needs its own adapter.

The model takes a fixed 343,980-sample segment at 44.1 kHz, even for a short
selection. This makes a two-second trial costly on a small CPU. The worker
currently accepts only 44.1 kHz stereo WAVs. Model files must be named
`htdemucs_v4.xml` and `htdemucs_v4.bin` in the model root. Run the worker with
an OpenVINO, PyTorch, and NumPy environment:

```text
python effects/music_separation/htdemucs_worker.py --input <stereo-44100.wav> --output-dir <stems-dir> --model-root <models-dir> --device CPU
```

The signal path follows [Intel's Audacity 3 HTDemucs implementation](https://github.com/intel/openvino-plugins-ai-audacity/blob/main/mod-openvino/htdemucs.cpp),
which is GPL-3.0-only. The model files are separate downloads. Before adding an
Audacity 4 effect, compare a completed short output with Intel's plugin and
check all four stems for length, finite samples, and audible separation.
