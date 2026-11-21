# HTDemucs music separation

The next Audacity 4 bridge target is Intel's OpenVINO HTDemucs v4 model. It
produces drums, bass, other instruments, and vocals as separate stereo WAVs.
The standalone worker is in `effects/music_separation/htdemucs_worker.py`.
Its front end tensor shapes and reconstruction path passed a synthetic probe.
The first bounded OpenVINO CPU trial compiled the model but had not completed
inference when stopped. No Audacity 4 effect or installer for music separation
is offered yet.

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
