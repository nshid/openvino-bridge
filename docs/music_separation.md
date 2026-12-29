# HTDemucs music separation

The Audacity 4 HTDemucs adapter produces drums, bass, other instruments, and
vocals as separate stereo tracks. A bounded ONNX Runtime worker supports CPU
on Windows and Linux and DirectML on Windows. WSL 2 can call the Windows
DirectML worker while keeping the audio front end and reconstruction in Linux;
this interop route still needs a GPU job test. A separate OpenVINO worker is
wired for Intel GPU when its model pair and runtime are configured. The Windows
AMD GPU Audacity 4 short job added four tracks; the Intel route still needs
hardware validation. The separate OpenVINO worker is
in `effects/music_separation/htdemucs_worker.py`. Its front end tensor shapes
and reconstruction path passed a synthetic probe, but its first bounded CPU
inference trial was stopped before completion.

For a WSL 2 AMD GPU trial, the Linux installer accepts `--require-wsl-dml`.
It reads the installed Windows music extension's DirectML configuration and
tests Windows Python, the DirectML provider, shared WSL file reads and writes, and piped
execution before enabling the AMD GPU choice. The model session and the
Audacity 4 GPU job still require validation. On native Linux this choice is
unavailable; CPU and a configured Intel OpenVINO GPU remain the Linux routes.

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

Intel's official HTDemucs ONNX export runs on ONNX Runtime's CPU provider.
The AMD DirectML path requires the graph changes and session setting described
below. These are model and driver specific observations, not a general limit
on DirectML or AMD GPUs. Intel's Audacity 3 music separation supports OpenVINO
Intel GPUs; the Audacity 4 Intel GPU route is wired but has not been validated
on Intel hardware.

### DirectML session diagnosis

A bounded ONNX Runtime 1.24.4 probe checked the first 100 of 1,274 ONNX nodes,
validated the complete graph with ONNX's checker, and confirmed that a small
`Add` model executed on the RX 550 through DirectML. Prefix session creation
succeeded through node index 996 and reproduced `0x80070057` when node 997 was
included. Node 997 is the first time-domain `ConvTranspose1D` in the decoder:
input `[1, 384, 1344]`, weights `[384, 192, 8]`, bias `[192]`, stride 4.
An isolated copy of this node also failed during DirectML session creation.

Rewriting that node as `Unsqueeze` → `ConvTranspose2D` (with a width-one
dimension on the input and weights) → `Squeeze` initialized on DirectML. The
same rewrite of all four time-domain `ConvTranspose1D` nodes let the full ONNX
model create a DirectML session. On an isolated 16-sample input, the original
1D CPU and rewritten 2D CPU results matched exactly; the rewritten 2D
DirectML result differed from the original 1D CPU result by at most
`1.67e-6` (RMSE `1.93e-7`). The 1D DirectML variant still returned
`0x80070057` for that small input. This identifies the 1D transposed
convolution representation as the session-initialization trigger on this
setup.

### DirectML inference diagnosis

The rewritten full graph initialized on the RX 550, but default DirectML graph
fusion produced finite yet unusably large output: the waveform model output
peaked at roughly `752,669`, versus `2.506` on ONNX Runtime CPU. Reconstructed
stems peaked up to `32,108` for a source with RMS `0.043`. An early gated
multiplication violated the expected `|first * sigmoid(second)| <= |first|`
relationship for 53% of elements. Adding the sigmoid result as a model output
changed that intermediate result, showing sensitivity to graph boundaries.

ONNX Runtime's DML graph fusion remains active even with
`ORT_DISABLE_ALL`. Setting `ep.dml.disable_graph_fusion=1` before creating the
session corrected the full-model output on one 7.8-second music segment. The
frequency and waveform outputs had relative RMSE `5.99e-5` and `9.23e-6`
against the original ONNX model on CPU. Four reconstructed stems were finite,
at normal levels, and close to the CPU stems. The profiled repeat recorded
1,340 DirectML and 60 CPU provider events; model inference took 6.84 seconds
after session creation. A second diagnostic reused one DirectML session over
two overlapping windows from a 7.8-second stereo music excerpt. The four
reconstructed DirectML stems remained close to the original ONNX CPU model:
relative RMSE was `0.000449` (drums), `0.003813` (very quiet bass),
`0.0000724` (other), and `0.0000406` (vocals). The mixture RMSE against the
source was `0.000642` on both routes. This validates two-window numerical
parity on the tested GPU. A separate ONNX Runtime worker now connects this
route to the Audacity 4 adapter. The `tests/` DirectML probes remain diagnostic
code; the original OpenVINO worker below is a separate route.

A bounded full-song diagnostic then separated a 136.68-second 44.1 kHz stereo
source into four stems on the same RX 550. It reused one DirectML session and
only one scratch window at a time. All 24 windows completed in 218 seconds,
including session startup and WAV writing. The drums, bass, other, and vocals
stem peaks were `0.733`, `0.640`, `0.180`, and `0.367`; all samples were finite.
Mixture RMSE against the source was `0.00273` for source RMS `0.192`. No window
boundary jump exceeded the global 99.9th percentile of adjacent-sample jumps
for its stem. The Windows system-required power request was released at job
completion. This verifies a full-length diagnostic run. The stems passed
listening review; Audacity 4 GUI validation remains. The input and stems are local
test artifacts and are excluded from Git.

The same streaming diagnostic also passed a two-window Windows CPU control
using the original ONNX export. A WSL 2 Ubuntu 22.04 CPU run with ONNX Runtime
1.23.2 then produced four stems that matched that Windows CPU control sample
for sample (343,980 frames per stem, maximum absolute difference zero). The
Linux run took 119.25 seconds and the Windows CPU control took 110.51 seconds
on the tested setup. For a Linux CPU diagnostic, use a Python
environment with PyTorch for the controller, a separate environment with
`onnxruntime` and NumPy for inference, and the original ONNX export. For
example, from the repository root:

```text
python tests/probe_htdemucs_dml_stream.py --provider cpu \
  --input /path/to/stereo-44100.wav --model /path/to/htdemucs_fwd.onnx \
  --output-dir /path/to/test-output --inference-python /path/to/onnxruntime/bin/python \
  --max-seconds 900 --window-timeout 240
```

This Linux route uses ONNX Runtime CPU. DirectML GPU inference in this trial
uses the Windows runtime and the rewritten ONNX graph; native Linux AMD GPU
support has not been established. The Audacity 4 extension now uses the same
bounded worker; GUI installation and result validation remain.

For a locally saved short fixture, run
`bash tests/run_htdemucs_linux_cpu_probe.sh` inside Ubuntu. The script uses an
existing Linux PyTorch environment, creates a separate ONNX Runtime 1.23.2 CPU
environment if needed, and writes four stems plus `summary.json` under the
ignored `trial-output/` directory. It does not install an Audacity extension.
Pass input WAV, original ONNX model, and output directory as three positional
arguments to test another file.

The model takes a fixed 343,980-sample segment at 44.1 kHz, even for a short
selection. This makes a two-second trial costly on a small CPU. The worker
currently accepts only 44.1 kHz stereo WAVs. The Audacity 4 effect duplicates
44.1 kHz mono input into two channels before calling the worker and creates
stereo stem tracks. For the separate OpenVINO worker,
model files must be named
`htdemucs_v4.xml` and `htdemucs_v4.bin` in the model root. Run the worker with
an OpenVINO, PyTorch, and NumPy environment:

```text
python effects/music_separation/htdemucs_worker.py --input <stereo-44100.wav> --output-dir <stems-dir> --model-root <models-dir> --device CPU
```

The signal path follows [Intel's Audacity 3 HTDemucs implementation](https://github.com/intel/openvino-plugins-ai-audacity/blob/main/mod-openvino/htdemucs.cpp),
which is GPL-3.0-only. The model files are separate downloads. The Audacity 4
effect should be checked for four tracks of the same length and audible
separation. Close Audacity before running `audacity4-native/install_windows_music.ps1`
from a Visual Studio Developer PowerShell or
`bash audacity4-native/install_linux_music.sh` from Linux. The installers use
ONNX exports outside the tracked files. Windows DirectML needs the rewritten
model; Linux uses ONNX Runtime CPU. Restart Audacity 4 and select
**Effect → Extension → OpenVINO Music Separation**.
