# Music generation development

The MusicGen bridge accepts one to 300 seconds of mono 32 kHz audio from
a text prompt on CPU. Standalone Windows CPU runs produced valid five- and
six-second float WAVs. The six-second result has 192,000 finite samples, RMS
0.084, and a 0.519 peak. One- and 21-second Ubuntu WSL 2 CPU jobs also
completed. The 21-second job generated 20 seconds, encoded the last five
seconds as context, and generated one more second. The final 32 kHz mono WAV
has 672,000 finite samples, a 0.762 peak, and 0.131 RMS. Its 20-second join
has a 0.053 sample jump; the 250 ms RMS was 0.178 before and 0.239 after the
join. A listener reported that the 20-second join sounded seamless. Short
Audacity 4 Windows
GUI generation was reported working. A 300-second Windows CPU generation
completed on a two-core system in about five hours and 23 minutes. Its final
32 kHz mono float WAV has 9,600,000 finite frames, RMS 0.309, and peak 1.184.
A listener found the five-minute output satisfactory and continuous. The
first 20-second seam has a 0.406 sample jump in the objective report, so
other content still needs a seam listening check. A two-second stereo WSL 2
CPU probe also completed; native Linux hardware and GPU generation remain
unvalidated.

On a two-core CPU, the cold six-second standalone trial took about twenty-five
minutes. The first 20-second segment of the WSL 2 continuation trial took
about 78 minutes; after fixing a prefill shape error, resuming its final second
from the saved segment took another 22 minutes, including model compilation.
A five-minute run can take several hours on a two-core CPU. The
MusicGen installer sets
the configurable maximum job duration to 36 hours. The 6–20 second route uses
a full twenty-second EnCodec decode even for a shorter clip.

## Installed model graph

The installed OpenVINO model package supplies these stages for mono generation:

| Order | Stage | Model | Interface check |
| --- | --- | --- | --- |
| 1 | Prompt tokenization | `musicgen-small-tokenizer.xml` | 1 input, 2 outputs |
| 2 | Text encoding | `t5.xml` | 1 input, 1 output |
| 3 | Encoder projection | `mono/enc_to_dec_proj.xml` | 1 input, 1 output |
| 4 | Token embedding | `mono/embed_tokens.xml` | 1 input, 1 output |
| 5 | Initial cross-attention cache | `mono/initial_cross_attn_kv_producer.xml` | 1 input, 48 outputs |
| 6 | Continuation context decoder | `mono/musicgen_decoder_static0_5s.xml` | 51 inputs, 49 outputs |
| 7 | Text-to-music autoregressive decoder | `mono/musicgen_decoder_static.xml` | 99 inputs, 49 outputs |
| 8 | Token logits | `mono/lm_heads.xml` | 1 input, 1 output |
| 9 | Audio token decoding | `encodec_5s.xml` or `encodec_20s.xml` | 1 input, 1 output |

The worker runs text tokenization, T5,
projection, cross-attention, token embedding, the autoregressive decoder with
cache updates, top-K sampling with classifier-free guidance, and EnCodec audio
decoding. It saves the audio tokens before EnCodec, so a decoding failure can
be retried without resampling. The Audacity wrapper supplies cancellation and
a maximum job duration. Model files and weights remain outside Git.
For one to five seconds, decoding uses the five-second model. For six to twenty
seconds, the worker pads audio tokens to the twenty-second model's fixed input
size, then trims the output to the requested duration. Beyond twenty seconds,
it generates up to fifteen new seconds at a time using the prior five seconds
as context. It saves each segment WAV and token checkpoint before joining the
new audio into the final output. Segment checkpoints can be inspected after a
failed job; automatic resume is not implemented. For a failed run after its
first 20-second WAV was saved, the standalone worker accepts
`--resume-first-segment <segment-000.wav>` with the original prompt, duration,
and sampling settings. It validates that WAV before reusing it. Resuming
restarts the sampling random number generator, so the continuation is a new
draw rather than a bitwise replay of an uninterrupted run.

The current OpenVINO worker compiles every stage on CPU. Intel's upstream
MusicGen supports OpenVINO GPU decoding on compatible Intel GPUs, but this
Audacity 4 bridge has not wired or validated that route. AMD DirectML would
require a separate compatible decoder export and inference path; the menu
therefore does not offer an AMD GPU choice yet.
On WSL 2, an AMD DirectML route would need a persistent Windows-side inference
worker reached from the Linux bridge through shared job files and pipes, as
the music separation bridge already does. The Linux Python ONNX Runtime CPU
package does not supply DirectML. That WSL handoff would not by itself provide
an AMD GPU route on native Linux; a separate Linux-compatible backend would be
needed there.

## Stereo development status

The installed model package contains a native stereo variant. Its language
model head produces eight codebooks rather than the mono model's four. The
development branch now carries the selected channel count through the Audacity
menu, native bridge, and worker; stereo context uses separate EnCodec passes
for left and right channels and interleaves their codebooks. Stereo output
decodes alternating codebooks into the two channels. The stereo model asset
inventory, native argument boundary, and stereo checkpoint WAV reader passed
structural checks. A two-second WSL 2 stereo generation completed as a 32 kHz,
64,000-frame, two-channel float WAV. The channels differ (left RMS 0.208,
right RMS 0.247, correlation 0.656), so this is not duplicated mono. A stereo
listening comparison and a longer stereo run remain before installation or
publication. The completed 300-second Windows run used the installed mono
extension.

An earlier DirectML logits probe received `0xC0262002` when selecting adapter
0. A later probe in a different process environment ran a real
`DmlExecutionProvider` logits node on adapter 0. Its output matched the
OpenVINO CPU reference with 6.51e-8 RMSE and 9.54e-7 maximum absolute
difference. This validates the small logits stage and adapter access only.
An INT8 mono decoder export, with generic ONNX optimization skipped, also
passed ONNX validation. A one-token DirectML run matched an OpenVINO CPU
reference across all 49 outputs (worst RMSE 4.84e-6, worst absolute difference
1.79e-5), and profiling recorded a DirectML node. A subsequent five-token
benchmark could not initialize DirectML: ONNX Runtime reported `887A0007`
(the GPU would not accept more commands) and fell back to CPU. Sustained
decoder inference, EnCodec, and short GPU generation remain unvalidated; CPU
remains the available MusicGen device.

### GPU conversion probe

`tests/probe_musicgen_gpu.py` checks a small MusicGen logits stage before any
GPU option is exposed in Audacity. The installed OpenVINO IR logits model was
converted to ONNX opset 19, and a DirectML run matched OpenVINO CPU closely
for a fixed 251-token input. This establishes conversion parity
for that stage only. The autoregressive decoder and EnCodec are separate
models and have not passed a DirectML run. The DirectML probe requires actual
`DmlExecutionProvider` node events; an ONNX Runtime CPU fallback fails the
probe.

An offline inventory of the installed decoder graphs gives this memory floor
for either mono or stereo. It counts the static weight file and all declared
past-key/value cache inputs. It excludes activations, compiled operators,
temporary buffers, allocator overhead, and any other model resident at the
same time. It is therefore unsuitable as a VRAM capacity guarantee.

| Decoder weights | Weights | Attention cache inputs | Combined floor |
| --- | ---: | ---: | ---: |
| FP16 | 705 MB | 428 MB | 1,133 MB |
| INT8 | 353 MB | 428 MB | 781 MB |

Run `python tests/analyze_musicgen_gpu_memory.py --model-root
'<path-to-musicgen-models>'` to recalculate these values for another model
package. The 99-input decoder includes 24 layers of self- and cross-attention
cache. Moving the full cache to and from host memory on every generated token
would likely erase GPU speed gains. A viable DirectML worker should first
prove a real GPU node run on the correct DXGI adapter, then keep persistent
cache buffers on device with ONNX Runtime I/O binding. It should compile only
the necessary stage on the small GPU and measure memory and tokens per second
before exposing an AMD GPU menu choice. CPU prompt encoding and context
prefill can remain separate until their GPU placement is justified by timing.
The fixed one-token decoder has 99 inputs: three small control/hidden-state
inputs and 96 cache inputs. Its 49 outputs are the hidden state and 48 new
self-attention key/value slices. Each new slice is shaped `[2, 16, 1, 64]`;
all 48 are about 0.39 MB in FP32. Keeping the large input caches on device
requires a device-side way to place each new slice at the current token
position. I/O binding alone does not perform that cache update.

Run `export` and `reference` with an environment containing OpenVINO,
`openvino2onnx==1.1.0`, and a compatible ONNX version such as `1.18.0`.
Run `directml` with an environment containing `onnxruntime-directml` and NumPy:

```powershell
& '<openvino-python>' tests/probe_musicgen_gpu.py export `
  --model-root '<path-to-musicgen-models>' --output-dir trial-output/musicgen-gpu
& '<openvino-python>' tests/probe_musicgen_gpu.py reference `
  --model-root '<path-to-musicgen-models>' --output-dir trial-output/musicgen-gpu
& '<directml-python>' tests/probe_musicgen_gpu.py directml `
  --output-dir trial-output/musicgen-gpu `
  --device-id 0 --device-id 1
& '<openvino-python>' tests/probe_musicgen_gpu.py export-decoder `
  --model-root '<path-to-musicgen-models>' --output-dir trial-output/musicgen-gpu `
  --variant mono --quantization int8
```

The next GPU gate is a one-token decoder inference with its 24-layer key/value
cache, followed by EnCodec and a short end-to-end generation. CPU and GPU
audio quality can be compared only after those stages execute on a GPU.
The full generic optimization path expanded the 353 MB INT8 decoder tensor
payload to roughly 1.41 GB. That trial was stopped before ONNX validation and
its oversized artifact was removed. An isolated converter diagnostic batched
`Const` and `Convert` rewrites and skipped generic optimization. It produced
a validated 99-input, 49-output decoder ONNX model with about 353 MB of tensor
payload. The exporter now moves simple Constant tensors into external ONNX
data and aborts before writing if the payload exceeds its configurable limit.
These converter diagnostics are not changes to the installed Audacity bridge.
Run `tests/probe_musicgen_decoder_token.py` to compare one token against an
OpenVINO CPU reference; repeated DirectML operation still needs validation.

Run the structural probe against an installed model package:

```powershell
python tests/probe_musicgen_assets.py `
  --model-root '<path-to-musicgen-models>' `
  --variant mono --seconds 5 `
  --report trial-output/musicgen_mono_5s_inventory.json
```

The probe parses each IR, reports every input and output shape, and verifies
that constant weight offsets fit the corresponding binary. On the installed
package all nine stages and weight ranges passed. The report lives in the
ignored trial output directory.

To check the continuation handoff using an existing six-second mono float WAV:

```powershell
python tests/probe_musicgen_continuation.py `
  --model-root '<path-to-musicgen-models>' `
  --source-wav '<path-to-a-six-second-32k-mono-float-wav>'
```

The handoff probe performs real EnCodec context encoding, 251-step prefill,
cache transfer, and one normal decoder inference. It does not validate the
sound of a completed long generation.

## Tokenizer runtime

The tokenizer IR has a `SentencepieceTokenizer` layer in an extension opset.
The worker requires version-matched `openvino` and `openvino-tokenizers` Python
packages. The 2026.4.1 pair loaded the installed tokenizer and returned prompt
IDs. The installers create a dedicated Python environment for that pair.

## Standalone test

```powershell
python effects/music_generation/musicgen_mono_worker.py `
  --model-root '<path-to-musicgen-models>' `
  --prompt 'Warm ambient piano with gentle drums' `
  --tokens 250 --guidance 3 --top-k 250 --seed 1 `
  --output trial-output/musicgen_5s.wav
```

The model root contains Intel's MusicGen OpenVINO IR exports. The worker
generates 50 audio tokens per second, validates finite, nonzero audio, and
writes a 32 kHz float WAV. It prints progress every five tokens. To test the
longer decoder route, use 300 tokens for six seconds; expect a much longer
CPU run on a small machine.

## Audacity 4 development install

Close Audacity before running the installer. The new MusicGen extension has its
own folder and backs up a previous MusicGen extension if one is present. When
upgrading from the earlier Effect registration, the installers back up the
Audacity plugin registry and remove only the stale MusicGen entry. Audacity
then discovers it as a generator on the next launch.

If version 0.1.1 was installed before this registry refresh was added and
MusicGen still appears under **Effect**, close Audacity and run
`audacity4-native/repair_windows_music_generation_registry.ps1` in PowerShell.
The repair leaves other plugin entries intact and writes a registry backup.

Windows: open an x64 Visual Studio Developer PowerShell with the Windows SDK,
then run:

```powershell
& .\audacity4-native\install_windows_music_generation.ps1 `
  -ModelRoot '<path-to-musicgen-models>' -CheckOnly
& .\audacity4-native\install_windows_music_generation.ps1 `
  -ModelRoot '<path-to-musicgen-models>'
```

Linux:

```bash
bash audacity4-native/install_linux_music_generation.sh \
  --model-root '/path/to/musicgen' --check-only
bash audacity4-native/install_linux_music_generation.sh \
  --model-root '/path/to/musicgen'
```

Restart Audacity 4, then open **Generate → Extension → OpenVINO Bridge → OpenVINO
Music Generation**. An empty project is sufficient; no source audio is needed.
Enter a prompt and choose one to 300 seconds. The generator adds a new mono
track at the cursor. The display may turn off during a job;
the default sleep guard holds the system awake until the job exits.

Intel's [Music Generation feature documentation](https://github.com/intel/openvino-plugins-ai-audacity/blob/main/doc/feature_doc/music_generation/README.md)
describes text generation and continuation. The upstream
[MusicGen implementation](https://github.com/intel/openvino-plugins-ai-audacity/tree/main/mod-openvino/musicgen)
is the reference for cache layout and sampling behavior.
