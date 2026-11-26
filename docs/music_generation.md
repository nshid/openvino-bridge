# Music generation development

The MusicGen bridge accepts one to 300 seconds of mono or stereo 32 kHz audio
from a text prompt on CPU. An experimental stereo AMD GPU route places the
INT8 autoregressive decoder on DirectML while leaving text encoding,
sampling, continuation prefill, and EnCodec on OpenVINO CPU. Standalone Windows
CPU runs produced valid five- and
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
CPU probe also completed; native Linux GPU generation remains unvalidated.

On a two-core CPU, the cold six-second standalone trial took about twenty-five
minutes. The first 20-second segment of the WSL 2 continuation trial took
about 78 minutes; after fixing a prefill shape error, resuming its final second
from the saved segment took another 22 minutes, including model compilation.
A five-minute run can take several hours on a two-core CPU. The
MusicGen installer sets
the configurable maximum job duration to 36 hours, including for the hybrid
GPU route. The 6–20 second route uses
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

The CPU worker compiles every stage on CPU on Windows or native Linux. The
Audacity 4 **GPU** menu option uses OpenVINO GPU decoding on a detected Intel
device; the installer records that device ID so the worker uses the same GPU.
The other MusicGen stages remain on CPU. Audacity 3 used an OpenCL-backed
decoder and GPU cache buffers for this route; the Audacity 4 bridge currently
uses OpenVINO's regular GPU infer request, so performance and quality still
require hardware validation. When no Intel
OpenVINO GPU is available, **GPU** selects the experimental AMD DirectML route
if installed. That route requires a separately exported INT8 stereo ONNX decoder and ONNX Runtime DirectML on
Windows. WSL 2 starts a persistent Windows worker; the Windows worker owns the
system sleep request until it exits. Native Linux supports CPU and detected
Intel OpenVINO GPUs. The Linux ONNX Runtime CPU package does not provide
DirectML, so native Linux AMD GPU generation needs a different backend.

MusicGen reserves the first 10% of the job bar for startup. Prompt tokenization,
text encoding, conditioning, decoder session creation, and continuation setup
each report a bounded estimate. During a long compile or DirectML session
creation, a 15-second heartbeat updates the elapsed time and moves within that
stage's range. A changing startup percentage is an estimate of setup activity,
not the fraction of audio tokens generated. Audio token progress begins at 10%.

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
right RMS 0.247, correlation 0.656), so this is not duplicated mono. A listener
confirmed that both channels sound good. The Windows and Linux development
installers now accept `Stereo=Auto|Enable|Disable` and
`--stereo auto|enable|disable`, respectively; the bundle installers forward
those choices. The Audacity channel menu offers Stereo only when the installer
enabled the installed stereo model. A longer stereo run remains before a
release. The completed 300-second Windows run used the installed mono extension.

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
([`DXGI_ERROR_DEVICE_RESET`](https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/dxgi-error))
and fell back to CPU. The small logits graph still
ran on DirectML. A repeated decoder run reproduced the reset at session
creation; disabling metacommands did not help. Disabling DirectML graph fusion
initialized the decoder in 18.4 seconds and completed five sequential tokens.
The first token took 1.84 seconds, subsequent tokens 0.61–0.80 seconds, and
profiling recorded 10,265 DirectML node executions. The first token's 49
outputs again matched the OpenVINO CPU reference (worst RMSE 4.84e-6).
The native stereo INT8 decoder was exported separately. With graph fusion
disabled, it completed five sequential DirectML tokens. Its first token's
49 outputs matched the stereo OpenVINO CPU reference (worst RMSE 5.13e-6,
maximum absolute difference 2.00e-5). Profiling again recorded 10,265
DirectML node executions. Session creation took 57.4 seconds; the first
token took 7.28 seconds and the following tokens took 0.86–1.19 seconds.
These tests isolate graph fusion as the trigger in this setup; they do not
identify the failing fused operator or prove full MusicGen GPU generation.
EnCodec remains on the CPU in the hybrid route.

An experimental hybrid worker now keeps text encoding, token embedding,
sampling, and EnCodec on OpenVINO CPU while executing the INT8 stereo decoder
with ONNX Runtime DirectML. Its DirectML session disables graph fusion and
rejects a CPU fallback. A one-second stereo run completed all 57 decoder
calls and produced a valid two-channel WAV. A five-second run completed all
257 decoder calls and produced 160,000 frames per channel at 32 kHz. Both
channels contained finite, nonzero audio; their RMS levels were 0.303 and
0.345, with peaks 1.208 and 1.228 in float audio. Peak samples above unity
accounted for less than 0.1% in either channel. Neither run reported a GPU
reset. A same-seed FP32 CPU run and an INT8 CPU run produced different sampled
codes; the INT8 CPU and DirectML runs agreed on their initial codes and
diverged as stochastic sampling continued. This does not establish comparable
subjective quality. A listener approved the five-second stereo GPU result.
The Audacity menu exposes **GPU** when the installer detects either an Intel
OpenVINO GPU or the stereo DirectML route. The Intel GPU route remains
unvalidated in Audacity 4; the AMD DirectML route completed 60-second stereo
GUI jobs in Windows and Ubuntu WSL 2.

A separate one-second WSL 2 probe launched the same Windows Python worker
through Linux-to-Windows interop. The Windows worker itself acquired and
released a system-required power request around the job. Its generated
codebooks agreed 100% with the direct Windows GPU run, and the WAV files were
byte-for-byte identical. This verifies the short handoff and power-request
lifecycle; it does not verify a long job or native Linux DirectML. A 21-second
WSL continuation diagnostic also completed with a repeated synthetic
five-second context followed by one new GPU-generated second. It proves the
handoff and stitching path, not natural continuation quality.

A subsequent 21-second WSL 2 job generated its own natural 20-second stereo
segment, encoded the final five seconds as context, then generated and joined
one new second on the hybrid GPU route. The final 32 kHz stereo float WAV has
672,000 frames per channel, finite samples, a 1.334 peak, and 0.333 RMS. At
the 20-second join, the sample jump was 0.020 and the 250 ms RMS was 0.231
before versus 0.250 after. The Windows worker released its sleep request on
success. These measurements establish a valid continuation path; listening
quality still required evaluation.

A subsequent 300-second stereo DirectML run completed all 20 segments and
produced a finite 32 kHz stereo WAV. It used the prompt "Warm piano with a
steady gentle drum groove", seed 1, guidance 3, and top K 250. It ran with the
older eight-distinct-delays pattern and WAV re-encoding between segments.
Listening found poor musical quality in some passages. Peak magnitude reached
2.155; 8.98% of samples exceeded unity, with 20–26% above unity in several
15-second passages. Rough passages extend well beyond joins, so the measured
seam jump cannot by itself explain the quality issue. Compare an unmodified
one-minute excerpt with the same excerpt attenuated to a 0.95 peak before
attributing the sound to clipping or model inference. The DirectML decoder is
INT8; the [Intel Music Generation guide](https://github.com/intel/openvino-plugins-ai-audacity/blob/main/doc/feature_doc/music_generation/README.md)
notes that FP16 variants generally sound better, and also warns that long
generations can drift into noise or other unexpected content.

## Continuation seam investigation

The initial worker decoded each segment independently, re-encoded the previous
five seconds for every continuation, discarded the new decode's five-second
context, and joined the two waveforms directly. In a completed 21-second
stereo trial, the saved re-encoded context matched only 43.6% of the original
generated codebook IDs. The direct join changed by 0.0197 and 0.0182 at the
20-second boundary in the two channels. These values were at roughly the 84th
and 94th percentiles of nearby absolute sample differences; a sample jump by
itself does not establish an audible click.

[AudioCraft's MusicGen extension](https://github.com/facebookresearch/audiocraft/blob/main/audiocraft/models/musicgen.py)
retains generated audio tokens when advancing the context window. The worker
now reuses its generated codebook tail for fresh continuations; resuming from
an external segment WAV still requires encoding that WAV. This also avoids an
unnecessary EnCodec encoding pass per segment. Since the exported EnCodec
decoder accepts at most twenty seconds, the worker continues to decode
segments separately. It blends the previous segment's final 20 ms into the
same-time decoded context of the next segment before appending new audio.
This preserves the frame count. The blending follows the overlap-add approach
used by [EnCodec](https://github.com/facebookresearch/encodec/blob/main/encodec/model.py),
with a shorter overlap because only the immediate segment boundary needs
repair.

The stereo delay mask had another mismatch: it delayed the eight interleaved
codebooks as `0,1,2,3,4,5,6,7`. The
[MusicGen stereo generation code](https://github.com/huggingface/transformers/blob/main/src/transformers/models/musicgen/modeling_musicgen.py)
uses paired left/right delays `0,0,1,1,2,2,3,3`. Future stereo runs now use
the paired pattern. Mono generation is unchanged. This correction can change
the generated music itself, so the repaired old output does not validate the
new pattern; it needs a fresh listening test.

The [AudioCraft stereo guide](https://github.com/facebookresearch/audiocraft/blob/main/docs/MUSICGEN.md)
confirms both the paired delays and `[L0,R0,L1,R1,...]` codebook order. The
[Intel Audacity MusicGen source](https://github.com/intel/openvino-plugins-ai-audacity/blob/main/mod-openvino/musicgen/musicgen_for_conditional_generation.cpp)
decodes even and odd codebooks into separate channels, as this worker does.
Intel's continuation implementation re-encodes a 5- or 10-second waveform
context and explicitly notes that direct joins may click; AudioCraft's long
generation instead retains generated tokens. These references establish
structural parity for stereo routing but do not prove that a particular
generated passage sounds musical.

An offline 20 ms repair of the original 21-second trial reduced the boundary
changes to 0.0103 and 0.0073, which are the next decode's own sample changes
at that point. Duration, peak, and non-boundary samples were preserved. The
offline repair tool accepts saved segment WAVs in order and writes
a separate output, leaving the original untouched:

```powershell
python tests/repair_musicgen_seams.py `
  '<segment-000.wav>' '<segment-001.wav>' `
  --output '<seam-repaired.wav>' --fade-ms 20
```

A controlled 60-second stereo DirectML run used the same prompt, seed,
guidance, and top K as the older 300-second run, with paired stereo delays,
retained generated codebooks, and the 20 ms blend. All three continuation
contexts matched the preceding codebook tail exactly. Its final WAV had a
1.280 peak and 0.042% of samples above unity, compared with 0.339% above
unity in the first minute of the older run. At the 20-, 35-, and 50-second
joins, the final WAV's per-channel sample changes were at most 0.0029,
0.0068, and 0.0125 respectively. The trial ran in the Windows DirectML
worker; WSL handoff and listening quality remain separate checks.
The first listening review reported that this corrected 60-second stereo
output sounded good, including its 35-second handoff. This is a bounded
quality result for the tested prompt and seed, not a guarantee for all music.
The installed Windows and Ubuntu WSL 2 Audacity 4 extensions subsequently
completed matching 60-second stereo DirectML jobs. The listener found the
Windows result good and the Linux result acceptable. The WSL job launched a
persistent Windows worker, completed all four segments, and released its
Windows sleep request. The final WAV and first-segment code checkpoint had
identical SHA-256 hashes across jobs. Windows took about 81 minutes; the
WSL-launched job took about 247 minutes. DirectML session creation took 63
versus 292 seconds, and sequential token decoding took about 64 versus 201
minutes. This does not isolate the cause of the WSL speed difference. The
worker creates the DirectML session before compiling CPU text models and the
Windows bridge enforces a configurable 600-second session creation deadline.
Native Linux AMD GPU generation has not been validated.

### GPU conversion probe

`tests/probe_musicgen_gpu.py` checks a small MusicGen logits stage. The installed OpenVINO IR logits model was
converted to ONNX opset 19, and a DirectML run matched OpenVINO CPU closely
for a fixed 251-token input. This establishes conversion parity
for that stage only. The decoder has separately passed a bounded DirectML
run with graph fusion disabled; EnCodec remains untested on DirectML. The probe requires actual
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

Stereo decoder parity passed for five bounded tokens, followed by one- and
five-second end-to-end hybrid generation. The WSL handoff completed a
one-second run with a persistent Windows worker, and the mixed Windows Python
environment imports both OpenVINO and ONNX Runtime DirectML. A natural
21-second continuation passed file and seam measurements. Subsequent
60-second Windows and WSL Audacity 4 GPU jobs passed listening review. A
300-second stereo GPU job, Intel GPU hardware, and native Linux GPU generation
remain unvalidated.

The hybrid CLI requires a Windows Python environment with OpenVINO,
OpenVINO Tokenizers, and ONNX Runtime DirectML. The development installers
can expose this route as **GPU** in the Audacity device menu:

```powershell
& '<python-with-openvino-and-directml>' effects/music_generation/musicgen_mono_worker.py `
  --model-root '<musicgen-model-root>' --decoder-backend directml `
  --decoder-onnx '<validated-stereo-int8-decoder.onnx>' --device-id 0 `
  --channels 2 --tokens 250 --seed 1 --guidance 3 --top-k 250 `
  --prompt 'Warm piano with a steady gentle drum groove' `
  --output '<output-directory>/stereo-gpu-5s.wav'
```
The full generic optimization path expanded the 353 MB INT8 decoder tensor
payload to roughly 1.41 GB. That trial was stopped before ONNX validation and
its oversized artifact was removed. An isolated converter diagnostic batched
`Const` and `Convert` rewrites and skipped generic optimization. It produced
a validated 99-input, 49-output decoder ONNX model with about 353 MB of tensor
payload. The exporter now moves simple Constant tensors into external ONNX
data and aborts before writing if the payload exceeds its configurable limit.
These converter diagnostics are not changes to the installed Audacity bridge.
Run `tests/probe_musicgen_decoder_token.py` to compare a token against an
OpenVINO CPU reference and write a structured DirectML report. Its
`--disable-dml-graph-fusion` switch prevents the observed session reset in
the bounded five-token test. The report records session creation, each token,
provider execution, and HRESULTs; CPU fallback fails the probe.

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
  -ModelRoot '<path-to-musicgen-models>' -Stereo Enable -AmdGpu Enable `
  -GpuDecoderOnnx '<validated-stereo-int8-decoder.onnx>'
```

For an Intel GPU on Windows, use `-IntelGpu Enable -AmdGpu Disable` instead of
the AMD options above. `Auto` detects an Intel device; `Enable` requires one;
`Disable` leaves the Intel GPU menu route off.

Native Linux CPU or Intel GPU:

```bash
bash audacity4-native/install_linux_music_generation.sh \
  --model-root '/path/to/musicgen' --intel-gpu auto --amd-gpu disable --check-only
bash audacity4-native/install_linux_music_generation.sh \
  --model-root '/path/to/musicgen' --stereo enable --intel-gpu auto --amd-gpu disable
```

Use `--intel-gpu enable` to require an OpenVINO-visible Intel GPU, or
`--intel-gpu disable` for CPU only. The Intel GPU route compiles the decoder on
the detected device in the native Linux process; it does not use WSL or
DirectML. On WSL 2 with the validated Windows worker, `--amd-gpu enable` also
exposes the AMD DirectML route. Native Linux AMD GPU MusicGen needs a separate
backend and is not enabled by this switch.

Restart Audacity 4, then open **Generate → Extension → OpenVINO Bridge → OpenVINO
Music Generation**. An empty project is sufficient; no source audio is needed.
Enter a prompt and choose one to 300 seconds, the available channel layout,
and the available device. The generator adds a new track at the cursor. DirectML
requires stereo and a validated external ONNX decoder with its `.data` file;
the WSL 2 option additionally requires the installed Windows worker. The
display may turn off during a job;
the default sleep guard holds the system awake until the job exits.

Intel's [Music Generation feature documentation](https://github.com/intel/openvino-plugins-ai-audacity/blob/main/doc/feature_doc/music_generation/README.md)
describes text generation and continuation. The upstream
[MusicGen implementation](https://github.com/intel/openvino-plugins-ai-audacity/tree/main/mod-openvino/musicgen)
is the reference for cache layout and sampling behavior.
