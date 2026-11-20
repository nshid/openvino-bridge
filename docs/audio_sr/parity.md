# AudioSR output parity and music evaluation

The Audacity 4 effect now offers only Basic and Speech. It exposes Intel-style
per-window output RMS, seed, and guidance controls. RMS is on by default, as in
Intel's Audacity 3 effect; the user may turn it off. The old whole-window
silence bypass and 1.28/2.56-second GPU tails are disabled in the installed
Intel-style configuration. RMS scales each channel's raw generated
window to that channel's source RMS **before** the existing 100 ms crossfade.
Raw model checkpoints remain unchanged, so the output stage can be compared
again without repeating inference.
The RMS-on handoff is 32-bit float, matching Audacity's ability to retain
samples above full scale without forcing PCM clipping. RMS-off output keeps
the existing 24-bit PCM handoff.

This is processing alignment, not sample-identical output. Intel offers 5.12-
and 10.24-second chunks; the validated FP32 DirectML path currently uses 5.12.
The bridge now uses Intel's integer conditioning rate inferred from twice the
cutoff, with a bounded SoX resample instead of the former rounded 1-kHz rate.
Intel resamples through Audacity, so the resampler, filters, GPU/CPU inference,
and vocoder may still differ numerically. The same seed is now supplied to
every window, matching Intel's window scheduling. New checkpoint identities
prevent resuming old conditioning or seed-policy outputs into a new run.

## Evidence from saved full-song windows

The source, baseline, and Intel-style clips are in
`trial-output/fullsong50-rms-ab-20261028` and
`trial-output/fullsong100-rms-ab-20261028`. Both reports reconstructed the
saved output with maximum absolute error of approximately `1.2e-7`. In these
jobs, uncapped per-channel RMS produced no sample over 1.0 (peak 0.7855 for
50 steps, 0.7429 for 100 steps); the 0.99 peak-capped versions are therefore
the same for these clips. This is an offline output-stage result, **not** a
render from Intel's plug-in.

| Excerpt / measure | Baseline 50 | Source-RMS 50 | Baseline 100 | Source-RMS 100 |
| --- | ---: | ---: | ---: | ---: |
| 2:17–2:29, median level relative to source | +0.45 dB | -0.03 dB | +1.06 dB | -0.05 dB |
| 2:58–3:08, median level relative to source | -0.77 dB | 0.00 dB | +0.21 dB | 0.00 dB |
| 2:20.56 seam, level change relative to source | -3.42 dB | -0.42 dB | -2.16 dB | -0.41 dB |
| 2:20.56 seam, stereo-balance change relative to source | +1.08 dB | -0.12 dB | +2.34 dB | +0.01 dB |
| 3:00.72 seam, stereo-balance change relative to source | -2.11 dB | -0.12 dB | -0.51 dB | -0.01 dB |

The short-time measures use half-second bins. Seam changes compare the bins
immediately before and after a model-window boundary. The 50-step stereo
excerpt's worst half-second balance shift falls from about 4.55 dB to about
0.34 dB. These measures show level and balance behavior; they do not establish
that the generated high-frequency shaker or scratchiness is corrected.

### Follow-up on the two listening passages

Both saved jobs have byte-identical input WAVs and the same model path, seed
(`42`), guidance (`3.5`), FP32 backend, window size, and stage reuse settings.
The recorded inference setting that changes is 50 versus 100 DDIM steps. The
50-step job's new silence policy only bypassed its final window, outside these
passages. The saved conditioner tensors for window 36 match byte-for-byte in
both channels across the two jobs.

- At 2:25.58, the conditioning window changes from a roughly 6 kHz inferred
  cutoff to roughly 12.8 kHz. Before that boundary, processed audio has about
  26–34 dB more energy above 8 kHz than the source; after it, the output's
  above-8-kHz level nearly matches the source. This accounts for the abrupt
  change in the scratchy high band. It is a change in inferred bandwidth,
  not a silence bypass. A source texture may be present, but energy alone
  cannot tell whether the new sound is an amplification or a new timbre.
- Window 36 starts at 3:00.72. In the 50-step raw output, its left-channel
  RMS is 0.0916 versus source 0.1439, while its right-channel RMS is 0.1534
  versus source 0.1461. Per-channel RMS applies gains of about 1.571 left
  and 0.953 right. This restores overall balance, but the left channel's
  above-8-kHz energy at 3:03 is still about 14 dB above the source. The
  right channel and the 100-step result remain close to the source there.
  Thus output RMS alone cannot make the 50-step music result acceptable.

`trial-output/section-analysis-20261028/level.json` and `stereo.json` contain
half-second full-band and high-band measurements. Three normalized diagnostic
high-pass clips isolate the 3:01–3:05.5 band above 8 kHz. Their levels were
matched for audition; they are not candidate mastered outputs.

The listening comparison confirmed that a beat-matched shaker is audible even
in the source high-band clip. The evidence therefore supports excessive
amplification/reconstruction of an existing rhythmic texture, rather than an
entirely novel rhythmic event. It does not establish whether the generated
high-frequency timbre precisely matches the source.

An offline Music-band pilot uses a source-aware high-band detector on the
already RMS-matched stereo excerpt. In model window 36 it detected a 13.22 dB
above-8-kHz excess in the left channel and a 0.62 dB excess in the right.
The `music_band_50_candidate_v3.wav` trial uses a 6 kHz high shelf and smooth
half-second fades to lower the excess on the left only. At 3:03, left
above-8-kHz energy moved from -25.80 to -35.86 dB, compared with -39.52 dB
in the source. The candidate peak is 0.534; the same detector leaves the
100-step excerpt byte-for-byte unchanged (`maxDelta: 0`). This is a single
saved-window listening trial and is **not installed** in Audacity. The earlier
phase-shifted high-pass subtraction trial failed its frequency check and must
not be treated as an audio-quality candidate.

Listening rejected the Music-band v3 candidate: it lowers the shaker but the
texture still switches on and off unnaturally. A read-only 39-window survey
(`trial-output/section-analysis-20261028/fullsong_window_survey.json`) found
four windows with at least 6 dB of credible above-8-kHz excess in the raw
50-step output and six in the raw 100-step output. Window 36 at 3:00.72 is the
only flagged 50-step window without a corresponding 100-step excess. This
supports 100 steps for the reported shaker passage, not a claim that 100 steps
are cleaner across the whole song. Energy flags require listening and are not
automatic artifact labels.

The offline hybrid trial (`audio_sr_hybrid_steps_trial.js`) substitutes the
saved 100-step result for window 36 only, applies source-relative RMS per
channel, and uses the existing 100 ms crossfade. Its pure 50-step and pure
100-step reconstructions match the existing listening clips exactly (maximum
sample difference 0). At 3:03, the hybrid left-channel above-8-kHz level is
-38.87 dB versus -39.52 dB in the source and -25.80 dB in the 50-step RMS
output. The hybrid peak is 0.534. This is **not installed**; listening must
check both the shaker and the transitions around 3:00.72 and 3:05.74. Running
100 steps for only one window also requires a second diffusion pass or mixed
step scheduling, so this trial alone does not establish a speed benefit.

Listening subsequently confirmed that both hybrid transitions sound natural.
A retrospective two-stage selector flags windows 17 and 36 from the 50-step
output using credible source upper-band energy, at least 8 dB of excess, and
at least 2 dB of stereo-balance shift. Comparing the saved 100-step results
retains only window 36: its upper-band excess falls by at least 6 dB to at
most 3 dB, while stereo balance moves at least 2 dB closer to the source.
Window 17 does not improve enough. The selector reproduces the auditioned
hybrid byte-for-byte (SHA-256 match). These thresholds were chosen after
examining this song, so they must be checked on independent music before use
in the installed effect. A real implementation would render 50 steps first,
rerender only suspects at 100 steps, then choose the better result; the saved
full-song 100-step output only simulates that second stage here.

An independent song, Better Than You v2, confirmed that raw 50-step windows 5
and 6 have large stereo/upper-band deviations that 100 steps reduces. However,
the source-RMS hybrid made a beat-matched shaker newly audible during one
substituted 100-step window. The raw 100-step result sounded closest to the
source at a lower level. Exact per-window RMS would also exceed full scale in
several excerpts (50-step peak 1.55 in one clip). The offline raw hybrid keeps
the 100-step samples bit-for-bit inside both selected windows and has no
per-window gain. The installed effect has not adopted automatic mixed-step
rendering; per-window RMS is now a user-selectable Intel-style control.

## Linux DirectML 5.12-second preview

A saved Windows FP32 Basic job supplies the source and a 50-step, guidance 3.5
level reference. The new Linux previews use the same 5.12-second stereo source
excerpt, seed 42, guidance 2.6, and 20 steps. Output RMS matching was off.
The differing steps and guidance make this a **level comparison**, not a
waveform parity test.

| Output | Peak | RMS | RMS vs Windows 50-step reference |
| --- | ---: | ---: | ---: |
| Source | 0.267617 | 0.039239 | — |
| Windows FP32, 50 steps, guidance 3.5 | 0.500001 | 0.074492 | reference |
| Linux FP32, 20 steps, guidance 2.6 | 0.500001 | 0.076761 | +3.05% |
| Linux FP16, 20 steps, guidance 2.6 | 0.500001 | 0.076802 | +3.10% |

The FP32 vocoder exhausted RX 550 video memory on its fourth tile. A fresh
worker resumed the three saved tiles and finished. In the FP16 grouped run,
the vocoder also exhausted video memory after saving four tiles; the new
bounded retry restarted it automatically, and the stereo output completed.
The retry stops when a failed worker saves no additional tile. Short FP16
output was 0.053% higher in RMS than the same-parameter FP32 output, with
0.327% relative waveform RMSE and an identical peak. It still needs listening
review; grouping and resumed attempts prevent a clean FP16 speed comparison.
An earlier matched 100-step FP32 saved-window comparison, including the Windows Torch
finishing stage, had 0.0122% relative waveform RMSE over 10.14 seconds of
stereo audio. A later 136.68-second Linux WSL DirectML CLI job completed at
100 steps after checkpointed resume; see [Linux setup](../linux.md#full-song-wsl-directml-basic-check).
That full-song run has no matched Windows waveform reference, and a complete
Linux CPU run remains unverified.

An isolated Linux OpenVINO CPU Basic check used a 0.5-second stereo excerpt,
two DDIM steps, the standard 10.24-second CPU model window, and a 900-second
job limit. On the two-core A6 test host, conditioner compilation took 104
seconds and inference took 338 seconds. DDPM compiled and completed its first
step before the job reached the limit. The bridge released the Windows sleep
request on timeout. This check confirms that CPU inference starts, **not**
that a complete CPU WAV is produced. The reusable harness is
`tests/run_linux_cpu_smoke.py`; a faster host can run it with a longer bound.

The 20-step FP32/FP16 previews establish close short-clip levels. They do not
establish equal quality at 50 or 100 steps. The RX 550 vocoder needed
checkpointed retries for both previews, and WSL startup was inconsistent
during the trials. A later full-song WSL DirectML FP32 run completed, but it
does not establish FP16 quality or repeatable stability on other hardware.

A later isolated vocoder trial used the first 512 mel frames from a saved
100-step Linux window. The GPU processed the same four 128-frame tiles in two
fresh workers, two tiles per worker. The assembled 5.12-second waveform matched
the corresponding prefix of the saved vocoder output exactly: relative RMSE
0 and maximum absolute difference 0. The vocoder stage took 267 seconds on
the RX 550. This validates the worker boundary and unchanged tile output,
not the speed or stability of an entire AudioSR job. The production WSL route
now defaults to two tiles per worker; `tests/run_linux_vocoder_graph_trial.py`
and its PowerShell wrapper reproduce the isolated comparison.

The isolated runner is `tests/run_linux_window_parity_trial.py`. The Windows
power-guarded wrappers `tests/run_audio_sr_linux_case.ps1` and
`tests/run_audio_sr_linux_matrix.ps1` can write trial outputs and logs to
ignored local runtime directories. The matrix runs cases sequentially; the
single-case wrapper supports a bounded resume after a worker error.

## Parity sequence

1. Listen to source, baseline, and source-RMS clips for 50 and 100 steps. Check
   2:17–2:29 for level motion and 2:58–3:08 for stereo motion and the generated
   high-frequency sound. If the RMS candidate is preferred, run a short Audacity
   50-step job with the new mode before enabling it by default.
2. Establish **Basic** output parity with fixed input, model hashes, 5.12 s
   windows, seed, guidance, and steps. Compare the source, conditioned waveform,
   mel, DDIM latent, VAE output, raw vocoder output, and postprocessed window.
   Vary conditioning cutoff/resampling first, then random draws, then the
   vocoder. The bridge uses the same integer target rate as Intel, but SoX and
   Audacity resamplers may differ. Quantify audio differences at each stage
   before claiming output parity.
3. Repeat the same exercise for the **Speech** checkpoint on a speech sample,
   with pauses and trailing silence. Speech is a different model and should not
   be treated as the solution for music.
4. Keep music restoration experiments outside this AudioSR effect. Basic remains
   Intel's general-audio choice, including for music when bandwidth restoration
   is appropriate. Any future music-specific processor needs its own listening
   and stereo validation before it is offered in Audacity.

Intel's Basic model is described as applicable to music, but at least one user
reported newly generated high-frequency artifacts on a compressed song. The
original AudioSR authors explain that spectral gaps from lossy compression can
depart from the low-pass-filtered losses simulated for training. This is a
plausible hypothesis, not a diagnosis of our song. A scalar RMS gain cannot
selectively remove generated high frequencies.

## Other engines

Kuleshov's neural audio super-resolution project demonstrates piano output,
but its documented downloadable pretrained checkpoint is for one speech
speaker and its published runtime is old TensorFlow/Keras. UniverSR publishes a
general-audio checkpoint for music, speech, and effects, but documents CUDA
requirements; its suitability for this AMD GPU and for stereo needs a separate
compatibility test. Both belong under a future **Engine** choice after a
working model, weights, installation path, and listening test are verified.

References:

- Intel AudioSR description: https://github.com/intel/openvino-plugins-ai-audacity/blob/main/doc/feature_doc/super_resolution/README.md
- Intel plug-in code: https://github.com/intel/openvino-plugins-ai-audacity/blob/main/mod-openvino/OVAudioSR.cpp
- Original AudioSR guidance: https://github.com/haoheliu/versatile_audio_super_resolution/blob/main/example/how_to_make_audiosr_work.md
- Music artifact report: https://www.reddit.com/r/audacity/comments/1ujbhra/openvino_ai_tools_super_resolution_does_it_work/
- Kuleshov model and code: https://github.com/kuleshov/audio-super-res
- UniverSR model and code: https://github.com/woongzip1/UniverSR
