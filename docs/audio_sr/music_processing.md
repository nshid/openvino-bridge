# Music processing research and decision (2026-10-30)

## Current decision

Keep the existing OpenVINO AudioSR Basic and Speech choices. Basic has completed
Audacity jobs; Speech still needs a separate end-to-end listening check. Do not make the
HP-codecX Music pilot the recommended processing path for a full-band music
master. On the six-second stereo listening sample, the user heard the most
rattle in the unblended HP-codecX output, less in the 50% generated high-band
blend, and the least in the 25% blend. Even the 25% result has not been
accepted as an improvement over the source. The pilot is removed from the
Audacity effect and bridge CLI while we port the remaining OpenVINO effects.
Its separate worker and saved A/B results remain for research. Do not
silently route Music to Basic AudioSR or HP-codecX.

This is a quality decision, not an inference failure: Basic AudioSR has
completed 50- and 100-step Audacity jobs, and the HP-codecX short-tail bug was
fixed. The remaining issue is whether regeneration benefits an already
full-band stereo song. Basic AudioSR can shift channel balance and add audible
textures to this material; the HP-codecX trial adds rattle.

## What the linked projects actually offer

| Project | Evidence | Fit for this song |
| --- | --- | --- |
| [Intel OpenVINO AudioSR](https://github.com/intel/openvino-plugins-ai-audacity/blob/main/doc/feature_doc/super_resolution/README.md), [original AudioSR](https://audioldm.github.io/audiosr/), [IEEE paper 10447246](https://doi.org/10.1109/ICASSP48485.2024.10447246) | General bandwidth extension to 48 kHz, with Basic and Speech checkpoints. | Keep as working restoration effect; evaluate by ear on bandwidth-limited sources. It is not a mastering substitute. |
| [drbaph/AudioSR](https://huggingface.co/drbaph/AudioSR), [AEmotionStudio/audiosr-models](https://huggingface.co/AEmotionStudio/audiosr-models) | Repackages/converts the original Basic and Speech weights. | No independent music-trained replacement. |
| [MVSEP AudioSR](https://mvsep.com/algorithms/71) | Its operator notes that AudioSR was originally trained for mono and may be unstable on stereo. | Consistent with our channel-balance concern, but does not prove its cause. |
| [Neural Analog AudioSR Online](https://neuralanalog.com/audiosr-online) and [guide](https://neuralanalog.com/docs/install-run-audiosr-github) | Uses AudioSR with selectable high-band cutoff and stereo mid/side processing. | An alternate workflow using the same model family; worth a controlled comparison only if source bandwidth is actually missing. |
| [Detail Audio Enhancement](https://detail.co/release-notes/5.5.20) and former [Clear demo](https://huggingface.co/spaces/detail-co/clear-demo-web) | Detail describes on-device cleanup of noisy recordings; the former demo is described as speech enhancement. Its Space contents/model weights were not accessible during this review. | No evidence of an available music SR checkpoint or of music-master fidelity. Do not claim a clone of Detail's model. |
| [LatentFlowSR](https://arxiv.org/abs/2604.09188), [authors' repo](https://github.com/fliu215/LatentFlowSR) | One-step latent flow-matching SR paper. The authors' repository still says code will be released later. | Cannot implement or meaningfully evaluate its trained model from the paper alone. A similar architecture without trained weights would be a new research project. |
| [UniverSR](https://github.com/woongzip1/UniverSR), [weights](https://huggingface.co/woongzip1/universr-audio) | Released general-audio flow-matching model trained on speech, music, and effects; no separate vocoder. The authors' training instructions use mono data and warn that the 24-kHz input setting is comparatively weak. | Plausible isolated pilot for genuinely bandwidth-limited music, but stereo and full-band behavior need validation before integration. |
| [Apollo](https://github.com/JusperLee/Apollo), [weights](https://huggingface.co/JusperLee/Apollo) | Released music restoration model trained primarily for low-bitrate MP3 damage. Checkpoint/license are CC BY-SA 4.0. | Best candidate when music has audible codec damage. It is not established as an enhancer for already full-band AI-generated WAVs. Review redistribution terms before an installer. |
| [NVIDIA A2SB](https://huggingface.co/nvidia/audio_to_audio_schrodinger_bridge) | Released high-resolution music bandwidth-extension/inpainting model. | Research alternative, but checkpoint has a noncommercial license and still targets missing/corrupted content. |

## Proposed music path

1. Port the other Intel OpenVINO effects as separate, accurately named Audacity
   effects. Keep speech noise suppression out of an automatic music master.
2. Build a source-preserving mastering chain for full-band music: measure
   loudness, true peak, stereo balance and spectrum; apply optional linked
   dynamic EQ, modest broadband dynamics and peak control; save separate A/B
   tracks. Do not use a generative model when no missing/corrupted band is
   established. Label this **Music Mastering**, not AudioSR or LatentFlowSR.
3. If a source has proven bandwidth loss or codec damage, pilot Apollo and
   UniverSR offline on a short excerpt. Preserve the source sample rate and
   channel identity in the A/B; compare equal-loudness versions with the
   original. Measure band energy, per-channel RMS, stereo correlation,
   transient change, clipping and runtime; use listening as the deciding gate.
4. Only add a new model to the Audacity menu after a representative full-song
   test has no rattle, channel swaps, unexpected level changes or seam noise,
   and performs acceptably on supported hardware. A new model must be optional and
   have its own clearly scoped installer assets and license review.

The 25% HP-codecX blend is a useful *control* in any later listening test,
because it is the least rattly version heard so far. It is not the reference
target: the unchanged source remains the reference for a full-band song.
