# OpenVINO Bridge for Audacity 4

An independent project bringing OpenVINO audio effects to Audacity 4. This
private repository is in development; [Releases](https://github.com/nshid/openvino-bridge/releases)
will contain installers after clean-machine testing.

| Effect | Status |
| --- | --- |
| Super Resolution (AudioSR Basic and Speech) | Audacity 4 adapter available |
| Noise suppression (DeepFilterNet3) | Next adapter target; DenseUNet legacy pilot exists |
| Music separation (HTDemucs) | Planned |
| Whisper transcription | Planned |
| Music generation | Planned |

`audacity4-native/` contains the Audacity extension, `effects/` contains model
workers by effect, `tests/` contains automated checks, and `docs/` contains
setup and development guidance. Isolated trials live in `experiments/`.
Workstation-specific scripts and job data are excluded from Git.

AudioSR holds a per-job system-awake request while processing. On Windows it
uses the job's Windows process; under WSL it starts a Windows-side holder whose
stdin is owned by the Linux job; on native Linux it uses a logind idle inhibitor.
The display may still turn off. The AudioSR dialog has a default-on **Prevent
system sleep** checkbox for each job. `super_resolution.prevent_sleep_during_job`
defaults to `true`, and `super_resolution.max_job_duration_hours` defaults to
`12`. Both are in the local `bridge_config.json`; the maximum stops the job
and releases the request. This does not change the machine's power plan.

See [usage](docs/Usage.md), [Linux development setup](docs/linux.md),
[effect status](docs/effects.md), and [contributing](CONTRIBUTING.md).
The Windows installer and both platform release packages remain planned.

AudioSR Basic completed a 136.68-second stereo WSL 2 DirectML run on Ubuntu
22.04 and a Radeon RX 550 with FP32, 100 steps, guidance 2.6, and 5.12-second
windows. The output passed file and level checks, and a listening review found
it sounded good. This was a checkpointed CLI run; a full-song Audacity effect
run and native Linux GPU run remain to be tested. See the [Linux test
notes](docs/linux.md#full-song-wsl-directml-basic-check).

Support development: [Buy Me a Coffee](https://buymeacoffee.com/nshidbaby)
or visit [Darkhorse AI Music](https://www.youtube.com/@darkhorseaimusic) on
YouTube.

Official sources: [Audacity downloads](https://www.audacityteam.org/download/)
(including Windows installer and portable builds),
[Intel's OpenVINO Audacity plugin](https://github.com/intel/openvino-plugins-ai-audacity),
[OpenVINO](https://github.com/openvinotoolkit/openvino), and
[AudioSR](https://github.com/haoheliu/versatile_audio_super_resolution).
