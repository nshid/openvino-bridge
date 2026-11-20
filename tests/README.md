# Tests

Run the tests from the repository root. The Python suite uses `unittest` and
the Audacity 4 effect tests use Node's built-in test runner:

```bash
python3 -m unittest discover -s tests -t . -p 'test_*.py'
node --test tests/test_eta.js tests/test_precision.js tests/test_resume.js
```

On Windows, use the Python environment configured for the bridge in place of
`python3`. The native ABI test requires a compiled library and runs separately:

```bash
python3 tests/test_native.py audacity4-native/build/linux/x86_64/openvino_bridge_native.so
```

The Linux GitHub smoke workflow builds the native library and checks bridge
routing, job supervision, and bounded CPU/GPU stage-graph scheduling without
downloading models or using a GPU. The completed 100-step WSL DirectML full-song
check is recorded in [Linux setup](../docs/linux.md#full-song-wsl-directml-basic-check);
it is a manual hardware validation, not a CI smoke test.

Isolated GPU and audio trial launchers are kept under the ignored `local/trials/`
directory on the development workstation. They need saved local fixtures and
model weights and are not part of the portable test suite.

The cross-platform AudioSR suite is `tests/run_audio_sr_cross_platform_suite.ps1`.
Run it from Windows PowerShell with a 48 kHz stereo WAV, the configured Windows
bridge, a WSL DirectML Python environment, and separate output directories.
It extracts one six-second fixture, then runs Windows and Linux sequentially at
50 and 100 steps. Each pair produces a saved-stage comparison report and the
suite stops on the first failure. The Linux effect installation is not changed.
Use `-PlanOnly` to inspect the input, settings, and fresh output location first.
The PowerShell launcher holds a system-required wake request during the suite
and releases it on exit; the display may turn off.

When matching completed Windows jobs already exist, use
`tests/run_audio_sr_saved_windows_suite.ps1`. It validates that the saved
50- and 100-step jobs share the same stereo source, runs only the Linux GPU
jobs in sequence, and compares the first two 5.12-second windows at each
saved stage. The fixture is 10.14 seconds, so both windows are full. The final
audio comparison excludes the last 100 ms because the longer Windows job
crossfades into its third window there. Use `-PlanOnly` to inspect paths or
`-PreflightOnly` to verify dependencies and extract the fixture without GPU
inference. This saved-job suite measures Linux runtime; it cannot provide a
matched fresh Windows runtime measurement.

Older Windows jobs incremented the random seed across every window and stereo
channel. The saved-job suite reads the reference manifest and enables that
schedule only for its isolated Linux comparison. Current production jobs retain
their configured seed policy. A failed isolated run can resume with
`-ResumeRunDir` pointing to its existing suite output directory; the Linux
stage manifest verifies the input and settings before reusing checkpoints.
Before treating a saved Windows result as a parity reference, run
`tests/audit_audio_sr_ddim_checkpoints.py` against its `output.wav.audiosr-work`
directory to detect zero or discontinuous DDIM checkpoints.
