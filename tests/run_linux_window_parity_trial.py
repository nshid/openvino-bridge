"""Run an isolated Linux DirectML AudioSR window trial from an installed config.

This never changes the Audacity extension or its job checkpoints. Use a short
source excerpt first: larger DirectML shapes have not been qualified on RX 550.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = (Path.home() / ".local/share/Audacity/Audacity4/extensions/"
                  "openvino-bridge/bridge_config.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="A short mono or stereo WAV")
    parser.add_argument("--window-seconds", choices=("1.28", "2.56", "5.12"), required=True)
    parser.add_argument("--steps", type=int, choices=(2, 20, 50, 100), default=2)
    parser.add_argument("--guidance", type=float, default=2.6)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--cross-channel-group", action="store_true",
                        help="Reuse each loaded GPU stage across stereo channels")
    parser.add_argument("--vocoder-tiles-per-worker", type=int, choices=range(5),
                        default=2, help="Restart the DirectML vocoder after this many tiles; 0 disables it")
    parser.add_argument("--output-rms", choices=("off", "intel-per-channel"),
                        default="intel-per-channel")
    parser.add_argument("--start-seconds", type=float, default=0)
    parser.add_argument("--duration-seconds", type=float,
                        help="Default: one inference window; use longer only after a short trial passes")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--keep-stage-artifacts", action="store_true",
                        help="Keep intermediate tensors for a Windows/Linux stage comparison")
    parser.add_argument("--legacy-increment-seed-for-saved-job", action="store_true",
                        help="Match the seed schedule of older saved Windows jobs")
    parser.add_argument("--legacy-seed-windows-per-channel", type=int, default=0,
                        help="Full-song windows per channel in an older saved Windows job")
    parser.add_argument("--resume", action="store_true",
                        help="Resume an isolated trial from its verified stage checkpoints")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error("Input WAV does not exist")
    duration = (float(args.window_seconds) if args.duration_seconds is None
                else args.duration_seconds)
    if args.start_seconds < 0 or duration <= 0:
        parser.error("Start and duration must be nonnegative and positive")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    sr = config["super_resolution"]
    if sr.get("backend") != "upstream-pytorch" or sr.get("device") != "DML":
        parser.error("Installed configuration must use upstream-pytorch and DML")
    checkpoint = Path(sr["pytorch_checkpoint"])
    if not checkpoint.is_file():
        parser.error("Configured Basic checkpoint does not exist")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    trial_root = Path(sr["job_root"]).parent / "trial-output"
    output = args.output or (trial_root / f"linux-window-{args.window_seconds}-{stamp}.wav")
    if not args.resume and (output.exists() or output.with_name(output.name + ".audiosr-work").exists()):
        parser.error("Use a fresh output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    audio, rate = sf.read(args.input, dtype="float32", always_2d=True)
    first = round(args.start_seconds * rate)
    last = min(len(audio), first + round(duration * rate))
    if first >= len(audio) or last <= first:
        parser.error("The selected excerpt is empty")
    trial_input = output.with_name(output.stem + ".input.wav")
    if trial_input.exists() and not args.resume:
        parser.error("Trial input path already exists")
    if args.resume:
        if not trial_input.is_file() or not output.with_name(output.name + ".audiosr-work").is_dir():
            parser.error("Resume requires the original trial input and stage checkpoints")
    else:
        sf.write(trial_input, audio[first:last], rate, subtype="FLOAT")
    command = [sys.executable, str(ROOT / "effects/audio_sr/linux_dml_backend.py"),
               str(trial_input), str(output), "--checkpoint", str(checkpoint),
               "--device", "DML", "--model-variant", "basic",
               "--window-seconds", args.window_seconds, "--steps", str(args.steps),
               "--guidance", str(args.guidance), "--seed", "42", "--threads", "2",
               "--precision", args.precision, "--output-rms", args.output_rms,
               "--vocoder-tiles-per-worker", str(args.vocoder_tiles_per_worker),
               "--require-gpu-vocoder"]
    if args.keep_stage_artifacts:
        command.append("--keep-stage-artifacts")
    if args.cross_channel_group:
        command.append("--cross-channel-group")
    if args.legacy_increment_seed_for_saved_job:
        command.append("--legacy-increment-seed-for-saved-job")
    if args.legacy_seed_windows_per_channel:
        command.extend(("--legacy-seed-windows-per-channel",
                        str(args.legacy_seed_windows_per_channel)))
    if args.resume:
        command.append("--resume")
    print(f"Isolated DirectML trial: {args.window_seconds}s, {args.steps} steps, "
          f"{args.precision}, guidance {args.guidance}; "
          f"source={trial_input}; output={output}",
          flush=True)
    started = time.monotonic()
    status = subprocess.call(command)
    print(f"trial=complete exit={status} wall_seconds={time.monotonic()-started:.1f} "
          f"output={output}", flush=True)
    raise SystemExit(status)


if __name__ == "__main__":
    main()
