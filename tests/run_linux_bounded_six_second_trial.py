"""Isolated six-second Basic AudioSR trial using bounded 1.28-second windows.

Each window is processed sequentially by the checkpointed Linux stage trial.
Adjacent windows overlap by 80 ms and are crossfaded. No Audacity files are
installed or changed. This is an experimental shape, not upstream's normal
5.12-second window.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


RATE = 48000
DURATION = 6.0
WINDOW = 61440
HOP = 57600
OVERLAP = WINDOW - HOP
STARTS = tuple(range(0, 5 * HOP, HOP))
WORKER = Path(__file__).with_name("run_linux_bounded_audio_sr_trial.py")


def input_excerpt(path: Path) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[1] != 1 or not np.isfinite(audio).all():
        raise ValueError("The six-second trial requires finite mono input")
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        audio = resample_poly(audio[:, 0], RATE // divisor, rate // divisor)
    else:
        audio = audio[:, 0]
    if len(audio) < STARTS[-1] + WINDOW:
        raise ValueError("The input must contain at least 6.08 seconds")
    return np.asarray(audio, dtype=np.float32)


def check_window(folder: Path, source: np.ndarray, start: int,
                 steps: int, guidance: float) -> np.ndarray:
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    if (report.get("status") != "passed" or report.get("steps") != steps
            or not math.isclose(report.get("guidance", -1), guidance)):
        raise ValueError(f"Window settings or status differ: {folder}")
    reference, rate = sf.read(folder / "source_excerpt.wav", dtype="float32")
    result, out_rate = sf.read(folder / "bounded_audio_sr.wav", dtype="float32")
    if (rate != RATE or out_rate != RATE or reference.shape != (WINDOW,)
            or result.shape != (WINDOW,) or not np.isfinite(result).all()
            or not np.array_equal(reference, source[start:start + WINDOW])):
        raise ValueError(f"Window audio or source differs: {folder}")
    return result


def assemble(parts: list[np.ndarray], length: int) -> np.ndarray:
    accumulation = np.zeros(STARTS[-1] + WINDOW, dtype=np.float64)
    weights = np.zeros_like(accumulation)
    for index, (start, values) in enumerate(zip(STARTS, parts)):
        fade = np.ones(WINDOW, dtype=np.float64)
        if index:
            fade[:OVERLAP] = np.arange(OVERLAP) / OVERLAP
        if index + 1 < len(parts):
            fade[-OVERLAP:] = 1 - np.arange(OVERLAP) / OVERLAP
        accumulation[start:start + WINDOW] += values * fade
        weights[start:start + WINDOW] += fade
    if np.min(weights[:length]) < 0.999999:
        raise ValueError("Crossfade left an uncovered sample")
    return (accumulation[:length] / weights[:length]).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-wav", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--first-window", type=Path,
                        help="Reuse a previously validated 0-second window")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=2.6)
    parser.add_argument("--timeout-seconds", type=float, default=600)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if sys.platform != "linux" or not args.checkpoint.is_file():
        parser.error("Linux and a local Basic checkpoint are required")
    source = input_excerpt(args.input_wav)
    digest = hashlib.sha256(source[:round(DURATION * RATE)].tobytes()).hexdigest()
    if args.resume:
        previous = args.output_dir / "report.json"
        if not previous.is_file():
            parser.error("Resume requires an existing six-second trial report")
        prior = json.loads(previous.read_text(encoding="utf-8"))
        if (prior.get("steps") != args.steps
                or not math.isclose(prior.get("guidance", -1), args.guidance)
                or prior.get("input_sha256") != digest):
            parser.error("Resume settings or input differ from the saved trial")
    else:
        try:
            args.output_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error(f"Use a fresh output directory: {args.output_dir}")
    report = {"status": "running", "production_modified": False,
              "scope": "five bounded 1.28-second mono windows, 80 ms overlap",
              "steps": args.steps, "guidance": args.guidance,
              "input_sha256": digest,
              "windows": []}
    parts = []
    try:
        for index, start in enumerate(STARTS):
            folder = (args.first_window if index == 0 and args.first_window
                      else args.output_dir / f"window_{index:02d}")
            if not (index == 0 and args.first_window):
                existing = args.resume and folder.exists()
                command = [sys.executable, str(WORKER),
                           "--checkpoint", str(args.checkpoint),
                           "--input-wav", str(args.input_wav),
                           "--output-dir", str(folder),
                           "--start-seconds", str(start / RATE),
                           "--steps", str(args.steps),
                           "--guidance", str(args.guidance),
                           "--timeout-seconds", str(args.timeout_seconds)]
                if existing:
                    saved = folder / "report.json"
                    if saved.is_file() and json.loads(saved.read_text(encoding="utf-8")).get("status") == "passed":
                        parts.append(check_window(folder, source, start, args.steps,
                                                  args.guidance))
                        report["windows"].append({"index": index,
                                                  "start_seconds": start/RATE,
                                                  "wall_seconds": 0.0,
                                                  "folder": str(folder)})
                        print(f"trial=window-reuse index={index}", flush=True)
                        continue
                    command.append("--resume")
                print(f"trial=window-start index={index} start_seconds={start/RATE:.2f}",
                      flush=True)
                started = time.monotonic()
                with (args.output_dir / f"window_{index:02d}.log").open(
                        "w", encoding="utf-8") as log:
                    process = subprocess.run(command, stdout=log,
                                             stderr=subprocess.STDOUT, check=False)
                if process.returncode:
                    raise RuntimeError(f"Window {index} exited {process.returncode}; "
                                       f"see {args.output_dir / f'window_{index:02d}.log'}")
                seconds = round(time.monotonic() - started, 3)
            else:
                seconds = 0.0
                print("trial=window-reuse index=0", flush=True)
            parts.append(check_window(folder, source, start, args.steps,
                                      args.guidance))
            report["windows"].append({"index": index, "start_seconds": start/RATE,
                                      "wall_seconds": seconds,
                                      "folder": str(folder)})
            print(f"trial=window-complete index={index} seconds={seconds}", flush=True)
        length = round(DURATION * RATE)
        combined = assemble(parts, length)
        if not np.isfinite(combined).all():
            raise ValueError("Nonfinite assembled audio")
        sf.write(args.output_dir / "source_6s.wav", source[:length], RATE,
                 subtype="FLOAT")
        sf.write(args.output_dir / "bounded_2p6_50step_6s.wav", combined, RATE,
                 subtype="FLOAT")
        report["status"] = "passed"
        report["audio"] = str(args.output_dir / "bounded_2p6_50step_6s.wav")
        report["peak"] = float(np.max(np.abs(combined)))
        report["rms"] = float(np.sqrt(np.mean(combined.astype(np.float64)**2)))
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n",
                                                  encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
