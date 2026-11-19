"""Make one stereo float32 excerpt for paired Windows and Linux AudioSR jobs."""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--duration-seconds", type=float, default=6.0)
    args = parser.parse_args()
    if args.output.exists() or args.start_seconds < 0 or not 0 < args.duration_seconds <= 30:
        parser.error("Output must be fresh, start nonnegative, and duration in (0, 30] seconds")
    audio, rate = sf.read(args.input, dtype="float32", always_2d=True)
    if rate != 48_000 or audio.shape[1] != 2 or not np.isfinite(audio).all():
        parser.error("Input must be finite stereo WAV at 48 kHz")
    count = round(args.duration_seconds * rate)
    first = round(args.start_seconds * rate)
    if len(audio) < first + count:
        parser.error("Input is shorter than the requested excerpt")
    sf.write(args.output, audio[first:first + count], rate, subtype="FLOAT")
    print(f"fixture={args.output} rate={rate} channels=2 start={first} samples={count}", flush=True)


if __name__ == "__main__":
    main()
