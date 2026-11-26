"""Check that MusicGen setup remains observable during model compilation."""

import contextlib
import io
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from effects.music_generation.musicgen_mono_worker import StartupStep


def main():
    log = io.StringIO()
    original = sys.__stdout__
    try:
        sys.__stdout__ = log
        with contextlib.redirect_stdout(io.StringIO()):
            with StartupStep("decoder-session", 0.065, 0.085, interval=0.01):
                time.sleep(0.05)
    finally:
        sys.__stdout__ = original
    lines = log.getvalue().splitlines()
    assert len(lines) >= 3, lines
    values = [float(re.search(r"bridge_progress=([0-9.]+)", line).group(1))
              for line in lines]
    assert values[0] == 0.065 and values[-1] == 0.085
    assert all(0.065 <= value <= 0.085 for value in values)
    assert all(left <= right for left, right in zip(values, values[1:]))
    assert all("stage=musicgen-startup-decoder-session" in line and
               "elapsed_seconds=" in line for line in lines)
    print("MusicGen startup progress during diagnostic capture: OK")


if __name__ == "__main__":
    main()
