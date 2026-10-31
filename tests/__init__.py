"""Source-tree test imports for effect modules and isolated pilots."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "effects/audio_sr", ROOT / "effects/noise_suppression",
                  ROOT / "experiments/audio_sr", ROOT / "experiments/music",
                  ROOT / "legacy/nyquist-queue"):
    sys.path.insert(0, str(directory))
