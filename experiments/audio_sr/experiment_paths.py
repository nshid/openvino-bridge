"""Make AudioSR production modules importable by isolated source-tree trials."""

from pathlib import Path
import sys

effect_dir = Path(__file__).resolve().parents[2] / "effects" / "audio_sr"
sys.path.insert(0, str(effect_dir))


def runtime_file(name: str) -> Path:
    path = effect_dir / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return path
