"""Check the minimal MusicGen extension files without installing an extension."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "ov_bridge.py", "awake_clock.py", "job_expiry.py", "job_sleep_guard.py",
    "effects/audio_sr/audio_sr_float_wav.py",
    "effects/audio_sr/audio_sr_eta_history.py",
    "effects/music_generation/musicgen_mono_worker.py",
    "effects/music_generation/musicgen_dml_decoder.py",
    "effects/music_generation/musicgen_seams.py",
    "effects/music_generation/musicgen_windows_handoff.py",
)


def main() -> None:
    manifest = json.loads((ROOT / "audacity4-native/manifest_music_generation.json").read_text(encoding="utf-8"))
    assert manifest["contributes"]["audacity.effects"][0]["group"] == "generate"
    with tempfile.TemporaryDirectory() as temp:
        bundle = Path(temp)
        for name in FILES:
            destination = bundle / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, destination)
        check = subprocess.run(
            [sys.executable, "-c", "import ov_bridge; "
             "from effects.music_generation.musicgen_dml_decoder import DirectMLDecoder; "
             "from effects.music_generation.musicgen_windows_handoff import run_windows_handoff; "
             "from effects.music_generation.musicgen_seams import blend_context_tail; "
             "print('musicgen bundle imports: OK')"],
            cwd=bundle, capture_output=True, text=True, check=True,
        )
        assert "musicgen bundle imports: OK" in check.stdout
    print("MusicGen extension bundle: OK")


if __name__ == "__main__":
    main()
