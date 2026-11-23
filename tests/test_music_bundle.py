"""Check the minimal music extension bundle without installing Audacity files."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
FILES = (
    "ov_bridge.py", "awake_clock.py", "job_expiry.py", "job_sleep_guard.py",
    "effects/music_separation/htdemucs_onnx_worker.py",
    "effects/music_separation/htdemucs_worker.py",
    "effects/noise_suppression/denseunet_noise_probe.py",
    "effects/audio_sr/audio_sr_float_wav.py",
    "effects/audio_sr/audio_sr_eta_history.py",
)


def main() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        bundle = Path(temporary)
        for name in FILES:
            destination = bundle / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(PROJECT / name, destination)
        check = subprocess.run(
            [sys.executable, "-c",
             "import ov_bridge; from effects.music_separation import "
             "htdemucs_onnx_worker; print('music bundle imports: OK')"],
            cwd=bundle, capture_output=True, text=True, check=True,
        )
        assert "music bundle imports: OK" in check.stdout
    print("Music extension bundle: OK")


if __name__ == "__main__":
    main()
