"""Exercise the Windows DirectML worker's owner and runtime termination paths."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(model: Path, decoder: Path, output: Path, *, owner: bool) -> tuple[int, str]:
    command = [sys.executable,
               str(ROOT / "effects/music_generation/musicgen_mono_worker.py"),
               "--model-root", str(model), "--decoder-backend", "directml",
               "--decoder-onnx", str(decoder), "--channels", "2",
               "--tokens", "50", "--prompt", "Warm piano and gentle drums",
               "--output", str(output), "--max-hours", "0.001"]
    if owner:
        command.append("--owner-stdin")
    child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        lines = []
        for line in child.stdout:
            lines.append(line)
            if owner and "event=acquired host=windows" in line:
                child.stdin.close()
        code = child.wait(timeout=30)
        return code, "".join(lines)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--decoder-onnx", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("Windows is required")
    for owner, expected, marker in ((True, 130, "owner-lost"),
                                    (False, 124, "timeout")):
        output = args.output_dir / ("owner-test.wav" if owner else "timeout-test.wav")
        if output.exists():
            parser.error(f"Refusing to overwrite {output}")
        code, log = run(args.model_root, args.decoder_onnx, output, owner=owner)
        assert code == expected and f"stage=musicgen-directml-{marker}" in log, (code, log)
        assert not output.exists()
        print(f"MusicGen Windows DirectML {marker} cleanup: OK", flush=True)


if __name__ == "__main__":
    main()
