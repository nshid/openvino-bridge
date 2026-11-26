"""Rebuild a completed MusicGen WAV with short decoded-context overlap blends.

Keeps all saved segment WAVs and the original joined output untouched.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from effects.audio_sr.audio_sr_float_wav import write_float32
from effects.music_generation.musicgen_seams import blend_context_tail, read_float_wav


def rebuild(paths: list[Path], context_samples: int, fade_samples: int) -> tuple[np.ndarray, list]:
    if len(paths) < 2:
        raise ValueError("Provide at least two saved segment WAVs")
    pieces = [read_float_wav(paths[0])]
    seams = []
    for path in paths[1:]:
        decoded = read_float_wav(path)
        if decoded.shape[0] != pieces[0].shape[0] or decoded.shape[1] <= context_samples:
            raise ValueError(f"Invalid MusicGen continuation segment: {path}")
        old_jump = (decoded[:, context_samples] - pieces[-1][:, -1]).tolist()
        pieces[-1] = blend_context_tail(pieces[-1], decoded,
                                        context_samples, fade_samples)
        new_jump = (decoded[:, context_samples] - pieces[-1][:, -1]).tolist()
        seams.append({"second": sum(piece.shape[1] for piece in pieces) / 32000,
                      "original_jump": old_jump, "repaired_jump": new_jump})
        pieces.append(decoded[:, context_samples:])
    return np.concatenate(pieces, axis=1), seams


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segments", nargs="+", type=Path,
                        help="Ordered segment-000.wav, segment-001.wav, ...")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context-seconds", type=int, default=5)
    parser.add_argument("--fade-ms", type=float, default=20)
    parser.add_argument("--reference-original", type=Path,
                        help="Check that only the intended fade windows changed")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    if args.context_seconds != 5 or not 1 <= args.fade_ms <= 100:
        parser.error("Use a five-second context and 1–100 ms fade")
    audio, seams = rebuild(args.segments, args.context_seconds * 32000,
                           round(args.fade_ms * 32))
    verification = {}
    if args.reference_original:
        original = read_float_wav(args.reference_original)
        if original.shape != audio.shape:
            raise ValueError("Original WAV duration or channels differ from rebuilt segments")
        inside_fade = np.zeros(audio.shape[1], dtype=bool)
        fade_samples = round(args.fade_ms * 32)
        for seam in seams:
            end = round(seam["second"] * 32000)
            inside_fade[end - fade_samples:end] = True
        if not np.array_equal(original[:, ~inside_fade], audio[:, ~inside_fade]):
            raise RuntimeError("Rebuild changed samples outside the seam fades")
        verification = {"changed_samples": int(np.count_nonzero(original != audio)),
                        "outside_fade_identical": True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_float32(args.output, audio, 32000)
    print(json.dumps({"output": str(args.output), "seconds": audio.shape[1] / 32000,
                      "channels": audio.shape[0], "fade_ms": args.fade_ms,
                      "seams": seams, "verification": verification}, indent=2))


if __name__ == "__main__":
    main()
