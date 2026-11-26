"""Summarize clipping and saved continuation seams without model inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_musicgen_seam import stats
from effects.music_generation.musicgen_seams import read_float_wav


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Completed MusicGen float WAV")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    audio = read_float_wav(args.output)
    pieces = sorted(args.output.parent.glob(f"{args.output.stem}.segment-*.wav"))
    report = {
        "duration_seconds": audio.shape[1] / 32000,
        "channels": int(audio.shape[0]),
        "peak": float(np.max(np.abs(audio))),
        "fraction_above_full_scale": float(np.mean(np.abs(audio) > 1)),
        "segments": [],
        "seams": [],
    }
    generated_frames = 0
    for i, path in enumerate(pieces):
        part = read_float_wav(path)
        context = 0 if i == 0 else 5 * 32000
        generated = part[:, context:]
        if i:
            seam_frame = generated_frames
            if seam_frame <= 0 or seam_frame >= audio.shape[1]:
                raise ValueError("Saved MusicGen segment exceeds the final WAV duration")
            seam = stats(read_float_wav(pieces[i - 1]), part, 5)
            seam["index"] = i
            seam["second"] = seam_frame / 32000
            seam["final_output_sample_jump"] = (
                audio[:, seam_frame] - audio[:, seam_frame - 1]).tolist()
            with np.load(pieces[i - 1].with_suffix(".codes.npz")) as old, \
                    np.load(path.with_suffix(".codes.npz")) as current:
                seam["context_code_match_fraction"] = float(np.mean(
                    old["audio_ids"][..., -250:] ==
                    current["audio_ids"][..., :250]))
            report["seams"].append(seam)
        report["segments"].append({
            "index": i,
            "generated_seconds": generated.shape[1] / 32000,
            "peak": float(np.max(np.abs(generated))),
            "fraction_above_full_scale": float(np.mean(np.abs(generated) > 1)),
        })
        generated_frames += generated.shape[1]
    if pieces and generated_frames != audio.shape[1]:
        raise ValueError("Saved segment durations do not reconstruct the final WAV")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"duration_seconds": report["duration_seconds"],
                      "peak": report["peak"],
                      "fraction_above_full_scale": report["fraction_above_full_scale"],
                      "seam_count": len(report["seams"]),
                      "code_match_min": min((s["context_code_match_fraction"]
                                             for s in report["seams"]), default=None),
                      "code_match_max": max((s["context_code_match_fraction"]
                                             for s in report["seams"]), default=None)},
                     indent=2))


if __name__ == "__main__":
    main()
