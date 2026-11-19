"""Make private, isolated AudioSR quiet-tail listening clips; never change a job.

The gain-restored variant scales the *existing* SR output. It is not equivalent
to rerunning a nonlinear model with a different input normalization rule.
"""
import experiment_paths

import argparse
import json
from pathlib import Path

import numpy as np


def variants(source: np.ndarray, processed: np.ndarray, sample_rate: int,
             clip_start: float, fade_start: float, tail_start: float):
    if source.shape != processed.shape or source.ndim != 2:
        raise ValueError("Source and SR clips must have identical frame/channel shapes")
    if not (0 <= clip_start < fade_start < tail_start):
        raise ValueError("Clip, fade, and tail times must be increasing")
    times = clip_start + np.arange(len(source)) / sample_rate
    if not np.any(times >= tail_start):
        raise ValueError("Clip must include the final model window")
    tail = source[times >= tail_start]
    centered = tail - tail.mean(axis=0, keepdims=True)
    gains = 0.5 / (np.max(np.abs(centered), axis=0) + 1e-8)
    blend = np.clip((times - fade_start) / (tail_start - fade_start),
                    0.0, 1.0)[:, None]
    restored = processed * (1.0 - blend + blend / gains[None, :])
    bypass = processed * (1.0 - blend) + source * blend
    return restored, bypass, gains


def main() -> None:
    import soundfile as sf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--processed", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--clip-start", type=float, default=188.0)
    parser.add_argument("--fade-start", type=float, default=190.55)
    parser.add_argument("--tail-start", type=float, default=190.76)
    args = parser.parse_args()
    with sf.SoundFile(args.source) as source_file, sf.SoundFile(args.processed) as processed_file:
        if (source_file.samplerate != processed_file.samplerate
                or source_file.frames != processed_file.frames
                or source_file.channels != processed_file.channels):
            raise ValueError("Source and SR WAV metadata differ")
        rate = source_file.samplerate
        first = round(args.clip_start * rate)
        if first < 0 or first >= source_file.frames:
            raise ValueError("Clip start falls outside the source")
        source_file.seek(first)
        processed_file.seek(first)
        source = source_file.read(dtype="float32", always_2d=True)
        processed = processed_file.read(dtype="float32", always_2d=True)
    if not np.isfinite(source).all() or not np.isfinite(processed).all():
        raise ValueError("Non-finite audio")
    restored, bypass, gains = variants(
        source, processed, rate, args.clip_start, args.fade_start,
        args.tail_start)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    paths = {}
    for name, audio in (("original", source), ("current_sr", processed),
                        ("gain_restored_trial", restored),
                        ("source_bypass_trial", bypass)):
        path = args.output_dir / f"{name}.wav"
        sf.write(path, audio, rate, subtype="PCM_24")
        paths[name] = str(path)
    report = {"status": "isolated_ab", "production_modified": False,
              "clip_start_seconds": args.clip_start,
              "fade_start_seconds": args.fade_start,
              "tail_start_seconds": args.tail_start,
              "inverse_input_normalization_gain_per_channel": gains.tolist(),
              "note": "Output-level counterfactuals, not model reruns or validated fixes",
              "audio": paths}
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2),
                                                  encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
