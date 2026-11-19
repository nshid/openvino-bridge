"""Offline AudioSR quiet-span level-cap A/B; never changes the installed effect."""
import experiment_paths

import argparse
import json
from pathlib import Path

import numpy as np
from audio_sr_silence_policy import limit_quiet_output
from denseunet_noise_probe import read_wav_selection, write_pcm24_wav


def run(source_path: Path, enhanced_path: Path, output_path: Path,
        regions: list[tuple[float, float]] | None = None,
        preview: tuple[float, float] | None = None,
        mode: str = "cap") -> dict:
    source, source_rate = read_wav_selection(source_path, 0, None, max_seconds=None)
    enhanced, output_rate = read_wav_selection(enhanced_path, 0, None, max_seconds=None)
    if source_rate != output_rate or source.shape != enhanced.shape:
        raise ValueError("Source and processed WAV must match in rate, channels, and length")
    corrected, policy = limit_quiet_output(source, enhanced, source_rate, mode=mode)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.resolve() in (source_path.resolve(), enhanced_path.resolve()):
        raise ValueError("Trial output must not overwrite either input")
    write_pcm24_wav(output_path, corrected, source_rate)
    frame = max(1, round(source_rate * 0.02))
    bands = []
    for start in range(0, len(source), frame):
        stop = min(start + frame, len(source))
        src = source[start:stop].astype(np.float64)
        old = enhanced[start:stop].astype(np.float64)
        new = corrected[start:stop].astype(np.float64)
        bands.append({
            "source_rms": float(np.max(np.sqrt(np.mean(src * src, axis=0)))),
            "before_rms": float(np.sqrt(np.mean(old * old))),
            "after_rms": float(np.sqrt(np.mean(new * new))),
            "maximum_change": float(np.max(np.abs(old - new))),
        })
    active = [item for item in bands
              if item["source_rms"] >= policy["quiet_source_rms_threshold"]]
    quiet = [item for item in bands
             if item["source_rms"] < policy["quiet_source_rms_threshold"]]
    result = {
        "status": "trial_complete",
        "production_modified": False,
        "source": str(source_path),
        "enhanced": str(enhanced_path),
        "candidate": str(output_path),
        "seconds": len(source) / source_rate,
        "channels": source.shape[1],
        "policy": policy,
        "active_20ms_frames": len(active),
        "quiet_20ms_frames": len(quiet),
        "active_max_change": max((x["maximum_change"] for x in active), default=0.0),
        "quiet_max_rms_before": max((x["before_rms"] for x in quiet), default=0.0),
        "quiet_max_rms_after": max((x["after_rms"] for x in quiet), default=0.0),
    }
    result["regions"] = []
    for start_seconds, end_seconds in regions or []:
        start = round(start_seconds * source_rate)
        end = round(end_seconds * source_rate)
        if start < 0 or end > len(source) or start >= end:
            raise ValueError("Invalid analysis region")
        def rms(audio):
            values = audio[start:end].astype(np.float64)
            return float(np.sqrt(np.mean(values * values)))
        result["regions"].append({
            "seconds": [start_seconds, end_seconds],
            "source_rms": rms(source),
            "before_rms": rms(enhanced),
            "after_rms": rms(corrected),
            "after_peak": float(np.max(np.abs(corrected[start:end]))),
        })
    if preview is not None:
        start = round(preview[0] * source_rate)
        end = round((preview[0] + preview[1]) * source_rate)
        if start < 0 or end > len(source) or start >= end:
            raise ValueError("Invalid preview range")
        before_path = output_path.with_name(output_path.stem + "_before_preview.wav")
        after_path = output_path.with_name(output_path.stem + "_after_preview.wav")
        write_pcm24_wav(before_path, enhanced[start:end], source_rate)
        write_pcm24_wav(after_path, corrected[start:end], source_rate)
        result["preview"] = {"before": str(before_path), "after": str(after_path),
                             "seconds": [preview[0], preview[0] + preview[1]]}
    output_path.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--enhanced", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--region", nargs=2, type=float, action="append",
                        metavar=("START", "END"), default=[])
    parser.add_argument("--preview", nargs=2, type=float, metavar=("START", "DURATION"))
    parser.add_argument("--mode", choices=("cap", "source_blend"), default="cap")
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.enhanced, args.output, args.region,
                         tuple(args.preview) if args.preview else None,
                         args.mode), indent=2))


if __name__ == "__main__":
    main()
