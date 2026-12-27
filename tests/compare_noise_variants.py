"""Validate matched denoiser WAVs and prepare equal-RMS listening copies."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "effects" / "noise_suppression"))
from deepfilternet3_worker import write_float32_wav
from denseunet_noise_probe import read_wav_selection


def describe(audio, source):
    return {
        "peak": float(np.max(np.abs(audio))),
        "rms": float(np.sqrt(np.mean(np.square(audio.astype(np.float64))))),
        "rmse_from_source": float(np.sqrt(np.mean(np.square(
            (audio - source).astype(np.float64))))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--source", default="source.wav")
    parser.add_argument("--outputs", nargs="+", required=True)
    args = parser.parse_args()

    source, rate = read_wav_selection(args.folder / args.source, 0, None,
                                      max_seconds=None)
    if not np.isfinite(source).all():
        raise ValueError("Source contains non-finite samples")
    source_metrics = describe(source, source)
    report = {"source": {"file": args.source, "frames": len(source),
                         "channels": source.shape[1], "rate": rate,
                         **source_metrics}, "outputs": {}}
    for name in args.outputs:
        audio, output_rate = read_wav_selection(args.folder / name, 0, None,
                                                max_seconds=None)
        if output_rate != rate or audio.shape != source.shape:
            raise ValueError(f"Mismatched sample rate or shape: {name}")
        if not np.isfinite(audio).all():
            raise ValueError(f"Non-finite output: {name}")
        raw_metrics = describe(audio, source)
        if raw_metrics["rms"] == 0:
            raise ValueError(f"Silent output: {name}")
        factor = source_metrics["rms"] / raw_metrics["rms"]
        matched = audio * factor
        if not np.isfinite(matched).all() or np.max(np.abs(matched)) >= 1:
            raise ValueError(f"Level matching would clip: {name}")
        target = Path(name).stem + "_level_matched.wav"
        target_path = args.folder / target
        if target_path.exists():
            prior, prior_rate = read_wav_selection(target_path, 0, None,
                                                    max_seconds=None)
            if prior_rate != rate or prior.shape != matched.shape or not np.allclose(
                    prior, matched, rtol=0, atol=1e-7):
                raise ValueError(f"Existing level-matched copy differs: {target}")
        else:
            write_float32_wav(target_path, matched, rate)
        report["outputs"][name] = {
            "raw": raw_metrics,
            "level_matched_file": target,
            "level_match_gain": factor,
            "level_matched": describe(matched, source),
        }
    (args.folder / "comparison.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
