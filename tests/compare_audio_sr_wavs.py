"""Report sample parity and levels for two saved AudioSR WAVs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def read(path: Path) -> tuple[np.ndarray, int]:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    return audio, rate


def levels(audio: np.ndarray) -> dict:
    return {"rms": float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))),
            "peak": float(np.max(np.abs(audio))), "samples": len(audio),
            "channels": audio.shape[1]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--prefix-to-candidate", action="store_true",
                        help="Compare equal-length prefixes against a short trial")
    args = parser.parse_args()
    source, source_rate = read(args.source)
    reference, reference_rate = read(args.reference)
    candidate, candidate_rate = read(args.candidate)
    if args.prefix_to_candidate:
        if len(source) < len(candidate) or len(reference) < len(candidate):
            parser.error("Source and reference must cover the candidate duration")
        source = source[:len(candidate)]
        reference = reference[:len(candidate)]
    report = {"source": levels(source) | {"rate": source_rate},
              "reference": levels(reference) | {"rate": reference_rate},
              "candidate": levels(candidate) | {"rate": candidate_rate}}
    if source_rate != candidate_rate or source.shape != candidate.shape:
        parser.error("Source and candidate must have matching rate, samples, and channels")
    report["level_ratios"] = {
        "candidate_to_source_rms": report["candidate"]["rms"] / max(report["source"]["rms"], 1e-12),
        "candidate_to_reference_rms": report["candidate"]["rms"] / max(report["reference"]["rms"], 1e-12),
        "candidate_to_source_peak": report["candidate"]["peak"] / max(report["source"]["peak"], 1e-12),
        "candidate_to_reference_peak": report["candidate"]["peak"] / max(report["reference"]["peak"], 1e-12),
    }
    if reference_rate == candidate_rate and reference.shape == candidate.shape:
        difference = reference.astype(np.float64) - candidate.astype(np.float64)
        rmse = float(np.sqrt(np.mean(difference ** 2)))
        reference_rms = report["reference"]["rms"]
        report["comparison"] = {
            "rmse": rmse, "relative_rmse": rmse / max(reference_rms, 1e-12),
            "max_abs_difference": float(np.max(np.abs(difference))),
            "exact": bool(np.array_equal(reference, candidate)),
        }
    else:
        report["comparison"] = {"status": "shape_or_rate_mismatch"}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
