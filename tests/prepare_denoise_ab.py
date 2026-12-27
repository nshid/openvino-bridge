"""Summarize matched denoiser clips and make one level-matched listening copy."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "effects" / "noise_suppression"))
from deepfilternet3_worker import write_float32_wav
from denseunet_noise_probe import read_wav_selection


def metrics(audio, source):
    return {
        "peak": float(np.max(np.abs(audio))),
        "rms": float(np.sqrt(np.mean(np.square(audio.astype(np.float64))))),
        "rmse_from_source": float(np.sqrt(np.mean(np.square((audio - source).astype(np.float64))))),
    }


def main():
    folder = Path(__file__).resolve().parents[1] / "trial-output" / "denoise-model-ab"
    source, rate = read_wav_selection(folder / "source_5s.wav", 0, None, max_seconds=None)
    report = {"source": {"path": "source_5s.wav", **metrics(source, source)}, "outputs": {}}
    for name in ("df3_5s.wav", "df2_corrected_5s.wav", "denseunet_aligned_5s.wav"):
        audio, output_rate = read_wav_selection(folder / name, 0, None, max_seconds=None)
        if output_rate != rate or audio.shape != source.shape or not np.isfinite(audio).all():
            raise ValueError(f"Unmatched or non-finite A/B clip: {name}")
        report["outputs"][name] = metrics(audio, source)
        if name == "df2_corrected_5s.wav":
            factor = report["source"]["rms"] / report["outputs"][name]["rms"]
            matched = audio * factor
            if np.max(np.abs(matched)) >= 1:
                raise ValueError("Level match would clip")
            target = folder / "df2_corrected_level_matched_5s.wav"
            if not target.exists():
                write_float32_wav(target, matched, rate)
            report["outputs"][target.name] = {"gain": factor, **metrics(matched, source)}
    (folder / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
