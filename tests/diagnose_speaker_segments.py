"""Inspect per-segment speaker embedding similarity for a saved Whisper job."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

from effects.transcription.speaker_matcher import _embed, match_turns
from types import SimpleNamespace


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--assign", action="store_true")
    parser.add_argument("--assign-only", action="store_true")
    parser.add_argument("--expected-ids", help="Comma-separated reviewed speaker IDs")
    args = parser.parse_args()
    if args.expected_ids and not (args.assign or args.assign_only):
        parser.error("--expected-ids requires --assign or --assign-only")
    def report_assignment(assigned):
        print("assigned:", assigned)
        if args.expected_ids:
            expected = [int(value) for value in args.expected_ids.split(",")]
            if assigned != expected:
                raise SystemExit(f"Speaker assignments differ from reviewed labels: {expected}")
            print("reviewed-speaker-assignment: PASS")
    segments = json.loads((args.job / "transcript.json").read_text(encoding="utf-8"))["segments"]
    audio, rate = sf.read(args.job / "input.wav", dtype="float32", always_2d=True)
    mono = np.mean(audio, axis=1, dtype=np.float32)
    if rate != 16000:
        divisor = math.gcd(rate, 16000)
        mono = resample_poly(mono, 16000 // divisor, rate // divisor).astype(np.float32)
    if args.assign_only:
        timed = [SimpleNamespace(t0=round(item["start"] * 100),
                                 t1=round(item["end"] * 100)) for item in segments]
        assigned = match_turns(timed, [False] * len(timed), mono, args.model)
        report_assignment(assigned)
        return
    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(args.model), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    embeddings = []
    for index, segment in enumerate(segments):
        left = int(round(segment["start"] * 16000))
        right = int(round(segment["end"] * 16000))
        samples = mono[left:right]
        embeddings.append(_embed(session, samples))
        rms = float(np.sqrt(np.mean(samples * samples)))
        print(index, round(segment["start"], 2), round(segment["end"], 2),
              round(rms, 4), segment["text"][:65], flush=True)
    matrix = np.stack(embeddings) @ np.stack(embeddings).T
    print("cosine similarity:")
    np.set_printoptions(precision=2, suppress=True, linewidth=180)
    print(matrix)
    if args.assign:
        timed = [SimpleNamespace(t0=round(item["start"] * 100),
                                 t1=round(item["end"] * 100)) for item in segments]
        assigned = match_turns(timed, [False] * len(timed), mono, args.model)
        report_assignment(assigned)


if __name__ == "__main__":
    main()
