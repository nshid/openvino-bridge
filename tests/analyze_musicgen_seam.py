"""Measure a MusicGen boundary and its decoded context without model inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from effects.music_generation.musicgen_seams import read_float_wav


RATE = 32000


def stats(previous: np.ndarray, continuation: np.ndarray,
          context_seconds: int) -> dict:
    if previous.shape[0] != continuation.shape[0]:
        raise ValueError("Channel counts differ")
    n = context_seconds * RATE
    if previous.shape[1] < n or continuation.shape[1] < n + 1:
        raise ValueError("Not enough samples for the requested overlap")
    left = previous[:, -n:].astype(np.float64)
    right = continuation[:, :n].astype(np.float64)
    joined_head = continuation[:, n].astype(np.float64)
    result = {"channels": int(previous.shape[0]), "context_seconds": context_seconds,
              "per_channel": []}
    for channel in range(previous.shape[0]):
        a, b = left[channel], right[channel]
        tail = a[-RATE // 10:]
        prefix = b[-RATE // 10:]
        nearby_differences = np.concatenate((np.abs(np.diff(tail)),
                                             np.abs(np.diff(continuation[channel, n:n + RATE // 10]))))
        boundary_jump = abs(joined_head[channel] - a[-1])
        result["per_channel"].append({
            "sample_jump": float(joined_head[channel] - a[-1]),
            "continuation_internal_jump": float(joined_head[channel] - b[-1]),
            "nearby_abs_derivative_p50": float(np.percentile(nearby_differences, 50)),
            "nearby_abs_derivative_p95": float(np.percentile(nearby_differences, 95)),
            "boundary_jump_percentile": float(100 * np.mean(nearby_differences <= boundary_jump)),
            "preceding_derivative": float(a[-1] - a[-2]),
            "following_derivative": float(continuation[channel, n + 1]
                                          - continuation[channel, n]),
            "decoded_context_rmse_5s": float(np.sqrt(np.mean((a - b) ** 2))),
            "decoded_context_rmse_last_100ms": float(np.sqrt(np.mean((tail - prefix) ** 2))),
            "decoded_context_corr_last_100ms": float(np.corrcoef(tail, prefix)[0, 1]),
            "previous_tail_rms_100ms": float(np.sqrt(np.mean(tail ** 2))),
            "continuation_prefix_rms_100ms": float(np.sqrt(np.mean(prefix ** 2))),
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("continuation", type=Path)
    parser.add_argument("--context-seconds", type=int, default=5)
    parser.add_argument("--previous-codes", type=Path)
    parser.add_argument("--continuation-codes", type=Path)
    args = parser.parse_args()
    report = stats(read_float_wav(args.previous), read_float_wav(args.continuation),
                   args.context_seconds)
    if args.previous_codes and args.continuation_codes:
        with np.load(args.previous_codes) as saved:
            old_codes = saved["audio_ids"]
        with np.load(args.continuation_codes) as saved:
            new_codes = saved["audio_ids"]
        n = args.context_seconds * 50
        if old_codes.shape[:3] != new_codes.shape[:3] or new_codes.shape[-1] < n:
            raise ValueError("Saved codebook shapes do not match")
        report["codebook_context_match_fraction"] = float(np.mean(
            old_codes[..., -n:] == new_codes[..., :n]))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
