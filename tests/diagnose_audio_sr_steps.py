"""Compare every saved Windows and Linux DDIM step for a selected window."""

import argparse
import json
from pathlib import Path

import numpy as np


def relative_rmse(reference: np.ndarray, actual: np.ndarray) -> float:
    difference = reference.astype(np.float64) - actual.astype(np.float64)
    return float(np.sqrt(np.mean(difference ** 2)) /
                 max(np.sqrt(np.mean(reference.astype(np.float64) ** 2)), 1e-12))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows-work", type=Path, required=True)
    parser.add_argument("--linux-work", type=Path, required=True)
    parser.add_argument("--channel", type=int, required=True)
    parser.add_argument("--window", type=int, required=True)
    parser.add_argument("--steps", type=int, nargs="*")
    args = parser.parse_args()
    matches = sorted(args.windows_work.glob(
        f"stage-reuse-*/channel_{args.channel:02d}_chunk_{args.window:05d}"))
    if len(matches) != 1:
        raise ValueError(f"Expected one Windows stage folder, got {len(matches)}")
    linux = args.linux_work / f"channel_{args.channel:02d}_window_{args.window:05d}"
    rows = []
    for windows_step in sorted((matches[0] / "steps").glob("step_*.npy")):
        step = int(windows_step.stem.split("_")[-1])
        if args.steps and step not in args.steps:
            continue
        linux_step = linux / f"ddim_step_{step:03d}.npz"
        if not linux_step.is_file():
            continue
        reference = np.load(windows_step, allow_pickle=False)
        with np.load(linux_step, allow_pickle=False) as packed:
            actual = packed["sample"]
        rows.append({"step": step, "relative_rmse": relative_rmse(reference, actual),
                     "windows_rms": float(np.sqrt(np.mean(reference.astype(np.float64) ** 2))),
                     "linux_rms": float(np.sqrt(np.mean(actual.astype(np.float64) ** 2))),
                     "windows_finite": bool(np.isfinite(reference).all())})
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
