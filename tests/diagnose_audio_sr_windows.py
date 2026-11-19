"""Locate the first cross-platform difference for each saved AudioSR window."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def rel(reference, actual):
    difference = reference.astype(np.float64) - actual.astype(np.float64)
    return float(np.sqrt(np.mean(difference ** 2)) /
                 max(np.sqrt(np.mean(reference.astype(np.float64) ** 2)), 1e-12))


def diagnose(windows_work: Path, linux_work: Path):
    windows_run = json.loads((windows_work / "run.json").read_text(encoding="utf-8"))
    linux_run = json.loads((linux_work / "run.json").read_text(encoding="utf-8"))
    if windows_run["steps"] != linux_run["steps"] or windows_run["seed"] != linux_run["seed"]:
        raise ValueError("Settings differ")
    rows = []
    for channel in range(linux_run["channels"]):
        for index in range(linux_run["window_count"]):
            matches = sorted(windows_work.glob(
                f"stage-reuse-*/channel_{channel:02d}_chunk_{index:05d}"))
            if len(matches) != 1:
                raise ValueError(f"Expected one saved Windows window, got {len(matches)}")
            stage = matches[0]
            linux = linux_work / f"channel_{channel:02d}_window_{index:05d}"
            with np.load(stage / "ddim_fixture.npz", allow_pickle=False) as packed:
                cond, start, step_noise = (packed["cond"].copy(), packed["start"].copy(),
                                           packed["noises"][0].copy())
            with np.load(linux / "condition.npz", allow_pickle=False) as packed:
                linux_cond, state = packed["cond"].copy(), packed["rng_state"].copy()
            gen = torch.Generator(device="cpu")
            gen.set_state(torch.from_numpy(state))
            linux_start = torch.randn(start.shape, generator=gen,
                                      dtype=torch.float32).numpy()
            linux_noise = torch.randn(start.shape, generator=gen,
                                      dtype=torch.float32).numpy()
            win_step1 = np.load(stage / "steps/step_001.npy", allow_pickle=False)
            with np.load(linux / "ddim_step_001.npz", allow_pickle=False) as packed:
                linux_step1 = packed["sample"].copy()
            rows.append({"channel": channel, "window": index,
                         "condition_relative_rmse": rel(cond, linux_cond),
                         "start_relative_rmse": rel(start, linux_start),
                         "noise1_relative_rmse": rel(step_noise, linux_noise),
                         "step1_relative_rmse": rel(win_step1, linux_step1)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows-work", type=Path, required=True)
    parser.add_argument("--linux-work", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.windows_work, args.linux_work), indent=2), flush=True)


if __name__ == "__main__":
    main()
