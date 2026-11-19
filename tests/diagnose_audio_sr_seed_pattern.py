"""Identify saved Windows DDIM draw offsets and conditioner noise seeds."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows-work", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    folders = sorted(args.windows_work.glob("stage-reuse-*/channel_*_chunk_*"))
    folders = [path for path in folders if (path / "ddim_fixture.npz").is_file()]
    if not folders:
        raise FileNotFoundError("No saved DDIM fixtures")
    windows = []
    selected = []
    for channel in ("channel_00", "channel_01"):
        selected.extend([folder for folder in folders if folder.name.startswith(channel)][:4])
    for folder in selected:
        with np.load(folder / "ddim_fixture.npz", allow_pickle=False) as packed:
            start = packed["start"].copy()
            steps = len(packed["noises"])
        with np.load(folder / "conditioner_fixture.npz", allow_pickle=False) as packed:
            noise = packed["noise"].copy()
        windows.append((folder.name, start, noise))
    shape = windows[0][1].shape
    if any(start.shape != shape for _, start, _ in windows):
        raise ValueError("Mixed saved window shapes")
    found = {name: [] for name, _, _ in windows}
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    for draw in range(steps + 3):
        value = torch.randn(shape, generator=generator, dtype=torch.float32).numpy()
        for name, start, _ in windows:
            if np.max(np.abs(value.reshape(-1)[:32] - start.reshape(-1)[:32])) < 1e-6:
                found[name].append({"seed": args.seed, "draw": draw})
    for seed in range(max(0, args.seed - 2), args.seed + 100):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        torch.randn(shape, generator=generator, dtype=torch.float32)
        value = torch.randn(shape, generator=generator, dtype=torch.float32).numpy()
        candidate_noise = np.random.default_rng(seed).standard_normal(
            shape).astype(np.float32)
        for name, start, noise in windows:
            if np.max(np.abs(value.reshape(-1)[:32] - start.reshape(-1)[:32])) < 1e-6:
                found[name].append({"seed": seed, "draw": 1})
            if np.array_equal(noise, candidate_noise):
                found[name].append({"conditioner_seed": seed})
    print(json.dumps(found, indent=2), flush=True)


if __name__ == "__main__":
    main()
