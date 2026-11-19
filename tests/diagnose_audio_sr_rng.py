"""Compare bounded Linux DML random draws with a saved Windows DDIM fixture."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "effects/audio_sr"))
from linux_dml_backend import windows_conditioner_rng, ddim_schedule


def diagnose(stage_dir: Path, seed: int) -> dict:
    with np.load(stage_dir / "conditioner_fixture.npz", allow_pickle=False) as packed:
        expected_conditioner_noise = packed["noise"].copy()
    with np.load(stage_dir / "ddim_fixture.npz", allow_pickle=False) as packed:
        expected = {key: packed[key].copy() for key in
                    ("start", "noises", "times", "alpha_t", "alpha_prev", "sigmas")}
    shape = expected["start"].shape
    noise, state = windows_conditioner_rng(seed, shape)
    generator = torch.Generator(device="cpu")
    generator.set_state(torch.from_numpy(state.copy()))
    actual = {
        "conditioner_noise": noise,
        "start": torch.randn(shape, generator=generator, dtype=torch.float32).numpy(),
        "noises": np.stack([torch.randn(shape, generator=generator,
                                         dtype=torch.float32).numpy()
                            for _ in range(len(expected["noises"]))]),
    }
    times, at, previous, sigmas = ddim_schedule(len(expected["noises"]))
    actual.update(times=times.numpy(), alpha_t=at.numpy(),
                  alpha_prev=previous.numpy(), sigmas=sigmas.numpy())
    expected["conditioner_noise"] = expected_conditioner_noise
    result = {}
    for name, value in actual.items():
        reference = expected[name]
        same_shape = reference.shape == value.shape
        difference = (float(np.max(np.abs(reference.astype(np.float64) -
                                            value.astype(np.float64))))
                      if same_shape else None)
        tolerance = 1e-6 if name in ("start", "noises") else 0.0
        result[name] = {"exact": bool(np.array_equal(reference, value)),
                        "within_tolerance": bool(same_shape and
                                                 difference <= tolerance),
                        "max_abs_difference": difference,
                        "tolerance": tolerance}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows-work", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    matches = sorted(args.windows_work.glob(
        "stage-reuse-*/channel_00_chunk_00000/ddim_fixture.npz"))
    if len(matches) != 1:
        raise ValueError(f"Expected one saved first-window DDIM fixture, found {len(matches)}")
    result = diagnose(matches[0].parent, args.seed)
    print(json.dumps(result, indent=2), flush=True)
    if not all(row["within_tolerance"] for row in result.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
