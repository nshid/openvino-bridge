"""Find zero or discontinuous DDIM checkpoints in a saved Windows AudioSR job."""

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--first-windows", type=int, default=2)
    args = parser.parse_args()
    rows = []
    for channel in range(2):
        for index in range(args.first_windows):
            matches = list(args.work.glob(
                f"stage-reuse-*/channel_{channel:02d}_chunk_{index:05d}"))
            if len(matches) != 1:
                continue
            prior = None
            for path in sorted((matches[0] / "steps").glob("step_*.npy")):
                data = np.load(path, allow_pickle=False)
                rms = float(np.sqrt(np.mean(data.astype(np.float64) ** 2)))
                step = int(path.stem.split("_")[-1])
                if rms < 1e-8 or (prior and (rms / prior < .1 or rms / prior > 10)):
                    rows.append({"channel": channel, "window": index, "step": step,
                                 "rms": rms, "previous_rms": prior,
                                 "timestamp": path.stat().st_mtime})
                prior = rms
    print(json.dumps({"anomalies": rows}, indent=2))


if __name__ == "__main__":
    main()
