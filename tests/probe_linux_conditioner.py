"""Compare one Linux DirectML conditioner call with a saved Windows window."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "effects/audio_sr"))
from linux_dml_backend import condition_group


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows-work", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    run = json.loads((args.windows_work / "run.json").read_text(encoding="utf-8"))
    if run["chunk_samples"] != 245_760 or run["seed"] != 42:
        raise ValueError("Expected a saved 5.12-second, seed-42 Windows job")
    matches = sorted(args.windows_work.glob(
        "stage-reuse-*/channel_00_chunk_00000/condition.npy"))
    if len(matches) != 1:
        raise ValueError(f"Expected one saved conditioner output, found {len(matches)}")
    prepared = args.windows_work / "channel_00.chunk_00000.hybrid-vocoder/prepared.npz"
    with np.load(prepared, allow_pickle=False) as packed:
        mel = packed["lowpass_mel"].copy()
    if mel.shape != (512, 256) or mel.dtype != np.float32:
        raise ValueError("Saved Windows mel has unexpected geometry")
    config = json.loads((Path.home() / ".local/share/Audacity/Audacity4/extensions/"
                         "openvino-bridge/bridge_config.json").read_text(encoding="utf-8"))
    checkpoint = Path(config["super_resolution"]["pytorch_checkpoint"])
    if checkpoint.stat().st_size != run.get("vocoder_checkpoint_size"):
        raise ValueError("Linux checkpoint size differs from saved Windows job")
    folder = args.output_dir / "channel_00_window_00000"
    folder.mkdir(parents=True)
    with (folder / "prepared.npz").open("wb") as stream:
        np.savez_compressed(stream, lowpass_mel=mel)
    worker_args = SimpleNamespace(checkpoint=checkpoint, seed=42,
                                  window_seconds="5.12", indices=[0],
                                  channel=0, work_dir=args.output_dir,
                                  min_running_free_gib=2.5)
    condition_group(worker_args)
    with np.load(folder / "condition.npz", allow_pickle=False) as packed:
        linux = packed["cond"].copy()
    windows = np.load(matches[0], allow_pickle=False)
    if linux.shape != windows.shape or not np.isfinite(linux).all():
        raise ValueError("Conditioner output geometry or values invalid")
    difference = windows.astype(np.float64) - linux.astype(np.float64)
    rmse = float(np.sqrt(np.mean(difference ** 2)))
    scale = float(np.sqrt(np.mean(windows.astype(np.float64) ** 2)))
    report = {"status": "measured", "rmse": rmse,
              "relative_rmse": rmse / max(scale, 1e-12),
              "max_abs_difference": float(np.max(np.abs(difference))),
              "output_dir": str(args.output_dir)}
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n",
                                                   encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
