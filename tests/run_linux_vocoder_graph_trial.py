"""Test a 5.12-second DirectML vocoder dependency graph from saved mel.

This isolated trial does not change the installed Audacity extension or rerun
conditioning, DDIM, or VAE. Each arm writes to a fresh checkpoint directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "effects/audio_sr"))
import linux_dml_backend as backend


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--saved-window", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tiles-per-worker", type=int, choices=(0, 1, 2, 3), default=2,
                        help="0 keeps one model resident for all four tiles")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Use a fresh output directory")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    checkpoint = Path(config["super_resolution"]["pytorch_checkpoint"])
    if not checkpoint.is_file():
        parser.error("The configured Basic checkpoint is missing")
    with np.load(args.saved_window / "decoded.npz", allow_pickle=False) as packed:
        decoded = packed["decoded"][:, :512, :].copy()
    if decoded.shape != (1, 512, 256) or not np.isfinite(decoded).all():
        parser.error("The saved mel must contain at least 512 finite frames")
    reference = None
    reference_path = args.saved_window / "vocoder.npz"
    if reference_path.is_file():
        with np.load(reference_path, allow_pickle=False) as packed:
            reference = packed["waveform"][:, :, :512 * 480].copy()
        if reference.shape != (1, 1, 512 * 480) or not np.isfinite(reference).all():
            parser.error("The saved vocoder reference has invalid shape or values")

    args.output_dir.mkdir(parents=True)
    folder = args.output_dir / "channel_00_window_00000"
    folder.mkdir()
    backend.atomic_npz(folder / "decoded.npz", decoded=decoded)
    settings = SimpleNamespace(checkpoint=checkpoint, steps=100, guidance=3.5,
                               seed=42, threads=2, windows_per_channel=1,
                               precision="fp32", window_seconds="5.12",
                               min_running_free_gib=2.5, require_gpu_vocoder=True,
                               vocoder_tiles_per_worker=args.tiles_per_worker)
    started = time.monotonic()
    backend._run_stage(settings, "vocoder", [(0, 0)], args.output_dir, 0, 1)
    with np.load(folder / "vocoder.npz", allow_pickle=False) as packed:
        result = packed["waveform"].copy()
    if result.shape != (1, 1, 512 * 480) or not np.isfinite(result).all():
        raise ValueError("Invalid bounded vocoder result")
    report = {"status": "completed", "tile_frames": 128,
              "tiles_per_worker": args.tiles_per_worker,
              "elapsed_seconds": round(time.monotonic() - started, 2),
              "peak": float(np.max(np.abs(result))),
              "rms": float(np.sqrt(np.mean(result.astype(np.float64) ** 2)))}
    if reference is not None:
        difference = result.astype(np.float64) - reference
        report["saved_reference"] = {
            "relative_rmse": float(np.sqrt(np.mean(difference ** 2)) /
                                   max(np.sqrt(np.mean(reference.astype(np.float64) ** 2)), 1e-12)),
            "max_abs_difference": float(np.max(np.abs(difference)))}
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n",
                                                  encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
