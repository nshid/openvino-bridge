"""Run the isolated FP32 listening and explicit-noise GPU conditioner gates."""

from __future__ import annotations
import experiment_paths

import argparse
import json
from pathlib import Path
import sys

from audio_sr_ddim_trajectory_trial import _supervise, TILE_STARTS, VOCODER_INPUT_FRAMES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--fp32-model-dir", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--gpu-python", type=Path, required=True)
    parser.add_argument("--vocoder-python", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    parser.add_argument("--confirm-job-stopped", action="store_true")
    args = parser.parse_args()
    if not args.confirm_gpu_risk or not args.confirm_job_stopped:
        parser.error("Stop Audacity jobs and explicitly confirm GPU risk before running")
    source = Path(__file__).parent
    for required in (args.gpu_python, args.vocoder_python, args.checkpoint,
                     args.fp32_model_dir / "ddpm.onnx", args.reference_dir / "report.json",
                     args.models / "audiosr_decoder.xml"):
        if not required.is_file():
            raise FileNotFoundError(required)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    precision_dir = args.work_dir / "precision"
    conditioner_dir = args.work_dir / "conditioner"
    precision_dir.mkdir(exist_ok=True)
    conditioner_dir.mkdir(exist_ok=True)
    trajectory = source / "audio_sr_ddim_trajectory_trial.py"
    controlled = source / "audio_sr_controlled_precision_trial.py"
    conditioner = source / "audio_sr_gpu_conditioner_trial.py"
    vocoder = source / "audio_sr_hybrid_vocoder_probe.py"
    fixture_args = ["--reference-dir", str(args.reference_dir), "--output-dir", str(precision_dir)]
    conditioner_args = ["--fixture-dir", str(args.reference_dir),
                        "--model-dir", str(args.fp32_model_dir),
                        "--output-dir", str(conditioner_dir)]

    def phase(name: str, command: list[str], timeout: float, floor: float = 3.5) -> None:
        print(f"suite=phase-start name={name}", flush=True)
        _supervise(command, args.work_dir / f"{name}.log", timeout, floor)

    phase("precision-setup", [sys.executable, str(controlled), "--stage", "setup", *fixture_args], 180)
    phase("fp32-trajectory", [str(args.gpu_python), str(trajectory), "--stage", "gpu",
                              "--work-dir", str(precision_dir), "--model-dir", str(args.fp32_model_dir),
                              "--precision", "fp32", "--confirm-gpu-risk"], 1800)
    phase("fp32-decode", [sys.executable, str(trajectory), "--stage", "decode",
                          "--work-dir", str(precision_dir), "--models", str(args.models)], 900)
    tile_dir = precision_dir / "gpu" / "tiles"
    if not all((tile_dir / f"vocoder_tile_{start // 128:03d}.npz").is_file() for start in TILE_STARTS):
        phase("fp32-vocoder", [str(args.vocoder_python), str(vocoder),
                               "--checkpoint", str(args.checkpoint),
                               "--work-dir", str(precision_dir / "gpu" / "vocoder_input"),
                               "--backend", "cpu", "--frames", str(VOCODER_INPUT_FRAMES), "--tile-count", "128",
                               "--tile-starts", *(str(start) for start in TILE_STARTS),
                               "--tile-context", "64", "--tile-output-dir", str(tile_dir),
                               "--threads", "1", "--timeout-seconds", "1800",
                               "--min-free-gib", "4", "--min-running-free-gib", "1.5"], 1860, 3.0)
    phase("fp32-audio", [sys.executable, str(trajectory), "--stage", "audio",
                         "--work-dir", str(precision_dir)], 300)
    phase("precision-compare", [sys.executable, str(controlled), "--stage", "compare", *fixture_args], 180)
    phase("conditioner-prepare", [str(args.gpu_python), str(conditioner), "--stage", "prepare",
                                  *conditioner_args], 900)
    phase("conditioner-cpu", [str(args.gpu_python), str(conditioner), "--stage", "cpu",
                              *conditioner_args], 900)
    phase("conditioner-gpu", [str(args.gpu_python), str(conditioner), "--stage", "gpu",
                              *conditioner_args, "--confirm-gpu-risk"], 900)
    phase("conditioner-compare", [str(args.gpu_python), str(conditioner), "--stage", "compare",
                                  *conditioner_args], 180)
    report = {"status": "passed", "production_modified": False,
              "precision_report": str(precision_dir / "controlled_precision_report.json"),
              "conditioner_report": str(conditioner_dir / "conditioner_comparison.json")}
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
