"""Compare isolated bounded DirectML stereo runs with and without model reuse."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import soundfile as sf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--resume", action="store_true",
                        help="Keep completed arms and resume only missing bounded checkpoints")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    project = Path(__file__).resolve().parents[1]
    config = json.loads(args.config.read_text(encoding="utf-8"))["super_resolution"]
    checkpoint = Path(config["pytorch_checkpoint"])
    results = {}
    timing_path = args.output_dir / "arm-timings.json"
    validity_path = args.output_dir / "arm-timing-validity.json"
    recorded = (json.loads(timing_path.read_text(encoding="utf-8"))
                if args.resume and timing_path.is_file() else {})
    timing_valid = (json.loads(validity_path.read_text(encoding="utf-8"))
                    if args.resume and validity_path.is_file() else {})
    for name, grouped in (("grouped", True), ("baseline", False)):
        output = args.output_dir / f"{name}.wav"
        log = args.output_dir / f"{name}.log"
        command = [sys.executable,
                   str(project / "effects/audio_sr/linux_dml_backend.py"),
                   str(args.input), str(output), "--device", "DML",
                   "--checkpoint", str(checkpoint), "--model-variant", "basic",
                   "--window-seconds", "5.12", "--steps", str(args.steps),
                   "--guidance", "3.5", "--seed", "42", "--precision", "fp32",
                   "--conditioning-resampler", "exact-rate-soxr",
                   "--output-rms", "intel-per-channel", "--require-gpu-vocoder"]
        if grouped:
            command.append("--cross-channel-group")
        if output.is_file() and args.resume:
            print(f"trial=arm-resumed name={name} output={output}", flush=True)
        else:
            resumed_from_checkpoint = (args.resume and
                (output.with_name(output.name + ".audiosr-work") / "run.json").is_file())
            if resumed_from_checkpoint:
                command.append("--resume")
            print(f"trial=arm-start name={name} steps={args.steps}", flush=True)
            started = time.monotonic()
            with log.open("a" if args.resume else "w", encoding="utf-8") as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                        timeout=1800, check=False)
            elapsed = time.monotonic() - started
            print(f"trial=arm-complete name={name} seconds={elapsed:.1f} code={result.returncode}",
                  flush=True)
            if result.returncode:
                raise RuntimeError(f"{name} failed; inspect {log}")
            recorded[name] = round(elapsed, 3)
            timing_valid[name] = not resumed_from_checkpoint
            timing_path.write_text(json.dumps(recorded, indent=2) + "\n",
                                   encoding="utf-8")
            validity_path.write_text(json.dumps(timing_valid, indent=2) + "\n",
                                     encoding="utf-8")
        audio, rate = sf.read(output, dtype="float32", always_2d=True)
        results[name] = {"wall_seconds": recorded.get(name),
                         "full_run_timing": name in recorded and timing_valid.get(name, True),
                         "output": str(output),
                         "log": str(log), "rate": rate, "shape": list(audio.shape)}
    grouped, rate_a = sf.read(args.output_dir / "grouped.wav", dtype="float32",
                                 always_2d=True)
    baseline, rate_b = sf.read(args.output_dir / "baseline.wav", dtype="float32",
                                  always_2d=True)
    if rate_a != rate_b or grouped.shape != baseline.shape:
        raise ValueError("Trial outputs have different geometry")
    diff = grouped.astype(np.float64) - baseline.astype(np.float64)
    rms_diff = np.sqrt(np.mean(diff * diff))
    rms_ref = np.sqrt(np.mean(baseline.astype(np.float64) ** 2))
    comparable_timing = (all(name in recorded and timing_valid.get(name, True)
                             for name in ("baseline", "grouped")))
    speedup = (round(recorded["baseline"] / recorded["grouped"], 3)
               if comparable_timing else None)
    report = {"status": "measured" if comparable_timing else "audio_compared", "steps": args.steps,
              "speedup": speedup,
              "timing_note": ("Both arms completed without checkpoint resume" if comparable_timing
                              else "A resumed or missing arm prevents a full-run speed comparison"),
              "relative_rmse": float(rms_diff / max(rms_ref, 1e-12)),
              "max_abs_difference": float(np.max(np.abs(diff))),
              "arms": results}
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n",
                                                  encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
