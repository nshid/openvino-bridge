"""Run a short OpenVINO CPU AudioSR Basic job without changing the installed effect."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-python", type=Path, required=True)
    parser.add_argument("--duration-seconds", type=float, default=1.0)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    args = parser.parse_args()
    if args.duration_seconds <= 0 or args.timeout_seconds < 60:
        parser.error("Duration and timeout must be positive")
    if args.output.exists():
        parser.error("Use a fresh output path")

    import numpy as np
    import soundfile as sf

    config = json.loads(args.config.read_text(encoding="utf-8"))
    sr = config["super_resolution"]
    if not args.cpu_python.is_file():
        parser.error("CPU Python executable does not exist")
    sr.update(backend="openvino", device="CPU", require_gpu=False,
              openvino_python=str(args.cpu_python),
              steps=2, guidance=2.6, seed=42,
              window_seconds="10.24", vocoder_backend="openvino")
    for key in ("ddpm_directml_experimental", "conditioner_directml_experimental",
                "gpu_vae_experimental", "vocoder_directml_primary",
                "vocoder_parallel_directml", "gpu_overlap_experimental",
                "short_tail_256_experimental", "gpu_stage_reuse_experimental",
                "grouped_gpu_tail_experimental"):
        sr[key] = False
    audio, rate = sf.read(args.source, dtype="float32", always_2d=True)
    count = min(len(audio), round(args.duration_seconds * rate))
    if count < 1 or not np.isfinite(audio[:count]).all():
        parser.error("Source excerpt is empty or nonfinite")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="audiosr-cpu-smoke-",
                                     dir=args.output.parent) as temporary:
        folder = Path(temporary)
        config_path = folder / "config.json"
        input_path = folder / "input.wav"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        sf.write(input_path, audio[:count], rate, subtype="FLOAT")
        command = [sys.executable, str(ROOT / "ov_bridge.py"),
                   "--config", str(config_path), "super-resolve",
                   "--input", str(input_path), "--output", str(args.output),
                   "--model", "basic", "--steps", "2", "--guidance", "2.6",
                   "--seed", "42", "--threads", "2",
                   "--overall-timeout-seconds", str(args.timeout_seconds)]
        print("cpu_smoke=start source_seconds=" + str(count / rate), flush=True)
        subprocess.run(command, check=True, timeout=args.timeout_seconds + 60)
    result, output_rate = sf.read(args.output, dtype="float32", always_2d=True)
    if output_rate != 48_000 or not len(result) or not np.isfinite(result).all():
        raise ValueError("CPU AudioSR output is missing or invalid")
    print(f"cpu_smoke=complete rate={output_rate} frames={len(result)} "
          f"channels={result.shape[1]} peak={np.max(np.abs(result)):.6f}", flush=True)


if __name__ == "__main__":
    main()
