"""Isolated, sequential 5.12-second AudioSR shape/inference preflight.

Run only while no Audacity AudioSR job is active. A successful report enables
automatic 5.12-second windows for short CPU-diffusion jobs; it does not alter
an installed extension or claim DirectML DDPM supports the short shape.
"""
from __future__ import annotations
import experiment_paths

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


STAGES = ("conditioner", "ddpm", "post_quant_conv", "decoder")


def _default_report() -> Path:
    import tempfile
    base = Path(os.environ["LOCALAPPDATA"]) if os.environ.get("LOCALAPPDATA") else Path(tempfile.gettempdir())
    return base / "OpenVINOBridge" / "window-validation.json"


def _run_stage(model_root: Path, name: str, threads: int) -> dict:
    import numpy as np
    import openvino as ov
    from audio_sr_runner import _compile, _model_paths, _available_physical_gib

    inputs = {
        "conditioner": {"input": np.zeros((1, 512, 256), dtype=np.float32)},
        "ddpm": {"x_noisy": np.zeros((1, 16, 64, 32), dtype=np.float32),
                 "t": np.zeros((1,), dtype=np.int64),
                 "cond": np.zeros((1, 16, 64, 32), dtype=np.float32)},
        "post_quant_conv": {"input": np.zeros((1, 16, 64, 32), dtype=np.float32)},
        "decoder": {"input": np.zeros((1, 16, 64, 32), dtype=np.float32)},
    }
    initial_free = _available_physical_gib()
    if initial_free < 4.0:
        raise MemoryError(f"Only {initial_free:.2f} GiB RAM free before {name}")
    lowest_free = [initial_free]
    stop = threading.Event()

    def sample_memory() -> None:
        while not stop.wait(0.5):
            lowest_free[0] = min(lowest_free[0], _available_physical_gib())

    sampler = threading.Thread(target=sample_memory, daemon=True)
    sampler.start()
    started = time.monotonic()
    try:
        core = ov.Core()
        model = _compile(core, _model_paths(model_root)[name], "CPU", threads,
                         lower_groupnorm=name == "ddpm", frames=512, name=name)
        compiled_seconds = time.monotonic() - started
        if name == "ddpm":
            result = model(inputs[name])
        else:
            result = model([next(iter(inputs[name].values()))])
        output = np.asarray(result[model.output(0)])
        if not np.isfinite(output).all():
            raise ValueError(f"{name} produced nonfinite output")
        expected = ((1, 512, 256) if name == "decoder" else (1, 16, 64, 32))
        if name == "decoder":
            if output.shape not in (expected, (1, 1, 512, 256)):
                raise ValueError(f"Unexpected {name} output shape: {output.shape}")
        elif output.shape != expected:
            raise ValueError(f"Unexpected {name} output shape: {output.shape}")
        return {"stage": name, "compile_seconds": round(compiled_seconds, 2),
                "total_seconds": round(time.monotonic() - started, 2),
                "output_shape": list(output.shape),
                "initial_free_ram_gib": round(initial_free, 2),
                "minimum_free_ram_gib": round(lowest_free[0], 2),
                "observed_system_ram_draw_gib": round(max(0, initial_free - lowest_free[0]), 2)}
    finally:
        stop.set()
        sampler.join(timeout=2)
        gc.collect()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=_default_report())
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--stage", choices=STAGES, help=argparse.SUPPRESS)
    parser.add_argument("--timeout-seconds", type=float, default=900)
    parser.add_argument("--confirm-job-stopped", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or args.timeout_seconds <= 0:
        parser.error("threads and timeout must be positive")
    if args.stage:
        print(json.dumps(_run_stage(args.models, args.stage, args.threads)), flush=True)
        return 0
    if not args.confirm_job_stopped:
        parser.error("Close or finish the current AudioSR job, then pass --confirm-job-stopped")

    import openvino as ov
    from audio_sr_runner import _short_window_model_identity, _atomic_json

    stages = []
    for name in STAGES:
        print(f"validation=stage-start name={name}", flush=True)
        command = [sys.executable, str(Path(__file__).resolve()), "--models", str(args.models),
                   "--threads", str(args.threads), "--stage", name]
        try:
            completed = subprocess.run(command, capture_output=True, text=True,
                                       timeout=args.timeout_seconds, check=False)
        except subprocess.TimeoutExpired:
            raise TimeoutError(f"5.12-second {name} exceeded {args.timeout_seconds}s") from None
        if completed.returncode:
            raise RuntimeError(f"5.12-second {name} failed (exit {completed.returncode}):\n"
                               f"{completed.stdout[-3000:]}\n{completed.stderr[-3000:]}")
        result = json.loads(completed.stdout.strip().splitlines()[-1])
        stages.append(result)
        print(f"validation=stage-passed {json.dumps(result)}", flush=True)
    report = {"status": "passed", "frames": 512, "device": "CPU",
              "openvino_version": ov.get_version(),
              "model_identity": _short_window_model_identity(args.models),
              "stages": stages,
              "limits": "CPU stage shape/finite preflight only; short DirectML diffusion is not validated"}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(args.report, report)
    print(f"validation=passed report={args.report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
