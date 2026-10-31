"""Bounded CPU-only test of batching AudioSR's two guidance branches.

The existing OpenVINO model is read-only. Separate child processes compile
batch-one and batch-two variants, then compare repeated DDIM denoiser calls
at several timesteps. No production AudioSR checkpoint or Audacity installation
is modified.
"""

from __future__ import annotations
import experiment_paths

import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time


SHAPE = (1, 16, 128, 32)
TIMESTEPS = (981, 751, 501, 251, 21)


def _timing_summary(samples: list[float]) -> dict:
    if not samples or any(not math.isfinite(value) or value <= 0 for value in samples):
        raise ValueError("Warm inference timings must be positive and finite")
    median = statistics.median(samples)
    return {
        "warm_seconds": round(median, 3),
        "warm_samples_seconds": [round(value, 3) for value in samples],
        "warm_min_seconds": round(min(samples), 3),
        "warm_max_seconds": round(max(samples), 3),
        "warm_mad_seconds": round(statistics.median(abs(value - median) for value in samples), 3),
    }


def _inputs(index: int):
    import numpy as np

    random = np.random.default_rng(42 + index)
    x = random.standard_normal(SHAPE).astype(np.float32)
    cond = random.standard_normal(SHAPE).astype(np.float32)
    uncond = np.full(SHAPE, -11.4981, dtype=np.float32)
    return x, cond, uncond


def _child(args: argparse.Namespace) -> int:
    import numpy as np
    import openvino as ov
    from patch_audiosr_groupnorm import replace_groupnorm

    core = ov.Core()
    model = core.read_model(args.model)
    if args.mode == "batched":
        model.reshape({model.input("x_noisy"): [2, 16, 128, 32],
                       model.input("t"): [2],
                       model.input("cond"): [2, 16, 128, 32]})
    replaced = replace_groupnorm(model)
    model.validate_nodes_and_infer_types()
    print(f"stage=compile mode={args.mode} lowered_groupnorm={len(replaced)}", flush=True)
    started = time.perf_counter()
    compiled = core.compile_model(
        model, "CPU", {ov.properties.inference_num_threads(): args.threads,
                       ov.properties.num_streams(): 1})
    compile_seconds = time.perf_counter() - started
    print(f"stage=compile-complete seconds={compile_seconds:.2f}", flush=True)

    def infer(feed):
        return np.asarray(compiled(feed)[compiled.output(0)]).copy()

    # First use is excluded from the warmed timing summary. The remaining
    # repetitions make a small timing difference less dependent on one run.
    timings = []
    outputs = []
    for repeat in range(args.warm_repeats + 1):
        x, cond, uncond = _inputs(repeat)
        timestep = TIMESTEPS[repeat % len(TIMESTEPS)]
        if args.mode == "batched":
            feed = {"x_noisy": np.concatenate((x, x)),
                    "t": np.asarray([timestep, timestep], dtype=np.int64),
                    "cond": np.concatenate((cond, uncond))}
        else:
            feed_cond = {"x_noisy": x, "t": np.asarray([timestep], dtype=np.int64),
                         "cond": cond}
            feed_uncond = {**feed_cond, "cond": uncond}
        started = time.perf_counter()
        if args.mode == "batched":
            output = infer(feed)
        else:
            output = np.concatenate((infer(feed_cond), infer(feed_uncond)))
        timings.append(time.perf_counter() - started)
        if output.shape != (2, 16, 128, 32) or not np.isfinite(output).all():
            raise RuntimeError(f"Invalid denoiser output at repeat {repeat}: {output.shape}")
        outputs.append(output)
        print(f"stage=inference-complete repeat={repeat + 1} t={timestep} "
              f"seconds={timings[-1]:.2f}",
              flush=True)
    np.save(args.output, np.stack(outputs), allow_pickle=False)
    print(json.dumps({"mode": args.mode, "compile_seconds": round(compile_seconds, 2),
                      "first_seconds": round(timings[0], 3),
                      **_timing_summary(timings[1:]),
                      "output": str(args.output)}), flush=True)
    return 0


def _run_child(args: argparse.Namespace, mode: str, output_dir: Path) -> dict:
    from audio_sr_hybrid_vocoder_probe import _free_gib
    from audio_sr_parallel_tile_trial import _stop_tree

    minimum_free = _free_gib()
    if minimum_free < args.min_start_free_gib:
        raise RuntimeError(f"Need {args.min_start_free_gib:.1f} GiB free RAM before {mode}")
    output = output_dir / f"{mode}.npy"
    command = [sys.executable, str(Path(__file__)), "--child", "--mode", mode,
               "--model", str(args.model), "--output", str(output),
               "--threads", str(args.threads),
               "--warm-repeats", str(args.warm_repeats)]
    log_path = output_dir / f"{mode}.log"
    started = time.monotonic()
    next_heartbeat = started + 15.0
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   cwd=Path(__file__).parent)
        try:
            while process.poll() is None:
                minimum_free = min(minimum_free, _free_gib())
                if minimum_free < args.min_running_free_gib:
                    raise RuntimeError(f"RAM fell below {args.min_running_free_gib:.1f} GiB")
                now = time.monotonic()
                if now - started > args.timeout_seconds:
                    raise TimeoutError(f"{mode} exceeded {args.timeout_seconds:.0f} seconds")
                if now >= next_heartbeat:
                    print(f"probe=heartbeat mode={mode} elapsed_seconds={now - started:.0f} "
                          f"free_ram_gib={_free_gib():.2f} log={log_path}", flush=True)
                    next_heartbeat = now + 15.0
                time.sleep(0.5)
        finally:
            _stop_tree(process)
    if process.returncode != 0 or not output.is_file():
        raise RuntimeError(f"{mode} failed with exit code {process.returncode}; see {log_path}")
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    metrics = json.loads(lines[-1])
    metrics["wall_seconds"] = round(time.monotonic() - started, 2)
    metrics["minimum_free_ram_gib"] = round(minimum_free, 2)
    metrics["log"] = str(log_path)
    return metrics


def run(args: argparse.Namespace) -> int:
    if not args.model.is_file():
        raise FileNotFoundError(args.model)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Choose a fresh empty output directory")
    if args.model.parent.resolve() in args.output_dir.resolve().parents:
        raise ValueError("Output directory must not contain the model")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"status": "started", "device": "CPU", "production_modified": False,
              "model": str(args.model.resolve()), "threads": args.threads,
              "warm_repeats_per_mode": args.warm_repeats}
    report_path = args.output_dir / "report.json"
    try:
        for mode in ("baseline", "batched"):
            print(f"probe=start mode={mode}", flush=True)
            report[mode] = _run_child(args, mode, args.output_dir)
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        import numpy as np

        a = np.load(args.output_dir / "baseline.npy", allow_pickle=False)
        b = np.load(args.output_dir / "batched.npy", allow_pickle=False)
        expected_shape = (args.warm_repeats + 1, 2, 16, 128, 32)
        if a.shape != expected_shape or b.shape != expected_shape:
            raise RuntimeError(f"Unexpected comparison shapes: {a.shape}, {b.shape}")
        difference = a.astype(np.float64) - b.astype(np.float64)
        rmse = float(np.sqrt(np.mean(difference * difference)))
        max_abs = float(np.max(np.abs(difference)))
        report["comparison"] = {"rmse": rmse, "max_abs_difference": max_abs,
                                "cases": [
                                    {"repeat": index + 1,
                                     "timestep": TIMESTEPS[index % len(TIMESTEPS)],
                                     "rmse": float(np.sqrt(np.mean(delta * delta))),
                                     "max_abs_difference": float(np.max(np.abs(delta)))}
                                    for index, delta in enumerate(difference)
                                ]}
        report["warm_speedup"] = round(
            report["baseline"]["warm_seconds"] / report["batched"]["warm_seconds"], 3)
        report["meaningful_speedup_observed"] = report["warm_speedup"] >= 1.10
        report["timing_note"] = (
            "Speedup compares warm medians from separate processes run in fixed order; "
            "it is not a controlled production benchmark."
        )
        report["numerically_close"] = rmse < 1e-3 and max_abs < 1e-2
        report["status"] = "passed" if report["numerically_close"] else "output_mismatch"
    except (OSError, ValueError, RuntimeError, TimeoutError, KeyError) as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["status"] == "passed" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warm-repeats", type=int, default=5,
                        help="Warm inference measurements per mode, after one first-use run (3..10)")
    parser.add_argument("--timeout-seconds", type=float, default=600,
                        help="Per-mode deadline; five baseline calls took over 300 s on the test CPU")
    parser.add_argument("--min-start-free-gib", type=float, default=7)
    parser.add_argument("--min-running-free-gib", type=float, default=3.5)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("baseline", "batched"), help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.threads < 1 or not 3 <= args.warm_repeats <= 10 or any(
            not math.isfinite(value) or value <= 0 for value in
                               (args.timeout_seconds, args.min_start_free_gib,
                                args.min_running_free_gib)):
        parser.error("Threads, timeout, and RAM guards must be positive; warm repeats must be 3..10")
    if args.child:
        if args.mode is None or args.output is None:
            parser.error("Child requires mode and output")
        return _child(args)
    if args.output_dir is None:
        parser.error("--output-dir is required")
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"probe=error type={type(error).__name__} detail={error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
