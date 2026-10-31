"""Isolated CPU conditioner compile/reuse benchmark; never edits Audacity jobs.

Use a saved ``prepared.npz`` from audio_sr_stage_probe.py. Repeating the same
input isolates compile/release overhead without adding an audio-quality variable.
"""

from __future__ import annotations
import experiment_paths

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import openvino as ov

from audio_sr_ddpm_directml_probe import _free_ram_gib


def infer(compiled, value: np.ndarray) -> np.ndarray:
    result = np.asarray(compiled([value])[compiled.output(0)]).copy()
    if not np.isfinite(result).all():
        raise RuntimeError("Conditioner returned non-finite values")
    return result


def compare(actual: np.ndarray, expected: np.ndarray) -> dict:
    if actual.shape != expected.shape:
        raise RuntimeError(f"Conditioner shape changed: {actual.shape} vs {expected.shape}")
    difference = actual.astype(np.float64) - expected.astype(np.float64)
    rmse = float(np.sqrt(np.mean(difference * difference)))
    reference_rms = float(np.sqrt(np.mean(expected.astype(np.float64) ** 2)))
    return {"exactly_equal": bool(np.array_equal(actual, expected)),
            "rmse": rmse, "relative_rmse": rmse / max(reference_rms, 1e-12),
            "max_abs_difference": float(np.max(np.abs(difference)))}


def run(args: argparse.Namespace) -> dict:
    if not args.model.is_file():
        raise FileNotFoundError(args.model)
    with np.load(args.prepared, allow_pickle=False) as data:
        mel = np.ascontiguousarray(data["lowpass_mel"][None], dtype=np.float32)
    if mel.shape not in ((1, 512, 256), (1, 1024, 256)):
        raise ValueError(f"Unexpected conditioner input shape: {mel.shape}")
    core = ov.Core()
    free_ram_samples = [_free_ram_gib()]
    if free_ram_samples[0] < 5.0:
        raise MemoryError("Need at least 5 GiB free RAM to start conditioner reuse trial")
    config = {ov.properties.inference_num_threads(): args.threads,
              ov.properties.num_streams(): 1}

    def compile_one():
        model = core.read_model(args.model)
        if mel.shape[1] == 512:
            model.reshape([1, 512, 256])
        return core.compile_model(model, "CPU", config)

    fresh = []
    reference = None
    for index in range(args.fresh_repeats):
        if _free_ram_gib() < 3.5:
            raise MemoryError("Free RAM below 3.5 GiB before fresh pass")
        start = time.perf_counter()
        compiled = compile_one()
        free_ram_samples.append(_free_ram_gib())
        compile_seconds = time.perf_counter() - start
        start = time.perf_counter()
        result = infer(compiled, mel)
        free_ram_samples.append(_free_ram_gib())
        infer_seconds = time.perf_counter() - start
        comparison = None if reference is None else compare(result, reference)
        if reference is None:
            reference = result
        fresh.append({"compile_seconds": round(compile_seconds, 3),
                      "infer_seconds": round(infer_seconds, 3),
                      "vs_first_fresh": comparison})
        print(f"trial=fresh pass={index + 1}/{args.fresh_repeats} "
              f"compile_seconds={compile_seconds:.2f} infer_seconds={infer_seconds:.2f} "
              f"relative_rmse={comparison['relative_rmse'] if comparison else 0:.9g}",
              flush=True)
        del compiled, result
        gc.collect()
        free_ram_samples.append(_free_ram_gib())

    start = time.perf_counter()
    compiled = compile_one()
    free_ram_samples.append(_free_ram_gib())
    reuse_compile = time.perf_counter() - start
    reused = []
    for index in range(args.repeats):
        if _free_ram_gib() < 3.5:
            raise MemoryError("Free RAM below 3.5 GiB before reused pass")
        start = time.perf_counter()
        result = infer(compiled, mel)
        free_ram_samples.append(_free_ram_gib())
        seconds = time.perf_counter() - start
        comparison = compare(result, reference)
        reused.append({"infer_seconds": round(seconds, 3),
                       "vs_first_fresh": comparison})
        print(f"trial=reuse pass={index + 1}/{args.repeats} "
              f"infer_seconds={seconds:.2f} "
              f"relative_rmse={comparison['relative_rmse']:.9g}", flush=True)
        del result
    del compiled
    gc.collect()
    fresh_total = sum(row["compile_seconds"] + row["infer_seconds"] for row in fresh)
    fresh_projected = fresh_total / len(fresh) * args.repeats
    reuse_total = reuse_compile + sum(row["infer_seconds"] for row in reused)
    report = {"status": "measured", "production_modified": False,
              "model": str(args.model.resolve()), "fixture": str(args.prepared.resolve()),
              "input_shape": list(mel.shape), "threads": args.threads,
              "reused_passes": args.repeats, "fresh_passes": args.fresh_repeats,
              "fresh": fresh,
              "reuse_compile_seconds": round(reuse_compile, 3), "reused": reused,
              "fresh_measured_seconds": round(fresh_total, 3),
              "fresh_projected_for_reused_pass_count_seconds": round(fresh_projected, 3),
              "reuse_total_seconds": round(reuse_total, 3),
              "projected_savings_seconds": round(fresh_projected - reuse_total, 3),
              "minimum_sampled_free_ram_gib": round(min(free_ram_samples), 3),
              "note": "Numerical differences are reported rather than silently accepted. Same saved mel repeated to isolate model setup; this does not prove full-pipeline speedup, perceptual equivalence, or memory safety."}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n",
                                                 encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--fresh-repeats", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1 or not 2 <= args.repeats <= 16 or not 1 <= args.fresh_repeats <= 16:
        parser.error("Use at least 1 thread, 2 to 16 reused passes and 1 to 16 fresh passes")
    print(json.dumps(run(args), indent=2), flush=True)


if __name__ == "__main__":
    main()
