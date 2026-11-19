"""Isolated FP32 DirectML DDIM worker with an optional fixed-dimension session."""

from __future__ import annotations
import experiment_paths

import argparse
import json
from pathlib import Path
import time

import numpy as np

from audio_sr_ddpm_directml_probe import _free_ram_gib
from audio_sr_fp32_ddpm_probe import FP32_GRAPH_ASSETS, verify as verify_fp32
from audio_sr_gpu_memory import query_video_memory
import audio_sr_directml_ddim_worker as original


def _session(args, frames: int):
    import onnxruntime as ort

    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("DirectML is unavailable in this Python environment")
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 1
    options.enable_profiling = False
    if args.mode == "fixed":
        options.add_free_dimension_override_by_name("batch", 1)
        options.add_free_dimension_override_by_name("t", frames)
    session = ort.InferenceSession(
        str(args.model_dir / "ddpm.onnx"), sess_options=options,
        providers=[("DmlExecutionProvider", {"device_id": "0"})])
    session.disable_fallback()
    if session.get_providers()[0] != "DmlExecutionProvider":
        raise RuntimeError("DDIM model did not select DirectML")
    if [item.name for item in session.get_inputs()] != ["x", "timesteps"]:
        raise RuntimeError("Unexpected DDIM model input names")
    return session


def run(args):
    if not args.confirm_gpu_risk:
        raise ValueError("Confirm isolated DirectML GPU risk")
    if _free_ram_gib() < args.min_free_gib:
        raise MemoryError("Insufficient free RAM before DDIM model load")
    with np.load(args.fixture, allow_pickle=False) as fixture:
        shape = tuple(fixture["cond"].shape)
        steps = len(fixture["times"])
    if shape != (1, 16, 64, 32) or steps != 50:
        raise ValueError("This trial requires the saved FP32 5.12-second, 50-step fixture")
    args.step_dir.mkdir(parents=True, exist_ok=False)
    model_started = time.monotonic()
    verified = verify_fp32(args.model_dir)
    scale = np.float32(verified["scale_factor"])
    model_sha256 = FP32_GRAPH_ASSETS["ddpm.onnx.data"][1]
    session = _session(args, shape[2])
    model_seconds = time.monotonic() - model_started
    after_load = query_video_memory(0)
    headroom = after_load["local_budget_bytes"] - after_load["local_process_usage_bytes"]
    if headroom < args.gpu_reserve_mib * 1024**2:
        raise MemoryError("DirectML process budget below the GPU reserve")
    print(f"trial=model-ready mode={args.mode} seconds={model_seconds:.3f} "
          f"headroom_mib={headroom / 1024**2:.1f}", flush=True)
    worker_args = argparse.Namespace(
        fixture=args.fixture, step_dir=args.step_dir, model_dir=args.model_dir,
        precision="fp32", min_free_gib=args.min_free_gib,
        wait_for_fixture=False, confirm_gpu_risk=True, allow_short_tail=False,
        timing_report=None, gpu_reserve_mib=args.gpu_reserve_mib)
    inference_started = time.monotonic()
    original.run(worker_args, session_bundle=(session, scale, model_sha256),
                 finish_profile=False)
    inference_seconds = time.monotonic() - inference_started
    after_infer = query_video_memory(0)
    result = {"mode": args.mode, "model_load_seconds": round(model_seconds, 3),
              "ddim_seconds": round(inference_seconds, 3),
              "model_input_shapes": {i.name: i.shape for i in session.get_inputs()},
              "gpu_after_load": after_load, "gpu_after_infer": after_infer,
              "final_latent": str(args.step_dir / "step_050.npy")}
    args.result.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"trial=complete mode={args.mode} ddim_seconds={inference_seconds:.3f}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "fixed"), required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--step-dir", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--min-free-gib", type=float, default=5.0)
    parser.add_argument("--gpu-reserve-mib", type=int, default=256)
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    if args.min_free_gib < 4 or args.gpu_reserve_mib < 128:
        parser.error("RAM and GPU reserve floors are too low")
    run(args)


if __name__ == "__main__":
    main()
