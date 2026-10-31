"""Bounded, sequential DirectML session reuse for AudioSR stage fixtures.

Each input is independently checkpointed by the existing worker function. The
session is shared only within one model and one fixed latent shape; no concurrent
Run calls or mixed-model GPU residency are permitted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time


def run(args: argparse.Namespace) -> None:
    if not args.confirm_gpu_risk:
        raise RuntimeError("GPU stage batching requires --confirm-gpu-risk")
    from audio_sr_hybrid_vocoder_probe import _free_gib
    if _free_gib() < args.min_free_gib:
        raise MemoryError("RAM below GPU stage batch model-load floor")
    batch = json.loads(args.batch_manifest.read_text(encoding="utf-8"))
    items = batch.get("items", [])
    max_items = getattr(args, "experimental_max_items", 4)
    if not 2 <= len(items) <= max_items or batch.get("stage") != args.stage:
        raise ValueError(f"Stage batch must contain 2-{max_items} matching fixtures")
    resumed_items = 0
    fast = getattr(args, "fast_unprofiled", False)
    if fast:
        from audio_sr_gpu_memory import query_video_memory
        gpu_before = query_video_memory()

    def verify_gpu() -> int:
        sample = query_video_memory()
        draw = (sample["local_process_usage_bytes"]
                - gpu_before["local_process_usage_bytes"])
        if (provider not in session.get_providers()
                or sample["adapter_name"] != gpu_before["adapter_name"]
                or draw < 64 * 1024**2):
            raise RuntimeError(f"Unprofiled batch lacks GPU evidence: draw={draw}")
        return draw
    if args.stage == "conditioner":
        import audio_sr_directml_conditioner_worker as worker

        if worker._sha256(args.model) != worker.MODEL_SHA256:
            raise RuntimeError("ONNX conditioner failed pinned SHA-256")
        first = Path(items[0]["output"])
        first.parent.mkdir(parents=True, exist_ok=True)
        options = argparse.Namespace(model=args.model, provider="gpu", output=first)
        bundle = worker._open_session(options, profile_enabled=not fast)
        session, provider = bundle[0], bundle[1]
        if fast:
            verify_gpu()
        for index, item in enumerate(items):
            output = Path(item["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            prior_gpu_output = False
            report = output.with_suffix(".json")
            if output.is_file() and report.is_file():
                prior_gpu_output = (json.loads(report.read_text(encoding="utf-8"))
                                    .get("provider") == provider)
            current = argparse.Namespace(
                fixture=Path(item["fixture"]), output=output, model=args.model,
                provider="gpu", min_free_gib=args.min_free_gib,
                confirm_gpu_risk=True, allow_short_tail=args.allow_short_tail,
            )
            print(f"stage=batch-conditioner-start item={index + 1}/{len(items)}", flush=True)
            worker.run(current, session_bundle=bundle, finish_profile=False,
                       model_verified=True)
            if prior_gpu_output:
                resumed_items += 1
            print(f"stage=batch-conditioner-complete item={index + 1}/{len(items)}", flush=True)
    else:
        import audio_sr_directml_ddim_worker as worker

        fixed = getattr(args, "fixed_ddim_shape", False)
        if fixed:
            if args.precision != "fp32" or len(items) > 4:
                raise ValueError("Fixed DDIM batch is validated only for up to four FP32 windows")
            import numpy as np
            for item in items:
                with np.load(item["fixture"], allow_pickle=False) as fixture:
                    if (tuple(fixture["cond"].shape) != (1, 16, 64, 32)
                            or len(fixture["times"]) not in (50, 100)):
                        raise ValueError("Fixed DDIM batch requires 50- or 100-step, 5.12-second fixtures")

        first_dir = Path(items[0]["step_dir"])
        first_dir.mkdir(parents=True, exist_ok=True)
        options = argparse.Namespace(model_dir=args.model, precision=args.precision,
                                     step_dir=first_dir)
        model_started = time.monotonic()
        bundle = worker._open_session(options, profile_enabled=not fast,
                                      fixed_frames=64 if fixed else None)
        print(f"stage=batch-ddim-model-load seconds={time.monotonic() - model_started:.3f} "
              f"shape={'fixed' if fixed else 'symbolic'}", flush=True)
        session, provider = bundle[0], "DmlExecutionProvider"
        if fast:
            verify_gpu()
        for index, item in enumerate(items):
            step_dir = Path(item["step_dir"])
            prior_gpu_output = ((step_dir / "identity.json").is_file()
                                and any(step_dir.glob("step_*.npy")))
            current = argparse.Namespace(
                fixture=Path(item["fixture"]), step_dir=step_dir,
                model_dir=args.model, precision=args.precision,
                min_free_gib=args.min_free_gib, wait_for_fixture=False,
                input_wait_seconds=1, confirm_gpu_risk=True,
                allow_short_tail=args.allow_short_tail,
            )
            print(f"stage=batch-ddim-start item={index + 1}/{len(items)}", flush=True)
            inference_started = time.monotonic()
            worker.run(current, session_bundle=bundle, finish_profile=False)
            print(f"stage=batch-ddim-inference item={index + 1}/{len(items)} "
                  f"seconds={time.monotonic() - inference_started:.3f}", flush=True)
            if prior_gpu_output:
                resumed_items += 1
            print(f"stage=batch-ddim-complete item={index + 1}/{len(items)}", flush=True)
    if fast:
        gpu_draw = verify_gpu()
        print(f"stage=batch-{args.stage}-verified items={len(items)} "
              f"resumed_items={resumed_items} verification=pinned-model-and-gpu-budget "
              f"gpu_draw_bytes={gpu_draw} profiling=off", flush=True)
        return
    profile = Path(session.end_profiling())
    events = json.loads(profile.read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    for event in events:
        if event.get("cat") == "Node":
            name = event.get("args", {}).get("provider", "unknown")
            counts[name] = counts.get(name, 0) + 1
    if counts.get(provider, 0) <= 0 and resumed_items != len(items):
        raise RuntimeError(f"No {provider} nodes ran in the batch: {counts}")
    print(f"stage=batch-{args.stage}-verified items={len(items)} "
          f"resumed_items={resumed_items} "
          f"provider_counts={json.dumps(counts, sort_keys=True)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("conditioner", "ddim"), required=True)
    parser.add_argument("--batch-manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp32")
    parser.add_argument("--min-free-gib", type=float, default=4.0)
    parser.add_argument("--allow-short-tail", action="store_true")
    parser.add_argument("--fast-unprofiled", action="store_true",
                        help="Skip per-node traces after validating the pinned GPU model")
    parser.add_argument("--fixed-ddim-shape", action="store_true",
                        help="Opt-in validated FP32 50-step 5.12-second DDIM dimensions")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    parser.add_argument("--experimental-max-items", type=int, default=4,
                        choices=(4, 8, 12),
                        help="Isolated reuse trial only; production remains limited to 4")
    args = parser.parse_args()
    if args.min_free_gib < 2 or not args.batch_manifest.is_file():
        parser.error("Batch manifest is missing or RAM floor is too low")
    run(args)


if __name__ == "__main__":
    main()
