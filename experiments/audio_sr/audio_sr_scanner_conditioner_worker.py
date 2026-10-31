"""Single-owner DirectML conditioner consumer for scanner trial fixtures."""

from __future__ import annotations
import experiment_paths

import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

from audio_sr_directml_conditioner_worker import MODEL_SHA256, _open_session, _sha256, run
from audio_sr_gpu_memory import query_video_memory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    if not args.confirm_gpu_risk or _sha256(args.model) != MODEL_SHA256:
        raise ValueError("Unconfirmed GPU trial or conditioner model hash mismatch")
    items = json.loads(args.manifest.read_text(encoding="utf-8"))["items"]
    if len(items) != 4:
        raise ValueError("Expected exactly four saved window slots")
    session_args = SimpleNamespace(model=args.model, provider="gpu",
                                   output=Path(items[0]["output"]))
    gpu_before = query_video_memory()
    bundle = _open_session(session_args, profile_enabled=False)
    session, provider = bundle[0], bundle[1]
    if provider != "DmlExecutionProvider" or provider not in session.get_providers():
        raise RuntimeError("Conditioner session is not DirectML")
    gpu_ready = query_video_memory()
    draw = gpu_ready["local_process_usage_bytes"] - gpu_before["local_process_usage_bytes"]
    if draw < 64 * 1024**2:
        raise RuntimeError(f"Conditioner session lacks GPU memory evidence: {draw}")
    print(f"trial=model-ready gpu_draw_bytes={draw}", flush=True)
    pending = set(range(len(items)))
    deadline = time.monotonic() + 120
    while pending:
        ready = [index for index in sorted(pending)
                 if Path(items[index]["fixture"]).is_file()]
        if not ready:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Pending conditioner fixtures did not become ready: {pending}")
            time.sleep(0.05)
            continue
        index = ready[0]
        item = items[index]
        fixture = Path(item["fixture"])
        current = SimpleNamespace(fixture=fixture, output=Path(item["output"]),
                                  model=args.model, provider="gpu", min_free_gib=4.0,
                                  confirm_gpu_risk=True, allow_short_tail=False)
        print(f"trial=ready window={index}", flush=True)
        run(current, session_bundle=bundle, finish_profile=False, model_verified=True)
        print(f"trial=completed window={index}", flush=True)
        pending.remove(index)
        deadline = time.monotonic() + 120


if __name__ == "__main__":
    main()
