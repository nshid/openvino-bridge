# SPDX-License-Identifier: GPL-3.0-only
"""Bounded, one-window-at-a-time HTDemucs ONNX Runtime worker.

The controller uses the PyTorch environment for the audio front end and
reconstruction. A persistent child uses ONNX Runtime for inference.
Only the current window crosses the environment boundary through scratch files.
The Audacity 4 bridge launches this worker through ov_bridge.py.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path


def _windows_path(path: Path) -> str:
    """Translate a WSL path for the Windows DirectML child process."""
    result = subprocess.run(["wslpath", "-w", str(path)], capture_output=True,
                            text=True, check=True, timeout=15)
    return result.stdout.strip()


def serve(model: Path, provider: str) -> None:
    import numpy as np
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if provider == "dml":
        options.add_session_config_entry("ep.dml.disable_graph_fusion", "1")
    options.log_severity_level = 2
    providers = ([ ("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider" ]
                 if provider == "dml" else ["CPUExecutionProvider"])
    session = ort.InferenceSession(
        str(model), sess_options=options, providers=providers)
    if provider == "dml" and "DmlExecutionProvider" not in session.get_providers():
        raise RuntimeError("DirectML provider is unavailable")
    names = [item.name for item in session.get_outputs()]
    if set(names) != {"x_out", "xt_out"}:
        raise RuntimeError(f"Unexpected model outputs: {names}")
    print(json.dumps({"status": "ready", "providers": session.get_providers()}),
          flush=True)
    for command in sys.stdin:
        try:
            request = json.loads(command)
            if request.get("op") == "stop":
                print(json.dumps({"status": "stopped"}), flush=True)
                return
            with np.load(request["input"]) as stored:
                feed = {"x": stored["spectral"], "xt": stored["waveform"]}
            if feed["x"].shape != (1, 4, 2048, 336) or feed["xt"].shape != (1, 2, 343980):
                raise ValueError("Prepared window has an unexpected shape")
            values = session.run(None, feed)
            if any(not np.isfinite(value).all() for value in values):
                raise RuntimeError("DirectML returned nonfinite model output")
            target = Path(request["output"])
            staged = target.with_suffix(".partial.npz")
            np.savez(staged, **dict(zip(names, values)))
            staged.replace(target)
            print(json.dumps({"status": "done", "peaks": {
                name: float(np.max(np.abs(value)))
                for name, value in zip(names, values)}}), flush=True)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            print(json.dumps({"status": "error", "message": str(exc)}), flush=True)
            return


def reply(child: subprocess.Popen, timeout: float, log_path: Path) -> dict:
    expired = threading.Event()

    def stop_child() -> None:
        expired.set()
        child.kill()

    timer = threading.Timer(max(0.1, timeout), stop_child)
    timer.start()
    try:
        line = child.stdout.readline()
    finally:
        timer.cancel()
    if expired.is_set():
        raise TimeoutError(f"DirectML worker exceeded its time limit; see {log_path}")
    if not line:
        raise RuntimeError(f"DirectML worker exited unexpectedly; see {log_path}")
    result = json.loads(line)
    if result.get("status") == "error":
        raise RuntimeError(f"DirectML worker: {result.get('message')}; see {log_path}")
    return result


def run(args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from effects.music_separation.htdemucs_worker import (
        SAMPLE_RATE, SEGMENT, STEMS, _infer_segment, _spectrum)
    from effects.noise_suppression.denseunet_noise_probe import read_wav_selection
    from effects.audio_sr.audio_sr_float_wav import write_float32

    samples, rate = read_wav_selection(args.input, 0, None, max_seconds=None)
    if rate != SAMPLE_RATE or samples.ndim != 2 or samples.shape[1] != 2 or not len(samples):
        raise ValueError("Expected nonempty 44.1 kHz stereo WAV")
    if not np.isfinite(samples).all():
        raise ValueError("Input has nonfinite samples")
    source = torch.from_numpy(samples.T.copy())
    mono = source.mean(dim=0)
    scale = mono.std()
    if not torch.isfinite(scale) or scale <= 1e-8:
        raise ValueError("Input is silent or has insufficient variation")
    normalized = (source - mono.mean()) / scale
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    stride = int(SEGMENT * 0.75)
    offsets = range(0, source.shape[-1], stride)
    output = torch.zeros(4, 2, source.shape[-1], dtype=torch.float32)
    weights_sum = torch.zeros(source.shape[-1], dtype=torch.float32)
    ascending = torch.arange(1, SEGMENT // 2 + 1, dtype=torch.float32)
    triangle = torch.cat((ascending, ascending.flip(0)))
    triangle /= triangle.max()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    input_scratch = args.output_dir / "window_input.npz"
    output_scratch = args.output_dir / "window_output.npz"
    log_path = args.output_dir / "directml_worker.log"
    wsl_directml = getattr(args, "wsl_directml", False)
    child_script = (_windows_path(Path(__file__).resolve()) if wsl_directml
                    else str(Path(__file__).resolve()))
    child_model = _windows_path(args.model) if wsl_directml else str(args.model)
    windows_job_dir = _windows_path(args.output_dir) if wsl_directml else ""
    child_input = (windows_job_dir + "\\" + input_scratch.name if wsl_directml
                   else str(input_scratch))
    child_output = (windows_job_dir + "\\" + output_scratch.name if wsl_directml
                    else str(output_scratch))
    start_time = time.monotonic()
    deadline = start_time + args.max_seconds
    kernel32 = (ctypes.windll.kernel32 if os.name == "nt" and
                args.prevent_system_sleep != "off" else None)
    if kernel32 is not None:
        kernel32.SetThreadExecutionState.restype = ctypes.c_uint
        if not kernel32.SetThreadExecutionState(0x80000001):
            raise OSError("Could not acquire system-required power request")
        print("power_request=acquired", flush=True)
    try:
        with log_path.open("w", encoding="utf-8") as log:
            child = subprocess.Popen(
                [str(args.inference_python), child_script,
                 "--serve", "--model", child_model, "--provider", args.provider],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                text=True, encoding="utf-8", bufsize=1)
            try:
                ready = reply(child, min(90, deadline - time.monotonic()), log_path)
                if ready.get("status") != "ready":
                    raise RuntimeError(f"Unexpected worker response: {ready}")
                print("providers=" + repr(ready["providers"]), flush=True)
                for index, offset in enumerate(offsets, 1):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Full-song trial exceeded max-seconds")
                    remaining = min(SEGMENT, source.shape[-1] - offset)
                    left = (SEGMENT - remaining) // 2
                    right = SEGMENT - remaining - left
                    piece = normalized[:, offset:offset + remaining]
                    audio = torch.nn.functional.pad(piece, (left, right)).unsqueeze(0)
                    spectral = _spectrum(audio, torch)
                    real = torch.view_as_real(spectral).permute(0, 1, 4, 2, 3).reshape(1, 4, 2048, 336)
                    spectral_input = ((real - real.mean(dim=(1, 2, 3), keepdim=True)) /
                                      (real.std(dim=(1, 2, 3), keepdim=True) + 1e-5)).numpy()
                    time_input = ((audio - audio.mean(dim=(1, 2), keepdim=True)) /
                                  (audio.std(dim=(1, 2), keepdim=True) + 1e-5)).numpy()
                    if not np.isfinite(spectral_input).all() or not np.isfinite(time_input).all():
                        raise RuntimeError(f"Window {index} has nonfinite prepared input")
                    np.savez(input_scratch, spectral=spectral_input, waveform=time_input)
                    child.stdin.write(json.dumps({"op": "infer", "input": child_input,
                                                  "output": child_output}) + "\n")
                    child.stdin.flush()
                    result = reply(child, min(args.window_timeout, deadline - time.monotonic()),
                                   log_path)
                    if result.get("status") != "done":
                        raise RuntimeError(f"Unexpected worker response: {result}")
                    with np.load(output_scratch) as stored:
                        saved = {name: stored[name] for name in stored.files}

                    class Request:
                        def infer(self, _inputs):
                            return saved

                    stems = _infer_segment(audio, Request(), torch)[..., left:left + remaining]
                    weight = triangle[:remaining]
                    output[..., offset:offset + remaining] += stems * weight
                    weights_sum[offset:offset + remaining] += weight
                    input_scratch.unlink()
                    output_scratch.unlink()
                    print(f"window={index}/{len(offsets)} progress={index/len(offsets):.4f} "
                          f"elapsed={time.monotonic()-start_time:.1f}s "
                          f"model_peaks={result['peaks']}", flush=True)
                    print(f"bridge_progress={index/len(offsets):.4f}", flush=True)
                child.stdin.write('{"op":"stop"}\n')
                child.stdin.flush()
                reply(child, 10, log_path)
                child.wait(timeout=10)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
        output = output / weights_sum.clamp_min(1e-8)
        output = output * scale + mono.mean()
        if not torch.isfinite(output).all():
            raise RuntimeError("Reconstructed stems contain nonfinite values")
        peak = float(output.abs().max())
        limit = max(10.0, 20.0 * float(source.abs().max()))
        if peak > limit:
            raise RuntimeError(f"Implausible stem peak {peak:.3f} exceeds {limit:.3f}")
        summary = {"windows": len(offsets), "duration_seconds": samples.shape[0] / rate,
                   "elapsed_seconds": time.monotonic() - start_time,
                   "source_rms": float(torch.sqrt((source * source).mean())),
                   "mixture_rmse": float(torch.sqrt(((output.sum(dim=0)-source)**2).mean()))}
        for label, stem in zip(STEMS, output):
            write_float32(args.output_dir / f"{label}.wav", stem.numpy(), rate)
            summary[label] = {"peak": float(stem.abs().max()),
                              "rms": float(torch.sqrt((stem * stem).mean()))}
        (args.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
        print("summary=" + json.dumps(summary), flush=True)
    finally:
        input_scratch.unlink(missing_ok=True)
        output_scratch.unlink(missing_ok=True)
        if kernel32 is not None:
            kernel32.SetThreadExecutionState(0x80000000)
            print("power_request=released", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--inference-python", "--dml-python", dest="inference_python",
                        type=Path)
    parser.add_argument("--provider", choices=("dml", "cpu"), default="dml")
    parser.add_argument("--max-seconds", type=int, default=43200)
    parser.add_argument("--window-timeout", type=int, default=90)
    parser.add_argument("--prevent-system-sleep", choices=("on", "off"), default="on")
    args = parser.parse_args()
    if args.serve:
        serve(args.model, args.provider)
    else:
        if args.input is None or args.output_dir is None or args.inference_python is None:
            parser.error("--input, --output-dir, and --inference-python are required")
        if not 30 <= args.max_seconds <= 604800 or not 10 <= args.window_timeout <= 300:
            parser.error("Timeouts out of range")
        run(args)


if __name__ == "__main__":
    main()
