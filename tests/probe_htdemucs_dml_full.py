"""One-segment HTDemucs DirectML diagnostic with bounded child processes.

Run this from a Python environment with torch and pass a separate, clean
onnxruntime-directml interpreter through --dml-python. Only the rewritten
diagnostic ONNX model is used. No Audacity extension is installed.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def prepare(source_path: Path, prepared_path: Path) -> None:
    import numpy as np
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from effects.music_separation.htdemucs_worker import SEGMENT, _spectrum
    from effects.noise_suppression.denseunet_noise_probe import read_wav_selection

    torch.set_num_threads(min(2, os.cpu_count() or 1))
    samples, rate = read_wav_selection(source_path, 0, None, max_seconds=None)
    if rate != 44100 or samples.shape != (SEGMENT, 2):
        raise ValueError(f"Expected exactly {SEGMENT} stereo frames at 44.1 kHz; "
                         f"received {samples.shape} at {rate}")
    source = torch.from_numpy(samples.T.copy())
    mono = source.mean(dim=0)
    scale = mono.std()
    if not torch.isfinite(scale) or scale <= 1e-8:
        raise ValueError("Input has insufficient variation")
    audio = ((source - mono.mean()) / scale).unsqueeze(0)
    spectrum = _spectrum(audio, torch)
    real = torch.view_as_real(spectrum).permute(0, 1, 4, 2, 3).reshape(1, 4, 2048, 336)
    mean = real.mean(dim=(1, 2, 3), keepdim=True)
    std = real.std(dim=(1, 2, 3), keepdim=True)
    time_mean = audio.mean(dim=(1, 2), keepdim=True)
    time_std = audio.std(dim=(1, 2), keepdim=True)
    spectral = ((real - mean) / (std + 1e-5)).numpy()
    waveform = ((audio - time_mean) / (time_std + 1e-5)).numpy()
    if not np.isfinite(spectral).all() or not np.isfinite(waveform).all():
        raise RuntimeError("Prepared model inputs contain nonfinite values")
    np.savez(prepared_path, spectral=spectral, waveform=waveform,
             source=samples, mono_mean=mono.mean().numpy(), scale=scale.numpy())
    print(f"stage=prepared spectral_shape={spectral.shape} waveform_shape={waveform.shape} "
          f"spectral_absmax={np.max(np.abs(spectral)):.4g} "
          f"waveform_absmax={np.max(np.abs(waveform)):.4g}", flush=True)


def infer(model_path: Path, prepared_path: Path, outputs_path: Path,
          provider: str, disable_dml_graph_fusion: bool = False) -> None:
    import numpy as np
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.log_severity_level = 2
    options.enable_profiling = provider == "dml"
    if disable_dml_graph_fusion:
        options.add_session_config_entry("ep.dml.disable_graph_fusion", "1")
        print("dml_graph_fusion=disabled", flush=True)
    providers = ([("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
                 if provider == "dml" else ["CPUExecutionProvider"])
    print(f"stage=session-create-start model={model_path.name}", flush=True)
    session = ort.InferenceSession(str(model_path), sess_options=options,
                                   providers=providers)
    print(f"stage=session-ready providers={session.get_providers()}", flush=True)
    with np.load(prepared_path) as prepared:
        feed = {"x": prepared["spectral"], "xt": prepared["waveform"]}
    for item in session.get_inputs():
        if item.name not in feed or list(feed[item.name].shape) != list(item.shape):
            raise ValueError(f"ONNX input mismatch: {item.name} {item.shape}")
    started = time.monotonic()
    print("stage=inference-start", flush=True)
    output_names = [item.name for item in session.get_outputs()]
    results = session.run(None, feed)
    print(f"stage=inference-complete seconds={time.monotonic() - started:.2f}", flush=True)
    summary = {}
    for name, values in zip(output_names, results):
        finite = np.isfinite(values)
        summary[name] = {"shape": list(values.shape),
                         "nonfinite": int(values.size - finite.sum()),
                         "absmax_finite": float(np.max(np.abs(values[finite])))
                         if finite.any() else None}
    print("outputs=" + json.dumps(summary), flush=True)
    if any(value["nonfinite"] for value in summary.values()):
        raise RuntimeError("DirectML HTDemucs output contains nonfinite values")
    np.savez(outputs_path, **dict(zip(output_names, results)))
    if provider == "dml":
        profile_path = Path(session.end_profiling())
        try:
            events = json.loads(profile_path.read_text(encoding="utf-8"))
            provider_counts = {}
            for event in events:
                assigned = event.get("args", {}).get("provider")
                if assigned:
                    provider_counts[assigned] = provider_counts.get(assigned, 0) + 1
            print("profile_providers=" + json.dumps(provider_counts), flush=True)
        finally:
            profile_path.unlink(missing_ok=True)


def reconstruct(source_path: Path, outputs_path: Path, output_dir: Path) -> None:
    import numpy as np
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from effects.music_separation.htdemucs_worker import SEGMENT, STEMS, _infer_segment
    from effects.noise_suppression.denseunet_noise_probe import read_wav_selection
    from effects.audio_sr.audio_sr_float_wav import write_float32

    samples, rate = read_wav_selection(source_path, 0, None, max_seconds=None)
    if rate != 44100 or samples.shape != (SEGMENT, 2):
        raise ValueError("Source changed since preparation")
    source = torch.from_numpy(samples.T.copy())
    mono = source.mean(dim=0)
    scale = mono.std()
    audio = ((source - mono.mean()) / scale).unsqueeze(0)
    with np.load(outputs_path) as stored:
        saved = {name: stored[name] for name in stored.files}

    class Request:
        def infer(self, _inputs):
            return saved

    torch.set_num_threads(min(2, os.cpu_count() or 1))
    stems = _infer_segment(audio, Request(), torch) * scale + mono.mean()
    if not torch.isfinite(stems).all():
        raise RuntimeError("Reconstructed stems contain nonfinite values")
    source_peak = float(source.abs().max())
    stem_peak = float(stems.abs().max())
    peak_limit = max(10.0, 20.0 * source_peak)
    if stem_peak > peak_limit:
        raise RuntimeError(
            f"Implausible stem peak {stem_peak:.3f} exceeds {peak_limit:.3f}; "
            "inspect DirectML graph fusion and model outputs before writing audio")
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for label, stem in zip(STEMS, stems):
        path = output_dir / f"{label}.wav"
        write_float32(path, stem.numpy(), rate)
        report[label] = {"path": str(path), "peak": float(stem.abs().max()),
                         "rms": float(torch.sqrt((stem * stem).mean()))}
    summed = stems.sum(dim=0)
    report["mixture_error"] = {"rmse": float(torch.sqrt(((summed - source) ** 2).mean())),
                               "source_rms": float(torch.sqrt((source * source).mean()))}
    print("stems=" + json.dumps(report), flush=True)


def run_child(command: list[str], log_path: Path, timeout: int) -> int:
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                try:
                    return_code = child.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    elapsed = time.monotonic() - started
                    if elapsed >= timeout:
                        child.terminate()
                        try:
                            child.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait()
                        raise TimeoutError(f"Child exceeded {timeout}s; log: {log_path}")
                    if int(elapsed) % 30 < 10:
                        print(f"stage=child-running elapsed={elapsed:.0f}s log={log_path}",
                              flush=True)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    print(f"stage=child-exit code={return_code} seconds={time.monotonic()-started:.1f} "
          f"log={log_path}", flush=True)
    if return_code:
        raise RuntimeError(f"Child exited {return_code}; log: {log_path}")
    return return_code


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("run", "prepare", "infer", "reconstruct"),
                        default="run")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dml-python", type=Path)
    parser.add_argument("--max-seconds", type=int, default=600)
    parser.add_argument("--provider", choices=("dml", "cpu"), default="dml")
    parser.add_argument("--no-reconstruct", action="store_true")
    parser.add_argument("--disable-dml-graph-fusion", action="store_true")
    args = parser.parse_args()
    if not 30 <= args.max_seconds <= 900:
        parser.error("max-seconds must be 30..900")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prepared = args.output_dir / "prepared.npz"
    outputs = args.output_dir / "model_outputs.npz"
    if args.stage == "prepare":
        prepare(args.input, prepared)
    elif args.stage == "infer":
        if args.model is None:
            parser.error("--model is required for infer")
        infer(args.model, prepared, outputs, args.provider,
              args.disable_dml_graph_fusion)
    elif args.stage == "reconstruct":
        reconstruct(args.input, outputs, args.output_dir)
    else:
        if args.model is None or args.dml_python is None:
            parser.error("--model and --dml-python are required for run")
        self_path = str(Path(__file__).resolve())
        common = ["--input", str(args.input), "--output-dir", str(args.output_dir),
                  "--max-seconds", str(args.max_seconds)]
        # The request belongs to this persistent Windows launcher thread.
        if os.name == "nt":
            kernel32 = ctypes.windll.kernel32
            kernel32.SetThreadExecutionState.restype = ctypes.c_uint
            if not kernel32.SetThreadExecutionState(0x80000001):
                raise OSError("Could not acquire Windows system-required power request")
            print("power_request=acquired", flush=True)
        try:
            run_child([sys.executable, self_path, "--stage", "prepare", *common],
                      args.output_dir / "prepare.log", 90)
            run_child([str(args.dml_python), self_path, "--stage", "infer", *common,
                       "--model", str(args.model), "--provider", args.provider,
                       *(["--disable-dml-graph-fusion"]
                         if args.disable_dml_graph_fusion else [])],
                      args.output_dir / "infer.log", args.max_seconds)
            if not args.no_reconstruct:
                run_child([sys.executable, self_path, "--stage", "reconstruct", *common],
                          args.output_dir / "reconstruct.log", 90)
        finally:
            if os.name == "nt":
                kernel32.SetThreadExecutionState(0x80000000)
                print("power_request=released", flush=True)


if __name__ == "__main__":
    main()
