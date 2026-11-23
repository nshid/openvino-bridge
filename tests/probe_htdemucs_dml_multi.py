# SPDX-License-Identifier: GPL-3.0-only
"""Bounded multi-window HTDemucs DirectML/CPU comparison before bridge integration."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
from pathlib import Path

from probe_htdemucs_dml_full import run_child


def windows(source, torch, segment: int):
    stride = int(segment * 0.75)
    for index, start in enumerate(range(0, source.shape[-1], stride)):
        remaining = min(segment, source.shape[-1] - start)
        left = (segment - remaining) // 2
        right = segment - remaining - left
        piece = source[:, start:start + remaining]
        yield index, start, remaining, left, torch.nn.functional.pad(
            piece, (left, right)).unsqueeze(0)


def prepare(input_path: Path, output_dir: Path) -> None:
    import numpy as np
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from effects.music_separation.htdemucs_worker import SEGMENT, _spectrum
    from effects.noise_suppression.denseunet_noise_probe import read_wav_selection

    samples, rate = read_wav_selection(input_path, 0, None, max_seconds=None)
    if rate != 44100 or samples.shape[1] != 2 or len(samples) == 0:
        raise ValueError("Expected nonempty 44.1 kHz stereo WAV")
    source = torch.from_numpy(samples.T.copy())
    mono = source.mean(dim=0)
    scale = mono.std()
    if not torch.isfinite(scale) or scale <= 1e-8:
        raise ValueError("Source has insufficient variation")
    normalized = (source - mono.mean()) / scale
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    count = 0
    for index, _, _, _, audio in windows(normalized, torch, SEGMENT):
        spectrum = _spectrum(audio, torch)
        real = torch.view_as_real(spectrum).permute(0, 1, 4, 2, 3).reshape(1, 4, 2048, 336)
        mean = real.mean(dim=(1, 2, 3), keepdim=True)
        std = real.std(dim=(1, 2, 3), keepdim=True)
        time_mean = audio.mean(dim=(1, 2), keepdim=True)
        time_std = audio.std(dim=(1, 2), keepdim=True)
        spectral = ((real - mean) / (std + 1e-5)).numpy()
        waveform = ((audio - time_mean) / (time_std + 1e-5)).numpy()
        if not np.isfinite(spectral).all() or not np.isfinite(waveform).all():
            raise RuntimeError(f"Nonfinite prepared input in window {index}")
        np.savez(output_dir / f"window_{index:03d}_input.npz",
                 spectral=spectral, waveform=waveform)
        count += 1
        print(f"window={index} prepared", flush=True)
    print(f"windows_prepared={count}", flush=True)


def infer(model: Path, output_dir: Path, provider: str) -> None:
    import numpy as np
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.log_severity_level = 2
    if provider == "dml":
        options.add_session_config_entry("ep.dml.disable_graph_fusion", "1")
    providers = ([("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
                 if provider == "dml" else ["CPUExecutionProvider"])
    session = ort.InferenceSession(str(model), sess_options=options, providers=providers)
    print(f"session_ready={session.get_providers()}", flush=True)
    paths = sorted(output_dir.glob("window_*_input.npz"))
    if not paths:
        raise FileNotFoundError("No prepared windows")
    names = [item.name for item in session.get_outputs()]
    if set(names) != {"x_out", "xt_out"}:
        raise ValueError(f"Expected two HTDemucs outputs, got {names}")
    for index, path in enumerate(paths):
        with np.load(path) as stored:
            feed = {"x": stored["spectral"], "xt": stored["waveform"]}
        result = session.run(None, feed)
        if any(not np.isfinite(item).all() for item in result):
            raise RuntimeError(f"Nonfinite model output in window {index}")
        np.savez(output_dir / f"window_{index:03d}_output.npz",
                 **dict(zip(names, result)))
        print(f"window={index} inferred peaks=" +
              repr({name: float(np.max(np.abs(item)))
                    for name, item in zip(names, result)}), flush=True)


def reconstruct(input_path: Path, output_dir: Path) -> None:
    import numpy as np
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from effects.music_separation.htdemucs_worker import SEGMENT, STEMS, _infer_segment
    from effects.noise_suppression.denseunet_noise_probe import read_wav_selection
    from effects.audio_sr.audio_sr_float_wav import write_float32

    samples, rate = read_wav_selection(input_path, 0, None, max_seconds=None)
    source = torch.from_numpy(samples.T.copy())
    mono = source.mean(dim=0)
    scale = mono.std()
    normalized = (source - mono.mean()) / scale
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    output = torch.zeros(4, 2, source.shape[-1], dtype=torch.float32)
    weights_sum = torch.zeros(source.shape[-1], dtype=torch.float32)
    ascending = torch.arange(1, SEGMENT // 2 + 1, dtype=torch.float32)
    triangle = torch.cat((ascending, ascending.flip(0)))
    triangle /= triangle.max()
    count = 0
    for index, start, remaining, left, audio in windows(normalized, torch, SEGMENT):
        with np.load(output_dir / f"window_{index:03d}_output.npz") as stored:
            saved = {name: stored[name] for name in stored.files}

        class Request:
            def infer(self, _inputs):
                return saved

        stems = _infer_segment(audio, Request(), torch)[..., left:left + remaining]
        weight = triangle[:remaining]
        output[..., start:start + remaining] += stems * weight
        weights_sum[start:start + remaining] += weight
        count += 1
    output = output / weights_sum.clamp_min(1e-8)
    output = output * scale + mono.mean()
    if not torch.isfinite(output).all():
        raise RuntimeError("Reconstructed stems contain nonfinite samples")
    source_peak = float(source.abs().max())
    stem_peak = float(output.abs().max())
    peak_limit = max(10.0, 20.0 * source_peak)
    if stem_peak > peak_limit:
        raise RuntimeError(
            f"Implausible stem peak {stem_peak:.3f} exceeds {peak_limit:.3f}; "
            "inspect DirectML graph fusion and model outputs before writing audio")
    report = {"windows": count, "source_rms": float(torch.sqrt((source * source).mean())),
              "mixture_rmse": float(torch.sqrt(((output.sum(dim=0) - source) ** 2).mean()))}
    for name, stem in zip(STEMS, output):
        write_float32(output_dir / f"{name}.wav", stem.numpy(), rate)
        report[name] = {"peak": float(stem.abs().max()),
                        "rms": float(torch.sqrt((stem * stem).mean()))}
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("run", "prepare", "infer", "reconstruct"),
                        default="run")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dml-python", type=Path)
    parser.add_argument("--provider", choices=("dml", "cpu"), default="dml")
    parser.add_argument("--max-seconds", type=int, default=300)
    args = parser.parse_args()
    if not 30 <= args.max_seconds <= 900:
        parser.error("max-seconds must be 30..900")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare(args.input, args.output_dir)
    elif args.stage == "infer":
        if args.model is None:
            parser.error("--model is required for infer")
        infer(args.model, args.output_dir, args.provider)
    elif args.stage == "reconstruct":
        reconstruct(args.input, args.output_dir)
    else:
        if args.model is None or args.dml_python is None:
            parser.error("--model and --dml-python are required for run")
        script = str(Path(__file__).resolve())
        common = ["--input", str(args.input), "--output-dir", str(args.output_dir),
                  "--max-seconds", str(args.max_seconds)]
        if os.name == "nt":
            kernel32 = ctypes.windll.kernel32
            kernel32.SetThreadExecutionState.restype = ctypes.c_uint
            if not kernel32.SetThreadExecutionState(0x80000001):
                raise OSError("Could not acquire Windows system-required power request")
            print("power_request=acquired", flush=True)
        try:
            run_child([sys.executable, script, "--stage", "prepare", *common],
                      args.output_dir / "prepare.log", 90)
            run_child([str(args.dml_python), script, "--stage", "infer", *common,
                       "--model", str(args.model), "--provider", args.provider],
                      args.output_dir / "infer.log", args.max_seconds)
            run_child([sys.executable, script, "--stage", "reconstruct", *common],
                      args.output_dir / "reconstruct.log", 90)
        finally:
            if os.name == "nt":
                kernel32.SetThreadExecutionState(0x80000000)
                print("power_request=released", flush=True)


if __name__ == "__main__":
    main()
