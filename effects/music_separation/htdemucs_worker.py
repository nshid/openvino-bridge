# SPDX-License-Identifier: GPL-3.0-only
"""Run Intel's HTDemucs v4 OpenVINO model on a WAV and write four stems.

The spectral front end and overlap scheme are adapted from Intel's Audacity 3
HTDemucs pipeline (mod-openvino/htdemucs.cpp, GPL-3.0-only).
This worker is deliberately separate from the Audacity 4 adapter until a short
model run and the generated stems have been checked.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path


SAMPLE_RATE = 44100
SEGMENT = 343980
HOP = 1024
STEMS = ("drums", "bass", "other", "vocals")


def _spectrum(audio, torch):
    import torch.nn.functional as functional

    length = audio.shape[-1]
    frames = math.ceil(length / HOP)
    padding = 3 * HOP // 2
    padded = functional.pad(audio, (padding, padding + frames * HOP - length), mode="reflect")
    window = torch.hann_window(4096, dtype=padded.dtype)
    spectrum = torch.stft(padded.reshape(-1, padded.shape[-1]), 4096,
                          hop_length=HOP, window=window, normalized=True,
                          return_complex=True)
    return spectrum.reshape(audio.shape[0], audio.shape[1], 2049, -1)[:, :, :-1, 2:2 + frames]


def _infer_segment(audio, request, torch):
    import torch.nn.functional as functional
    import numpy as np

    if audio.shape != (1, 2, SEGMENT):
        raise ValueError(f"Expected one stereo {SEGMENT}-sample segment, got {audio.shape}")
    spectral = _spectrum(audio, torch)
    real = torch.view_as_real(spectral).permute(0, 1, 4, 2, 3).reshape(1, 4, 2048, 336)
    mean = real.mean(dim=(1, 2, 3), keepdim=True)
    std = real.std(dim=(1, 2, 3), keepdim=True)
    time_mean = audio.mean(dim=(1, 2), keepdim=True)
    time_std = audio.std(dim=(1, 2), keepdim=True)
    spectral_input = ((real - mean) / (std + 1e-5)).numpy()
    time_input = ((audio - time_mean) / (time_std + 1e-5)).numpy()
    if not np.isfinite(spectral_input).all() or not np.isfinite(time_input).all():
        raise RuntimeError("HTDemucs model inputs contain nonfinite values")
    print(f"stage=segment-input-ready spectral_absmax={np.abs(spectral_input).max():.4g} "
          f"wave_absmax={np.abs(time_input).max():.4g}", flush=True)
    print("stage=segment-inference-start", flush=True)
    result = request.infer({"input.25": spectral_input, "input.1": time_input})
    print("stage=segment-inference-complete", flush=True)
    nonfinite = {}
    for output_name, values in result.items():
        finite = np.isfinite(values)
        if not finite.all():
            nonfinite[str(output_name)] = values.size - int(finite.sum())
    if nonfinite:
        raise RuntimeError(f"HTDemucs model outputs contain nonfinite values: {nonfinite}")
    values = list(result.values())
    if len(values) != 2:
        raise RuntimeError(f"Unexpected HTDemucs output count: {len(values)}")
    spectral_output = next((value for value in values if value.size == 1 * 16 * 2048 * 336), None)
    time_output = next((value for value in values if value.size == 1 * 8 * SEGMENT), None)
    if spectral_output is None or time_output is None:
        raise RuntimeError("HTDemucs outputs have unexpected shapes")
    frequency = torch.from_numpy(spectral_output.copy()).reshape(1, 4, 4, 2048, 336)
    frequency = frequency * std[:, None] + mean[:, None]
    frequency = torch.view_as_complex(
        frequency.reshape(1, 4, 2, 2, 2048, 336).permute(0, 1, 2, 4, 5, 3).contiguous()
    )
    frequency = functional.pad(frequency, (2, 2, 0, 1))
    padded_length = math.ceil(SEGMENT / HOP) * HOP + 3 * HOP
    window = torch.hann_window(4096, dtype=torch.float32)
    waveform = torch.istft(frequency.reshape(-1, 2049, 340), 4096,
                           hop_length=HOP, window=window, normalized=True,
                           length=padded_length).reshape(1, 4, 2, padded_length)
    waveform = waveform[..., 3 * HOP // 2:3 * HOP // 2 + SEGMENT]
    time = torch.from_numpy(time_output.copy()).reshape(1, 4, 2, SEGMENT)
    time = time * time_std[:, None] + time_mean[:, None]
    return (waveform + time).squeeze(0)


def separate(input_path: Path, output_dir: Path, model_root: Path, device: str = "CPU",
             precision: str = "default", cache_dir: Path | None = None) -> dict[str, Path]:
    import openvino as ov
    import torch
    project_root = Path(__file__).resolve().parents[2]
    if (project_root / "effects").is_dir():
        sys.path.insert(0, str(project_root))
        from effects.noise_suppression.denseunet_noise_probe import read_wav_selection
        from effects.audio_sr.audio_sr_float_wav import write_float32
    else:
        from denseunet_noise_probe import read_wav_selection
        from audio_sr_float_wav import write_float32

    samples, rate = read_wav_selection(input_path, 0, None, max_seconds=None)
    source = torch.from_numpy(samples.T.copy())
    if rate != SAMPLE_RATE or source.shape[0] != 2 or source.shape[1] == 0:
        raise ValueError("HTDemucs worker requires a nonempty 44.1 kHz stereo WAV")
    if not torch.isfinite(source).all():
        raise ValueError("Input WAV contains nonfinite samples")
    model = model_root / "htdemucs_v4.xml"
    weights = model.with_suffix(".bin")
    if not model.is_file() or not weights.is_file():
        raise FileNotFoundError(f"HTDemucs model pair missing in {model_root}")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    print(f"stage=model-compile device={device}", flush=True)
    config = {}
    if precision == "fp32":
        import openvino.properties.hint as hints
        config[hints.inference_precision] = ov.Type.f32
    elif precision != "default":
        raise ValueError("Precision must be default or fp32")
    core = ov.Core()
    if cache_dir is not None:
        import openvino.properties as properties
        cache_dir.mkdir(parents=True, exist_ok=True)
        core.set_property({properties.cache_dir: str(cache_dir)})
    compiled = core.compile_model(str(model), device, config)
    print("stage=model-ready", flush=True)
    request = compiled.create_infer_request()
    mono = source.mean(dim=0)
    scale = mono.std()
    if not torch.isfinite(scale) or scale <= 1e-8:
        raise ValueError("Input is silent or has insufficient variation")
    normalized = (source - mono.mean()) / scale
    length = source.shape[1]
    stride = int(SEGMENT * 0.75)
    output = torch.zeros(4, 2, length, dtype=torch.float32)
    weights_sum = torch.zeros(length, dtype=torch.float32)
    ascending = torch.arange(1, SEGMENT // 2 + 1, dtype=torch.float32)
    triangle = torch.cat((ascending, ascending.flip(0)))
    triangle /= triangle.max()
    offsets = range(0, length, stride)
    print(f"bridge=music-separation device={device} segments={len(offsets)}", flush=True)
    for index, start in enumerate(offsets, 1):
        remaining = min(SEGMENT, length - start)
        piece = normalized[:, start:start + remaining]
        left = (SEGMENT - remaining) // 2
        right = SEGMENT - remaining - left
        padded = torch.nn.functional.pad(piece, (left, right)).unsqueeze(0)
        stems = _infer_segment(padded, request, torch)[..., left:left + remaining]
        weight = triangle[:remaining]
        output[..., start:start + remaining] += stems * weight
        weights_sum[start:start + remaining] += weight
        print(f"bridge_progress={index / len(offsets):.4f}", flush=True)
    output = output / weights_sum.clamp_min(1e-8)
    output = output * scale + mono.mean()
    if not torch.isfinite(output).all():
        raise RuntimeError("HTDemucs produced nonfinite samples")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for label, stem in zip(STEMS, output):
        destination = output_dir / f"{label}.wav"
        write_float32(destination, stem.numpy(), SAMPLE_RATE)
        paths[label] = destination
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--device", choices=("CPU", "GPU"), default="CPU")
    parser.add_argument("--precision", choices=("default", "fp32"), default="default")
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    for label, path in separate(args.input, args.output_dir, args.model_root,
                                args.device, args.precision, args.cache_dir).items():
        print(f"stem={label} path={path}", flush=True)


if __name__ == "__main__":
    main()
