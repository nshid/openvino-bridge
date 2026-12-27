# SPDX-License-Identifier: GPL-3.0-only
"""OpenVINO DeepFilterNet3 worker following Intel's Audacity 3 signal path.

This worker is separate from the Audacity adapter so the DSP and model outputs
can be checked on a WAV before the effect is registered in Audacity 4.
Signal path adapted from Intel's GPL-3.0-only OpenVINO Audacity plugin.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np

from denseunet_noise_probe import read_wav_selection


RATE = 48_000
FFT = 960
HOP = 480
HOPS = 3002
CHUNK = (HOPS - 2) * HOP
OVERLAP = 10 * RATE
DF_BINS = 96
ERB_WIDTHS = (2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
              5, 5, 7, 7, 8, 10, 12, 13, 15, 18, 20, 24, 28,
              31, 37, 42, 50, 56, 67)


MODEL_VARIANTS = ("deepfilternet2", "deepfilternet3")


def require_models(model_root: Path, variant: str = "deepfilternet3") -> Path:
    if variant not in MODEL_VARIANTS:
        raise ValueError(f"Unsupported DeepFilterNet variant: {variant}")
    folder = model_root / variant
    for name in ("enc", "erb_dec", "df_dec"):
        for suffix in (".xml", ".bin"):
            if not (folder / (name + suffix)).is_file():
                raise FileNotFoundError(folder / (name + suffix))
    return folder


def segment_bounds(frames: int):
    """Intel's 30-second model window with 10-second output crossfade."""
    if frames <= 0:
        raise ValueError("Input must contain audio")
    cursor = 0
    while cursor < frames:
        if cursor:
            cursor -= OVERLAP
        count = min(frames - cursor, CHUNK)
        yield cursor, count
        cursor += CHUNK


def write_float32_wav(path: Path, audio: np.ndarray, rate: int):
    """Preserve Intel's float samples without a new clipping stage."""
    channels = audio.shape[1]
    payload = np.asarray(audio, dtype="<f4", order="C").tobytes()
    if len(payload) > 0xFFFFFFFF - 36 or channels not in (1, 2):
        raise ValueError("Output WAV exceeds the supported size or channels")
    with path.open("xb") as stream:
        stream.write(b"RIFF" + struct.pack("<I", 36 + len(payload)) + b"WAVE")
        stream.write(b"fmt " + struct.pack("<IHHIIHH", 16, 3, channels, rate,
                                            rate * channels * 4, channels * 4, 32))
        stream.write(b"data" + struct.pack("<I", len(payload)))
        stream.write(payload)


def vorbis_window(torch):
    phase = torch.sin(0.5 * math.pi * (torch.arange(FFT) + 0.5) / (FFT / 2))
    return torch.sin(0.5 * math.pi * phase.square())


def analysis(torch, audio):
    """Frame analysis with the same one-hop prior state as Intel's C++ path."""
    window = vorbis_window(torch)
    previous = torch.zeros(HOP, dtype=torch.float32)
    framed = torch.cat((previous, audio)).unfold(0, FFT, HOP)
    return torch.fft.rfft(framed * window, dim=-1) / FFT


def features(torch, spectrum):
    if sum(ERB_WIDTHS) != FFT // 2 + 1:
        raise RuntimeError("ERB partition does not cover the spectrum")
    power = spectrum.real.square() + spectrum.imag.square()
    bands = torch.stack(tuple(part.mean(-1) for part in power.split(ERB_WIDTHS, dim=-1)), dim=-1)
    bands = 10 * torch.log10(bands + 1e-10)
    erb_state = torch.linspace(-60.0, -90.0, len(ERB_WIDTHS))
    unit_state = torch.linspace(0.001, 0.0001, DF_BINS)
    erb_steps = []
    spec_steps = []
    for t in range(spectrum.shape[0]):
        erb_state = torch.lerp(bands[t], erb_state, 0.99)
        erb_steps.append((bands[t] - erb_state) / 40.0)
        unit_state = torch.lerp(spectrum[t, :DF_BINS].abs(), unit_state, 0.99)
        spec_steps.append(spectrum[t, :DF_BINS] / unit_state.sqrt())
    erb = torch.stack(erb_steps)[None, None]
    spec = torch.view_as_real(torch.stack(spec_steps))[None, None]
    spec = spec.squeeze(1).permute(0, 3, 1, 2)
    # Intel's feature pad drops two leading frames and pads two trailing frames.
    erb = torch.cat((erb[:, :, 2:], torch.zeros_like(erb[:, :, :2])), dim=2)
    spec = torch.cat((spec[:, :, 2:], torch.zeros_like(spec[:, :, :2])), dim=2)
    return erb.contiguous().numpy(), spec.contiguous().numpy()


def apply_masks(torch, spectrum, mask, coefficients, post_filter=False,
                attenuation_db=None, variant="deepfilternet3", alpha=None):
    """ERB mask above 96 bins, complex DF filter below 96 bins."""
    original = spectrum[None, None]
    expanded_mask = torch.repeat_interleave(torch.from_numpy(mask.copy()),
                                            torch.tensor(ERB_WIDTHS), dim=-1)
    masked = original * expanded_mask
    coefs = torch.from_numpy(coefficients.copy()).reshape(1, HOPS, DF_BINS, 5, 2)
    coefs = torch.view_as_complex(coefs).permute(0, 3, 1, 2)[:, None]
    # DeepFilterNet2 filters the ERB-masked spectrum and mixes it with the
    # masked signal using its learned alpha. DeepFilterNet3 filters the raw
    # spectrum before replacing its low bins. The two paths are not equivalent.
    filter_input = masked if variant == "deepfilternet2" else original
    padded = torch.cat((torch.zeros_like(filter_input[:, :, :2]), filter_input,
                        torch.zeros_like(filter_input[:, :, :2])), dim=2)
    low = padded.unfold(2, 5, 1)[:, :, :, :DF_BINS]
    filtered = torch.einsum("...tfn,...ntf->...tf", low, coefs)
    enhanced = masked.clone()
    if variant == "deepfilternet2":
        if alpha is None or alpha.shape != (1, HOPS, 1):
            raise RuntimeError("DeepFilterNet2 alpha output is missing or malformed")
        weights = torch.from_numpy(alpha.copy()).reshape(1, 1, HOPS, 1)
        enhanced[:, :, :, :DF_BINS] = (filtered * weights
                                      + masked[:, :, :, :DF_BINS] * (1 - weights))
    else:
        enhanced[:, :, :, :DF_BINS] = filtered
    if post_filter:
        epsilon = 1e-12
        ratio = (enhanced.abs() / (original.abs() + epsilon)).clamp(epsilon, 1)
        sine = (ratio * torch.sin(math.pi * ratio / 2)).clamp_min(epsilon)
        gain = 1.02 / (1 + 0.02 * (ratio / sine).square())
        enhanced *= gain
    if attenuation_db is not None and abs(attenuation_db) > 0:
        gain = 10 ** (-abs(attenuation_db) / 20)
        enhanced = torch.lerp(enhanced, original, gain)
    return enhanced[0, 0]


def synthesis(torch, spectrum, original_frames):
    window = vorbis_window(torch)
    frames = torch.fft.irfft(spectrum, n=FFT, dim=-1, norm="forward") * window
    previous = torch.cat((torch.zeros_like(frames[:1, HOP:]), frames[:-1, HOP:]), dim=0)
    result = (frames[:, :HOP] + previous).reshape(-1)
    return result[FFT - HOP:FFT - HOP + original_frames]


class DF3Model:
    def __init__(self, folder: Path, device: str):
        import openvino as ov

        core = ov.Core()
        self.requests = {}
        for name in ("enc", "erb_dec", "df_dec"):
            model = core.read_model(str(folder / (name + ".xml")))
            self.requests[name] = core.compile_model(model, device).create_infer_request()

    def infer(self, erb, spec):
        enc = self.requests["enc"]
        enc.infer({"feat_erb": erb, "feat_spec": spec})
        outputs = {name: enc.get_tensor(name).data.copy() for name in
                   ("emb", "e0", "e1", "e2", "e3", "c0")}
        erb_dec = self.requests["erb_dec"]
        erb_dec.infer({name: outputs[name] for name in ("emb", "e0", "e1", "e2", "e3")})
        df_dec = self.requests["df_dec"]
        df_dec.infer({name: outputs[name] for name in ("emb", "c0")})
        return (erb_dec.get_tensor("m").data.copy(),
                df_dec.get_tensor("coefs").data.copy(),
                df_dec.get_output_tensor(1).data.copy())


def process_channel(torch, model: DF3Model, input_channel: np.ndarray,
                    progress=None, post_filter=False, attenuation_db=None,
                    variant="deepfilternet3"):
    total = len(input_channel)
    result = np.empty(total, dtype=np.float32)
    bounds = list(segment_bounds(total))
    for index, (start, count) in enumerate(bounds):
        chunk = np.zeros(CHUNK + FFT, dtype=np.float32)
        chunk[:count] = input_channel[start:start + count]
        spectrum = analysis(torch, torch.from_numpy(chunk))
        if spectrum.shape != (HOPS, FFT // 2 + 1):
            raise RuntimeError("Unexpected DF3 analysis shape")
        erb, spec = features(torch, spectrum)
        mask, coefficients, alpha = model.infer(erb, spec)
        enhanced = apply_masks(torch, spectrum, mask, coefficients, post_filter,
                               attenuation_db, variant, alpha)
        output = synthesis(torch, enhanced, CHUNK).numpy()[:count]
        if not np.isfinite(output).all():
            raise RuntimeError("DeepFilterNet3 returned non-finite audio")
        if index:
            overlap = min(OVERLAP, count)
            fade = np.linspace(0, 1, overlap, dtype=np.float32)
            result[start:start + overlap] = (result[start:start + overlap] * (1 - fade)
                                             + output[:overlap] * fade)
            result[start + overlap:start + count] = output[overlap:]
        else:
            result[start:start + count] = output
        if progress:
            progress(index + 1, len(bounds))
    return result


def run(source: Path, output: Path, model_root: Path, device: str,
        post_filter=False, attenuation_db=None, variant="deepfilternet3"):
    import torch
    import torchaudio.functional

    if source.resolve() == output.resolve() or output.exists():
        raise ValueError("Output must be a new file, distinct from input")
    folder = require_models(model_root, variant)
    audio, rate = read_wav_selection(source, 0.0, None, max_seconds=None)
    if not np.isfinite(audio).all():
        raise ValueError("Input contains non-finite audio")
    started = time.monotonic()
    model = DF3Model(folder, device)
    outputs = []
    for channel in range(audio.shape[1]):
        samples = torch.from_numpy(audio[:, channel].copy())
        if rate != RATE:
            samples = torchaudio.functional.resample(samples, rate, RATE)
        def progress(done, count):
            print(f"stage={variant} channel={channel + 1}/{audio.shape[1]} "
                  f"segment={done}/{count} bridge_progress="
                  f"{(channel + done / count) / audio.shape[1]:.4f}", flush=True)
        clean = process_channel(torch, model, samples.numpy(), progress,
                                post_filter, attenuation_db, variant)
        result = torch.from_numpy(clean)
        if rate != RATE:
            result = torchaudio.functional.resample(result, RATE, rate)
        outputs.append(result.numpy())
    frames = len(audio)
    aligned = np.stack([np.pad(channel[:frames], (0, max(0, frames - len(channel))))
                        for channel in outputs], axis=1)
    if not np.isfinite(aligned).all():
        raise RuntimeError("Output contains non-finite audio")
    write_float32_wav(output, aligned, rate)
    return {"frames": frames, "rate": rate, "channels": audio.shape[1],
            "model_variant": variant,
            "device": device, "elapsed_seconds": round(time.monotonic() - started, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--model-variant", choices=MODEL_VARIANTS, default="deepfilternet3")
    parser.add_argument("--post-filter", action="store_true")
    parser.add_argument("--attenuation-db", type=float)
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output, args.model_root, args.device,
                         args.post_filter, args.attenuation_db, args.model_variant)), flush=True)


if __name__ == "__main__":
    main()
