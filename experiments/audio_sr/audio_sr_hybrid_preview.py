"""Render a short PyTorch-vocoder preview through the bridge postprocessor.

This does not run any OpenVINO inference. It uses the same low-band restoration
that audio_sr_stage_probe.py applies after the OpenVINO vocoder.
"""

from __future__ import annotations
import experiment_paths

import argparse
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SAMPLE_RATE = 48_000
N_FFT = 2_048


def spectral_cutoff(stft: torch.Tensor, percentile: float = 0.985) -> int:
    """Same calculation as audio_sr_runner._spectral_cutoff."""
    energy = stft.abs().sum(dim=1).cumsum(dim=0)
    total = float(energy[-1])
    if not math.isfinite(total) or total <= 1e-12:
        return 1024
    threshold = total * percentile
    for index in range(1, energy.numel() + 1):
        if float(energy[-index]) < threshold:
            return max(0, energy.numel() - index)
    return 0


def postprocess_vocoder(waveform: torch.Tensor, lowpass_wave: torch.Tensor) -> torch.Tensor:
    """Mirror audio_sr_runner._postprocess_vocoder without importing OpenVINO."""
    out = waveform.reshape(-1).float()
    original = lowpass_wave.reshape(-1).float()
    if out.numel() != original.numel():
        size = min(out.numel(), original.numel())
        out, original = out[:size], original[:size]
    window = torch.hann_window(N_FFT, dtype=torch.float32)
    stft_in = torch.stft(original, N_FFT, N_FFT // 4, N_FFT, window,
                         center=True, pad_mode="constant", return_complex=True)
    stft_out = torch.stft(out, N_FFT, N_FFT // 4, N_FFT, window,
                          center=True, pad_mode="constant", return_complex=True)
    cutoff = max(1, min(spectral_cutoff(stft_in, 0.985), stft_in.shape[0] - 1))
    energy_in = stft_in[cutoff].abs().sum()
    energy_out = stft_out[cutoff].abs().sum().clamp_min(1e-12)
    ratio = torch.clamp(energy_in / energy_out, 0.8, 1.2)
    stft_out[:cutoff] = stft_in[:cutoff] / ratio
    out = torch.istft(stft_out, N_FFT, N_FFT // 4, N_FFT, window,
                      center=True, length=original.numel())
    peak = out.abs().max().clamp_min(1e-8)
    out = 0.5 * out / peak
    return out - out.mean()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=0,
                        help="Trim to this many samples after postprocessing (0 keeps all)")
    args = parser.parse_args()
    raw, rate = sf.read(args.raw, dtype="float32", always_2d=False)
    if rate != SAMPLE_RATE or raw.ndim != 1 or not np.isfinite(raw).all():
        raise ValueError("Raw vocoder audio must be finite mono 48 kHz")
    with np.load(args.prepared, allow_pickle=False) as data:
        lowpass = data["lowpass_wave"].copy()
    if not np.isfinite(lowpass).all():
        raise ValueError("Prepared low-pass audio contains NaN or infinity")
    print(f"raw_samples={raw.size} lowpass_samples={lowpass.size}", flush=True)
    torch.set_num_threads(2)
    with torch.inference_mode():
        result = postprocess_vocoder(
            torch.from_numpy(raw), torch.from_numpy(lowpass)
        )
    if args.samples:
        if args.samples < 1 or args.samples > result.numel():
            raise ValueError("Requested sample count is outside the output")
        result = result[:args.samples]
    result = result.numpy()
    if not np.isfinite(result).all():
        raise RuntimeError("Postprocessed audio contains NaN or infinity")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, result, SAMPLE_RATE, subtype="PCM_24")
    peak = float(np.max(np.abs(result)))
    rms = float(np.sqrt(np.mean(np.square(result))))
    print(f"output={args.output} samples={result.size} peak={peak:.6f} rms={rms:.6f}", flush=True)


if __name__ == "__main__":
    main()
