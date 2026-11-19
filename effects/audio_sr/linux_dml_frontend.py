"""Windows AudioSR conditioning front end for bounded Linux DirectML jobs."""

from __future__ import annotations

import math

import numpy as np

from audio_sr_condition_resample import exact_round_trip

RATE = 48_000
N_FFT = 2_048
HOP = 480
BUTTERWORTH_QS = (0.5097956, 0.6013449, 0.8999762, 2.5629154)


def mel_basis():
    import librosa
    import torch

    basis = librosa.filters.mel(sr=RATE, n_fft=N_FFT, n_mels=256,
                                fmin=20, fmax=24_000)
    if basis.shape != (256, 1025) or not np.isfinite(basis).all():
        raise ValueError("Invalid AudioSR mel basis")
    return torch.from_numpy(np.asarray(basis, dtype=np.float32).copy())


def magnitude_stft(wav):
    import torch

    pad = (N_FFT - HOP) // 2
    padded = torch.nn.functional.pad(wav[None, None], (pad, pad),
                                     mode="reflect")[0, 0]
    window = torch.hann_window(N_FFT, dtype=torch.float32)
    return torch.stft(padded, N_FFT, HOP, N_FFT, window,
                      center=False, normalized=False, onesided=True,
                      return_complex=True).abs().transpose(0, 1).contiguous()


def spectral_cutoff(stft):
    energy = stft.transpose(0, 1).abs().sum(dim=1).cumsum(dim=0)
    threshold = float(energy[-1]) * 0.985
    for i in range(1, energy.numel() + 1):
        if float(energy[-i]) < threshold:
            return max(0, energy.numel() - i)
    return 0


def butterworth_lowpass(wav, cutoff_hz):
    import torchaudio

    cutoff_hz = min(max(cutoff_hz, 20.0), RATE / 2 - 100.0)
    out = wav
    for q in BUTTERWORTH_QS:
        out = torchaudio.functional.lowpass_biquad(out, RATE, cutoff_hz, Q=q)
    out = out.flip(0)
    for q in BUTTERWORTH_QS:
        out = torchaudio.functional.lowpass_biquad(out, RATE, cutoff_hz, Q=q)
    return out.flip(0)


def prepare(source: np.ndarray, basis, resampler: str = "nearest-upper-1khz",
            valid_samples: int | None = None):
    """Return low-pass wave and mel matching the saved Windows bridge jobs.

    The rounded 1 kHz resampler is the saved-job setting. Exact-rate SoX is
    available for comparison with newer Windows bridge jobs.
    """
    import torch
    import torchaudio

    if source.ndim != 1 or len(source) % HOP or not np.isfinite(source).all():
        raise ValueError("Expected a finite full mono AudioSR window")
    valid = len(source) if valid_samples is None else valid_samples
    if not 1 <= valid <= len(source):
        raise ValueError("Invalid AudioSR window length")
    if tuple(basis.shape) != (256, 1025):
        raise ValueError("Expected [256, 1025] AudioSR mel basis")
    if resampler not in ("nearest-upper-1khz", "exact-rate-soxr"):
        raise ValueError(f"Unsupported conditioning resampler: {resampler}")
    wav = torch.from_numpy(source[:valid].copy()).float()
    wav = wav - wav.mean()
    wav = wav / (wav.abs().max() + 1e-8) * 0.5
    if valid < len(source):
        wav = torch.nn.functional.pad(wav, (0, len(source) - valid))
    cutoff_bin = spectral_cutoff(magnitude_stft(wav))
    cutoff_hz = cutoff_bin / 1024.0 * 24_000.0
    if cutoff_hz < 1_000:
        cutoff_hz = 24_000.0
    target_rate = max(2_000, min(RATE, int(2.0 * cutoff_hz)))
    if resampler == "nearest-upper-1khz":
        target_rate = min(RATE, math.ceil(target_rate / 1_000) * 1_000)
    first = butterworth_lowpass(wav, cutoff_hz)
    if target_rate == RATE:
        up = first
    elif resampler == "nearest-upper-1khz":
        down = torchaudio.functional.resample(first, RATE, target_rate)
        up = torchaudio.functional.resample(down, target_rate, RATE)
    else:
        up = torch.from_numpy(exact_round_trip(first.contiguous().numpy(), target_rate))
    lowpass = butterworth_lowpass(up, cutoff_hz)
    if lowpass.numel() > wav.numel():
        lowpass = lowpass[:wav.numel()]
    elif lowpass.numel() < wav.numel():
        lowpass = torch.nn.functional.pad(lowpass, (0, wav.numel() - lowpass.numel()))
    spec = magnitude_stft(lowpass)
    mel = torch.log(torch.clamp(basis @ spec.transpose(0, 1),
                                min=1e-5)).transpose(0, 1).contiguous()
    return lowpass.contiguous().numpy(), mel.numpy(), target_rate
