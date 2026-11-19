"""Rebuild the Windows AudioSR front end for one saved Linux window.

This is a read-only, CPU-only diagnostic. It compares the Windows-style
conditioning waveform and mel with checkpoints from both backends.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "effects" / "audio_sr"))
from audio_sr_condition_resample import exact_round_trip  # noqa: E402
from linux_dml_frontend import mel_basis as generated_mel_basis  # noqa: E402
from linux_dml_frontend import prepare as backend_prepare  # noqa: E402

RATE = 48_000
N_FFT = 2_048
HOP = 480
QS = (0.5097956, 0.6013449, 0.8999762, 2.5629154)


def measure(reference: np.ndarray, actual: np.ndarray) -> dict:
    if reference.shape != actual.shape:
        return {"status": "shape_mismatch", "reference": list(reference.shape),
                "actual": list(actual.shape)}
    error = reference.astype(np.float64) - actual.astype(np.float64)
    rmse = float(np.sqrt(np.mean(error * error)))
    scale = float(np.sqrt(np.mean(reference.astype(np.float64) ** 2)))
    return {"status": "compared", "rmse": rmse,
            "relative_rmse": rmse / max(scale, 1e-12),
            "max_abs_difference": float(np.max(np.abs(error)))}


def stft(wav: torch.Tensor) -> torch.Tensor:
    pad = (N_FFT - HOP) // 2
    value = torch.nn.functional.pad(wav[None, None], (pad, pad),
                                    mode="reflect")[0, 0]
    window = torch.hann_window(N_FFT, dtype=torch.float32)
    return torch.stft(value, N_FFT, HOP, N_FFT, window, center=False,
                      normalized=False, onesided=True,
                      return_complex=True).abs().transpose(0, 1).contiguous()


def cutoff(stft_frames: torch.Tensor) -> int:
    energy = stft_frames.transpose(0, 1).abs().sum(dim=1).cumsum(dim=0)
    threshold = float(energy[-1]) * 0.985
    for i in range(1, energy.numel() + 1):
        if float(energy[-i]) < threshold:
            return max(0, energy.numel() - i)
    return 0


def lowpass(wav: torch.Tensor, cutoff_hz: float) -> torch.Tensor:
    hz = min(max(cutoff_hz, 20.0), RATE / 2 - 100.0)
    out = wav
    for q in QS:
        out = torchaudio.functional.lowpass_biquad(out, RATE, hz, Q=q)
    out = out.flip(0)
    for q in QS:
        out = torchaudio.functional.lowpass_biquad(out, RATE, hz, Q=q)
    return out.flip(0)


def reconstruct(source: np.ndarray, basis: np.ndarray,
                resampler: str) -> tuple[np.ndarray, np.ndarray, int]:
    if source.ndim != 1 or len(source) % HOP or not np.isfinite(source).all():
        raise ValueError("Expected a finite full mono AudioSR window")
    if basis.shape != (256, 1025):
        raise ValueError("Expected the Intel [256, 1025] mel basis")
    wav = torch.from_numpy(source.copy()).float()
    wav = wav - wav.mean()
    wav = wav / (wav.abs().max() + 1e-8) * 0.5
    cutoff_bin = cutoff(stft(wav))
    hz = cutoff_bin / 1024.0 * 24_000.0
    if hz < 1_000:
        hz = 24_000.0
    target_rate = max(2_000, min(RATE, int(2.0 * hz)))
    if resampler == "nearest-upper-1khz":
        target_rate = min(RATE, math.ceil(target_rate / 1_000) * 1_000)
    first = lowpass(wav, hz)
    if target_rate == RATE:
        up = first
    elif resampler == "nearest-upper-1khz":
        down = torchaudio.functional.resample(first, RATE, target_rate)
        up = torchaudio.functional.resample(down, target_rate, RATE)
    else:
        up = torch.from_numpy(exact_round_trip(first.contiguous().numpy(), target_rate))
    filtered = lowpass(up, hz)
    if filtered.numel() > wav.numel():
        filtered = filtered[:wav.numel()]
    elif filtered.numel() < wav.numel():
        filtered = torch.nn.functional.pad(filtered, (0, wav.numel() - filtered.numel()))
    spec = stft(filtered)
    mel = torch.log(torch.clamp(torch.from_numpy(basis.copy()) @ spec.transpose(0, 1),
                                min=1e-5)).transpose(0, 1).contiguous()
    return filtered.numpy(), mel.numpy(), target_rate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linux-window", type=Path)
    parser.add_argument("--source-wav", type=Path)
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--window-start", type=int, default=0)
    parser.add_argument("--windows-prepared", type=Path, required=True)
    parser.add_argument("--mel-basis", type=Path, required=True)
    parser.add_argument("--resampler", choices=("nearest-upper-1khz", "exact-rate-soxr"),
                        default="nearest-upper-1khz")
    parser.add_argument("--use-backend", action="store_true",
                        help="Check the production Linux preparation module")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if bool(args.linux_window) == bool(args.source_wav):
        parser.error("Provide exactly one of --linux-window or --source-wav")
    if args.source_wav:
        import soundfile as sf
        audio, rate = sf.read(args.source_wav, dtype="float32", always_2d=True)
        if rate != RATE or not 0 <= args.channel < audio.shape[1]:
            parser.error("Expected 48 kHz audio and an existing channel")
        source = np.zeros(245_760, dtype=np.float32)
        segment = audio[args.window_start:args.window_start + len(source), args.channel]
        source[:len(segment)] = segment
    else:
        source = np.load(args.linux_window / "source.npy", allow_pickle=False)
    basis = np.fromfile(args.mel_basis, dtype="<f4").reshape(256, 1025)
    backend_basis = generated_mel_basis() if args.use_backend else None
    generated_basis = backend_basis.numpy() if backend_basis is not None else None
    wave, mel, target_rate = (backend_prepare(source, backend_basis,
                                             args.resampler) if args.use_backend else
                              reconstruct(source, basis, args.resampler))
    with np.load(args.windows_prepared, allow_pickle=False) as archive:
        win_wave = archive["lowpass_wave"].copy()
        win_mel = archive["lowpass_mel"].copy()
    report = {"target_rate": target_rate, "resampler": args.resampler,
              "implementation": "linux-backend" if args.use_backend else "independent-reconstruction",
              "windows_rebuilt_wave": measure(win_wave, wave),
              "windows_rebuilt_mel": measure(win_mel, mel)}
    if generated_basis is not None:
        report["mel_basis_exact"] = bool(np.array_equal(generated_basis, basis))
    if args.linux_window:
        with np.load(args.linux_window / "prepared.npz", allow_pickle=False) as archive:
            linux_wave = archive["lowpass_wave"].copy()
            linux_mel = archive["lowpass_mel"].copy()
        report["windows_linux_wave"] = measure(win_wave, linux_wave)
        report["windows_linux_mel"] = measure(win_mel, linux_mel)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
