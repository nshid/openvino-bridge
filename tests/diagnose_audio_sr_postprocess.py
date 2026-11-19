"""Compare Torch and librosa window finishing on identical saved vocoder inputs.

Read-only: pass Windows and Linux per-window hybrid-vocoder folders.
"""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "effects/audio_sr"))
from linux_dml_backend import postprocess_vocoder_torch
from linux_dml_windows import assemble_windows, plan_windows


def torch_finish(waveform, lowpass):
    """The Windows worker's CPU Torch postprocess, isolated from OpenVINO imports."""
    import torch

    original = torch.from_numpy(lowpass)
    out = torch.from_numpy(waveform)
    window = torch.hann_window(2048, dtype=torch.float32)
    stft_in = torch.stft(original, 2048, 512, 2048, window, center=True,
                         pad_mode="constant", return_complex=True)
    stft_out = torch.stft(out, 2048, 512, 2048, window, center=True,
                          pad_mode="constant", return_complex=True)
    energy = stft_in.abs().sum(dim=1).cumsum(dim=0)
    threshold = float(energy[-1]) * .985
    cutoff = next((energy.numel() - i for i in range(1, energy.numel() + 1)
                   if float(energy[-i]) < threshold), 0)
    cutoff = max(1, min(cutoff, stft_in.shape[0] - 1))
    ratio = (stft_in[cutoff].abs().sum() /
             stft_out[cutoff].abs().sum().clamp_min(1e-12)).clamp(.8, 1.2)
    stft_out[:cutoff] = stft_in[:cutoff] / ratio
    result = torch.istft(stft_out, 2048, 512, 2048, window, center=True,
                          length=original.numel())
    peak = result.abs().max().clamp_min(1e-8)
    result = .5 * result / peak
    return (result - result.mean()).numpy(), {
        "cutoff": cutoff, "ratio": float(ratio),
        "pre_normalization_peak": float(peak)}


def compare(actual, candidate):
    delta = candidate.astype(np.float64) - actual.astype(np.float64)
    reference_rms = np.sqrt(np.mean(actual.astype(np.float64) ** 2))
    return {"relative_rmse": float(np.sqrt(np.mean(delta ** 2)) / reference_rms),
            "max_abs_difference": float(np.max(np.abs(delta))),
            "peak": float(np.max(np.abs(candidate))),
            "rms": float(np.sqrt(np.mean(candidate.astype(np.float64) ** 2)))}


def librosa_finish(waveform, lowpass):
    import librosa

    in_stft = librosa.stft(lowpass, pad_mode="constant")
    out_stft = librosa.stft(waveform, pad_mode="constant")
    energy = np.cumsum(np.abs(in_stft).sum(axis=1))
    threshold = energy[-1] * .985
    cutoff = next((len(energy) - i for i in range(1, len(energy) + 1)
                   if energy[-i] < threshold), 0)
    cutoff = max(1, min(cutoff, len(energy) - 1))
    ratio = np.clip(np.abs(in_stft[cutoff]).sum() /
                    max(np.abs(out_stft[cutoff]).sum(), 1e-12), .8, 1.2)
    out_stft[:cutoff] = in_stft[:cutoff] / ratio
    result = librosa.istft(out_stft, length=len(lowpass))
    peak = np.max(np.abs(result))
    result = (.5 * result / peak).astype(np.float32)
    result -= result.mean()
    return result, {"cutoff": int(cutoff), "ratio": float(ratio),
                    "pre_normalization_peak": float(peak)}


def inputs(folder):
    with np.load(folder / "prepared.npz", allow_pickle=False) as packed:
        lowpass = packed["lowpass_wave"].copy()
    with np.load(folder / "vocoder.npz", allow_pickle=False) as packed:
        waveform = packed["waveform"].reshape(-1).copy()[:len(lowpass)]
    return waveform, lowpass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows-folder", type=Path)
    parser.add_argument("--linux-folder", type=Path)
    parser.add_argument("--windows-result", type=Path)
    parser.add_argument("--linux-work", type=Path,
                        help="Optionally reassemble all saved Linux windows with Torch finishing")
    parser.add_argument("--source-wav", type=Path)
    parser.add_argument("--windows-output", type=Path)
    parser.add_argument("--write-preview", type=Path)
    parser.add_argument("--stable-samples", type=int,
                        help="Compare only the prefix unaffected by a different final tail")
    parser.add_argument("--output-rms-override", choices=("off", "intel-per-channel"),
                        help="Offline reassembly only; override the saved run's output RMS policy")
    args = parser.parse_args()
    if not args.linux_work and not all((args.windows_folder, args.linux_folder,
                                        args.windows_result)):
        parser.error("Provide --linux-work or all three single-window comparison paths")
    results = {}
    if all((args.windows_folder, args.linux_folder, args.windows_result)):
        actual = np.load(args.windows_result, allow_pickle=False)
        for label, folder in (("windows_inputs", args.windows_folder),
                              ("linux_inputs", args.linux_folder)):
            waveform, lowpass = inputs(folder)
            torch_result, torch_details = torch_finish(waveform, lowpass)
            backend_result = postprocess_vocoder_torch(waveform, lowpass)
            librosa_result, details = librosa_finish(waveform, lowpass)
            results[label] = {"torch_vs_windows": compare(actual, torch_result),
                              "librosa_vs_windows": compare(actual, librosa_result),
                              "librosa_vs_torch": compare(torch_result, librosa_result),
                              "backend_vs_torch": compare(torch_result, backend_result),
                              "torch_details": torch_details,
                              "librosa_details": details}
    if args.linux_work:
        if not args.source_wav or not args.windows_output:
            parser.error("Reassembly requires --source-wav and --windows-output")
        import soundfile as sf

        source, rate = sf.read(args.source_wav, dtype="float32", always_2d=True)
        windows_ref, windows_rate = sf.read(args.windows_output, dtype="float32",
                                             always_2d=True, frames=len(source))
        if rate != 48000 or windows_rate != rate or source.shape != windows_ref.shape:
            raise ValueError("Reference files must share 48 kHz stereo geometry")
        windows = plan_windows(len(source), 512)
        parts = []
        for channel in range(source.shape[1]):
            channel_parts = []
            for window in windows:
                folder = args.linux_work / f"channel_{channel:02d}_window_{window.index:05d}"
                waveform, lowpass = inputs(folder)
                channel_parts.append(postprocess_vocoder_torch(waveform, lowpass))
            parts.append(channel_parts)
        settings = json.loads((args.linux_work / "run.json").read_text(encoding="utf-8"))
        policy = args.output_rms_override or settings["output_rms"]
        assembled = assemble_windows(parts, windows, len(source),
                                     policy, source.T.copy()).T
        limit = args.stable_samples or len(source)
        results["reassembled"] = compare(windows_ref[:limit], assembled[:limit])
        results["reassembled"]["output_rms"] = policy
        if args.write_preview:
            sf.write(args.write_preview, assembled, rate, subtype="FLOAT")
            results["reassembled"]["audio"] = str(args.write_preview)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
