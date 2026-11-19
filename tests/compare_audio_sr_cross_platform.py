"""Compare saved Windows and WSL AudioSR stages without running inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def metrics(left: np.ndarray, right: np.ndarray) -> dict:
    a, b = np.asarray(left), np.asarray(right)
    if a.shape != b.shape:
        return {"status": "shape_mismatch", "windows_shape": list(a.shape),
                "linux_shape": list(b.shape)}
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return {"status": "nonfinite", "shape": list(a.shape)}
    difference = a.astype(np.float64) - b.astype(np.float64)
    rmse = float(np.sqrt(np.mean(difference * difference)))
    reference = float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))
    return {"status": "compared", "shape": list(a.shape), "rmse": rmse,
            "relative_rmse": rmse / max(reference, 1e-12),
            "max_abs_difference": float(np.max(np.abs(difference))),
            "exact": bool(np.array_equal(a, b))}


def array(path: Path, key: str | None = None) -> np.ndarray | None:
    if not path.is_file():
        return None
    if key is None:
        return np.load(path, allow_pickle=False)
    with np.load(path, allow_pickle=False) as archive:
        return archive[key].copy() if key in archive else None


def windows_vocoder_mel(decoded: np.ndarray, lowpass: np.ndarray) -> np.ndarray:
    """Apply the Windows hybrid worker's low-band replacement for a like-for-like comparison."""
    import torch

    mel = torch.from_numpy(decoded.copy()).float()
    source = torch.from_numpy(lowpass.copy()).float()
    energy = torch.exp(source).sum(dim=0).cumsum(dim=0)
    total = float(energy[-1])
    cutoff = 256
    if np.isfinite(total) and total > 1e-12:
        threshold = total * .985
        for index in range(1, energy.numel() + 1):
            if float(energy[-index]) < threshold:
                cutoff = max(0, energy.numel() - index)
                break
    mel[:, :, :cutoff] = source[None, :, :cutoff]
    return mel.numpy()


def windows_stage_dir(root: Path, channel: int, index: int) -> Path | None:
    name = f"channel_{channel:02d}_chunk_{index:05d}"
    matches = sorted(root.glob(f"stage-reuse-*/{name}"))
    return matches[0] if len(matches) == 1 else None


def windows_hybrid_dir(root: Path, channel: int, index: int,
                       channels: int) -> Path:
    if channels == 1:
        candidate = root / f"chunk_{index:05d}.hybrid-vocoder"
        if candidate.is_dir():
            return candidate
    return root / f"channel_{channel:02d}.chunk_{index:05d}.hybrid-vocoder"


def windows_result(root: Path, channel: int, index: int,
                   channels: int) -> Path:
    if channels == 1:
        candidate = root / f"chunk_{index:05d}.npy"
        if candidate.is_file():
            return candidate
    return root / f"channel_{channel:02d}.chunk_{index:05d}.npy"


def compare(args: argparse.Namespace) -> dict:
    win = json.loads((args.windows_work / "run.json").read_text(encoding="utf-8"))
    linux = json.loads((args.linux_work / "run.json").read_text(encoding="utf-8"))
    expected = {"channels": win["channels"],
                "frames": win["chunk_samples"] // 480,
                "steps": win["steps"], "guidance": win["guidance"], "seed": win["seed"]}
    actual = {key: linux[key] for key in expected}
    if expected != actual or win["chunk_samples"] != 245_760 or win["overlap_samples"] != 4_800:
        raise ValueError(f"Settings or window geometry differ: Windows={expected}, Linux={actual}")
    if win.get("output_rms", "off") != linux["output_rms"]:
        raise ValueError("Output RMS policies differ")
    resampler_names = {"nearest_upper_1khz_v1": "nearest-upper-1khz",
                       "exact_rate_soxr_v1": "exact-rate-soxr"}
    if linux.get("conditioning_resampler") != resampler_names.get(
            win.get("conditioning_resampler")):
        raise ValueError("Conditioning resamplers differ")
    windows_input, wr = sf.read(args.windows_input, dtype="float32", always_2d=True)
    linux_input, lr = sf.read(args.linux_input, dtype="float32", always_2d=True)
    if win["samples"] != len(windows_input) or linux["samples"] != len(linux_input):
        raise ValueError("An input does not match its saved job manifest")
    if wr != lr or wr != 48_000 or (len(windows_input) != len(linux_input)
            and not args.allow_windows_prefix):
        raise ValueError("Input rate or length differs")
    if len(windows_input) < len(linux_input) or not np.array_equal(
            windows_input[:len(linux_input)], linux_input):
        raise ValueError("Windows and Linux inputs are not sample-identical at 48 kHz")
    if not args.allow_windows_prefix and win["samples"] != linux["samples"]:
        raise ValueError("Window counts or input lengths differ")
    count = int(linux["window_count"])
    rows = []
    for channel in range(expected["channels"]):
        for index in range(count):
            stage = windows_stage_dir(args.windows_work, channel, index)
            hybrid = windows_hybrid_dir(args.windows_work, channel, index,
                                        expected["channels"])
            ldir = args.linux_work / f"channel_{channel:02d}_window_{index:05d}"
            if not ldir.is_dir():
                raise FileNotFoundError(ldir)
            inputs = [
                ("prepared_mel", hybrid / "prepared.npz", "lowpass_mel",
                 ldir / "prepared.npz", "lowpass_mel"),
                ("lowpass_wave", hybrid / "prepared.npz", "lowpass_wave",
                 ldir / "prepared.npz", "lowpass_wave"),
                ("condition", stage / "condition.npy" if stage else Path("missing"), None,
                 ldir / "condition.npz", "cond"),
                ("ddim_final", stage / "steps" / f"step_{expected['steps']:03d}.npy"
                 if stage else Path("missing"), None,
                 ldir / f"ddim_step_{expected['steps']:03d}.npz", "sample"),
                ("decoded_mel", hybrid / "decoded.npz", "decoded",
                 ldir / "vae" / "directml_vae_decoded.npz", "decoded"),
                ("vocoder_wave", hybrid / "vocoder.npz", "waveform",
                 ldir / "vocoder.npz", "waveform"),
                ("window_output", windows_result(args.windows_work, channel, index,
                                                  expected["channels"]), None,
                 ldir / "result.npy", None),
            ]
            for name, wp, wk, lp, lk in inputs:
                a, b = array(wp, wk), array(lp, lk)
                row = {"stage": name, "channel": channel, "window": index,
                       "windows_path": str(wp), "linux_path": str(lp)}
                row.update({"status": "missing", "windows_exists": a is not None,
                            "linux_exists": b is not None} if a is None or b is None
                           else metrics(a, b))
                rows.append(row)
            raw = array(hybrid / "decoded.npz", "decoded")
            lowpass = array(hybrid / "prepared.npz", "lowpass_mel")
            conditioned = array(ldir / "decoded.npz", "decoded")
            row = {"stage": "vocoder_mel", "channel": channel, "window": index,
                   "windows_path": str(hybrid / "decoded.npz"),
                   "linux_path": str(ldir / "decoded.npz")}
            row.update({"status": "missing"} if any(value is None for value in
                        (raw, lowpass, conditioned)) else
                       metrics(windows_vocoder_mel(raw, lowpass), conditioned))
            rows.append(row)
    a, ar = sf.read(args.windows_output, dtype="float32", always_2d=True)
    b, br = sf.read(args.linux_output, dtype="float32", always_2d=True)
    if ar != br:
        raise ValueError("Final output sample rates differ")
    stable_samples = len(b) - (4_800 if args.allow_windows_prefix else 0)
    if stable_samples <= 0 or len(a) < stable_samples:
        raise ValueError("Not enough output samples for the stable-prefix comparison")
    output = {"settings": expected, "input_exact": True,
              "checkpoint_provenance": {
                  "windows_checkpoint": win.get("vocoder_checkpoint"),
                  "windows_size": win.get("vocoder_checkpoint_size"),
                  "linux_checkpoint": linux.get("checkpoint", {}).get("path"),
                  "linux_size": linux.get("checkpoint", {}).get("size"),
                  "hash_verified": False},
              "windows_source_prefix": bool(args.allow_windows_prefix),
              "stable_output_samples": stable_samples,
              "final_output": metrics(a[:stable_samples], b[:stable_samples]),
              "stages": rows}
    summary = {}
    for name in sorted({row["stage"] for row in rows}):
        selected = [row for row in rows if row["stage"] == name]
        compared = [row for row in selected if row["status"] == "compared"]
        summary[name] = {"compared": len(compared), "total": len(selected),
                         "max_relative_rmse": max((r["relative_rmse"] for r in compared),
                                                  default=None)}
    output["summary"] = summary
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("windows-work", "linux-work", "windows-input", "linux-input",
                "windows-output", "linux-output", "report"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--allow-windows-prefix", action="store_true",
                        help="Compare Linux excerpt against the matching prefix of a longer saved Windows job")
    args = parser.parse_args()
    result = compare(args)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "measured", "input_exact": result["input_exact"],
                      "final_output": result["final_output"],
                      "summary": result["summary"], "report": str(args.report)},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
