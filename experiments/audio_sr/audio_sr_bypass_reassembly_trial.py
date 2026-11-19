"""Isolated AudioSR silence-bypass A/B from saved windows; never modify checkpoints.

This models a future pre-inference source bypass by replacing selected complete
model-window outputs during the runner's normal overlap assembly. It cannot
measure saved compute time or validate the policy for every recording.
"""
import experiment_paths

import argparse
import json
from pathlib import Path
import struct

import numpy as np

from denseunet_noise_probe import read_wav_selection, write_pcm24_wav
from audio_sr_silence_policy import classify_windows, centered_peak


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    with path.open("rb") as handle:
        header = handle.read(12)
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
            raise ValueError(f"Expected RIFF WAV: {path}")
        fmt = None
        data_bytes = None
        while True:
            chunk = handle.read(8)
            if not chunk:
                break
            kind, size = struct.unpack("<4sI", chunk)
            if kind == b"fmt ":
                fmt = handle.read(min(size, 40))
            elif kind == b"data":
                data_bytes = size
            if fmt is not None and data_bytes is not None:
                break
            handle.seek(size - (min(size, 40) if kind == b"fmt " else 0)
                        + size % 2, 1)
    if fmt is None or data_bytes is None or len(fmt) < 16:
        raise ValueError(f"Missing WAV format or data: {path}")
    _, _, rate, _, block_align, _ = struct.unpack("<HHIIHH", fmt[:16])
    frames = data_bytes // block_align
    parts = []
    for first in range(0, frames, 5 * rate):
        length = min(5 * rate, frames - first)
        part, part_rate = read_wav_selection(path, first / rate, length / rate)
        if part_rate != rate:
            raise ValueError(f"Sample rate changed while reading {path}")
        parts.append(part)
    return np.concatenate(parts), rate


def window_starts(frames: int, chunk_samples: int, overlap: int) -> list[int]:
    if frames <= 0 or not 0 < overlap < chunk_samples:
        raise ValueError("Invalid window geometry")
    starts = [0]
    while starts[-1] + chunk_samples < frames:
        starts.append(starts[-1] + chunk_samples - overlap)
    return starts


def reassemble(source: np.ndarray, chunks: list[list[np.ndarray]], starts: list[int],
               overlap: int, bypass: set[int]) -> np.ndarray:
    if len(chunks) != source.shape[1] or any(len(group) != len(starts) for group in chunks):
        raise ValueError("Saved chunks do not match source channels/windows")
    output = np.zeros((len(source), source.shape[1]), dtype=np.float32)
    weights = np.zeros(len(source), dtype=np.float32)
    for index, start in enumerate(starts):
        end = min(start + len(chunks[0][index]), len(source))
        length = end - start
        weight = np.ones(length, dtype=np.float32)
        fade = min(overlap, length)
        if index:
            weight[:fade] = np.linspace(0, 1, fade, dtype=np.float32)
        if index + 1 < len(starts):
            weight[-fade:] = np.minimum(weight[-fade:],
                                        np.linspace(1, 0, fade, dtype=np.float32))
        for channel, group in enumerate(chunks):
            if len(group[index]) != length:
                raise ValueError(f"Wrong chunk length: channel={channel} index={index}")
            value = source[start:end, channel] if index in bypass else group[index]
            output[start:end, channel] += value * weight
        weights[start:end] += weight
    return output / np.maximum(weights[:, None], 1e-8)


def _stats(audio: np.ndarray) -> dict:
    return {"peak": np.max(np.abs(audio), axis=0).tolist(),
            "rms": np.sqrt(np.mean(audio.astype(np.float64) ** 2, axis=0)).tolist()}


def run(source_path: Path, output_path: Path, work_dir: Path,
        target: Path, clip_start: float | None, clip_end: float | None) -> dict:
    if target.exists():
        raise FileExistsError(f"Use a fresh output directory: {target}")
    manifest = json.loads((work_dir / "run.json").read_text(encoding="utf-8"))
    source, rate = load_wav(source_path)
    current, current_rate = load_wav(output_path)
    if rate != current_rate or rate != manifest["sample_rate"] or source.shape != current.shape:
        raise ValueError("Source, saved output, and checkpoint metadata differ")
    if source.shape != (manifest["samples"], manifest["channels"]):
        raise ValueError("Source shape differs from checkpoint manifest")
    starts = window_starts(len(source), manifest["chunk_samples"], manifest["overlap_samples"])
    chunks = [[np.load(work_dir / (f"channel_{channel:02d}.chunk_{index:05d}.npy"
                                   if source.shape[1] == 2 else f"chunk_{index:05d}.npy"))
               for index in range(len(starts))] for channel in range(source.shape[1])]
    baseline = reassemble(source, chunks, starts, manifest["overlap_samples"], set())
    baseline_error = baseline.astype(np.float64) - current.astype(np.float64)
    max_error = float(np.max(np.abs(baseline_error)))
    if max_error > 2 / (2 ** 23):
        raise RuntimeError(f"Saved-output reassembly differs; trial invalid: max_abs={max_error}")
    decisions = classify_windows(source, starts, manifest["chunk_samples"], rate)
    bypass = {row["index"] for row in decisions if row["decision"] != "process_normally"}
    if not bypass:
        raise RuntimeError("No window qualified for the isolated bypass")
    candidate = reassemble(source, chunks, starts, manifest["overlap_samples"], bypass)
    duration = len(source) / rate
    begin = 0.0 if clip_start is None and duration <= 20 else (max(0, duration - 5)
             if clip_start is None else clip_start)
    finish = duration if clip_end is None else clip_end
    if not 0 <= begin < finish <= duration:
        raise ValueError("Invalid listening clip interval")
    first, last = round(begin * rate), round(finish * rate)
    target.mkdir(parents=True, exist_ok=False)
    paths = {}
    for name, audio in (("source", source), ("current_sr", current),
                        ("bypass_trial", candidate)):
        path = target / f"{name}.wav"
        write_pcm24_wav(path, audio[first:last], rate)
        paths[name] = str(path.resolve())
    checks = []
    for index in sorted(bypass):
        start = starts[index]
        end = min(start + manifest["chunk_samples"], len(source))
        core_start = min(start + (manifest["overlap_samples"] if index else 0), end)
        core_end = max(core_start, end - (manifest["overlap_samples"]
                                           if index + 1 < len(starts) else 0))
        checks.append({"index": index, "core_seconds": [core_start / rate, core_end / rate],
                       "input": _stats(source[core_start:core_end]),
                       "current_sr": _stats(current[core_start:core_end]),
                       "bypass_trial": _stats(candidate[core_start:core_end])})
    report = {"status": "isolated_reassembly", "production_modified": False,
              "source": str(source_path), "saved_output": str(output_path),
              "work_dir": str(work_dir), "steps": manifest["steps"],
              "baseline_reassembly_max_abs_difference": max_error,
              "baseline_reassembly_rmse": float(np.sqrt(np.mean(baseline_error ** 2))),
              "decisions": decisions, "bypassed_windows": sorted(bypass),
              "window_core_checks": checks, "clip_seconds": [begin, finish],
              "audio": paths,
              "note": "Checkpoint reassembly counterfactual only; not a model rerun or installed fix"}
    (target / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--saved-output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--clip-start", type=float)
    parser.add_argument("--clip-end", type=float)
    args = parser.parse_args()
    work = args.work_dir or args.saved_output.with_name(args.saved_output.name + ".audiosr-work")
    result = run(args.source, args.saved_output, work, args.output_dir,
                 args.clip_start, args.clip_end)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
