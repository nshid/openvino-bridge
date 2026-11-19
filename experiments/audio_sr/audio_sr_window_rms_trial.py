"""Offline Intel-style window RMS A/B from completed AudioSR checkpoints.

This deliberately changes no inference, checkpoints, or installed effect.
"""
import experiment_paths

import argparse
import json
from pathlib import Path

import numpy as np

from audio_sr_bypass_reassembly_trial import load_wav, reassemble, window_starts
from audio_sr_silence_policy import classify_windows, limit_quiet_output
from denseunet_noise_probe import write_pcm24_wav


def _rms(values: np.ndarray) -> float:
    samples = values.astype(np.float64)
    return float(np.sqrt(np.mean(samples * samples)))


def match_window_rms(source: np.ndarray, processed: np.ndarray,
                     linked: bool, peak_limit: float = 0.99) -> tuple[np.ndarray, dict]:
    """Match source RMS per window; constrain gain to avoid PCM clipping.

    Intel's Audacity effect uses a separate input/output RMS ratio for each
    channel and applies it before crossfading. The linked arm applies one ratio
    to both channels, preserving their relative levels. The peak guard is our
    trial-only safety addition, not part of Intel's published implementation.
    """
    if (source.shape != processed.shape or source.ndim != 2 or not len(source)
            or source.shape[1] not in (1, 2) or not 0 < peak_limit < 1):
        raise ValueError("Expected matching nonempty mono/stereo windows")
    if not np.isfinite(source).all() or not np.isfinite(processed).all():
        raise ValueError("Non-finite window samples")
    channels = source.shape[1]
    input_rms = [_rms(source[:, channel]) for channel in range(channels)]
    output_rms = [_rms(processed[:, channel]) for channel in range(channels)]
    if linked:
        input_joint = _rms(source)
        output_joint = _rms(processed)
        ratio = input_joint / output_joint if output_joint > 1e-12 else 1.0
        limit = (peak_limit / float(np.max(np.abs(processed)))
                 if np.any(processed) else 1.0)
        applied = min(ratio, limit)
        ratios = [ratio] * channels
        gains = [applied] * channels
    else:
        ratios = [before / after if after > 1e-12 else 1.0
                  for before, after in zip(input_rms, output_rms)]
        gains = [min(ratio, peak_limit / float(np.max(np.abs(processed[:, channel]))))
                 if np.any(processed[:, channel]) else ratio
                 for channel, ratio in enumerate(ratios)]
    scaled = processed * np.asarray(gains, dtype=np.float32)[None, :]
    return scaled.astype(np.float32, copy=False), {
        "input_rms": input_rms,
        "processed_rms": output_rms,
        "requested_gain": ratios,
        "applied_gain": gains,
        "peak_guarded": [gain < ratio - 1e-9
                         for gain, ratio in zip(gains, ratios)],
    }


def guarded_linked_window(source: np.ndarray, processed: np.ndarray,
                          excess_ratio: float = 1.25) -> tuple[np.ndarray, dict]:
    """Attenuate only material whose whole-window output RMS rises materially.

    The pre-inference bypass is handled by the caller. The single linked gain
    cannot alter stereo balance, and never boosts an already-quiet output.
    """
    if (source.shape != processed.shape or source.ndim != 2 or not len(source)
            or source.shape[1] not in (1, 2) or excess_ratio <= 1):
        raise ValueError("Expected matching mono/stereo windows and threshold > 1")
    if not np.isfinite(source).all() or not np.isfinite(processed).all():
        raise ValueError("Non-finite window samples")
    input_rms = _rms(source)
    output_rms = _rms(processed)
    if input_rms <= 1e-12 or output_rms <= excess_ratio * input_rms:
        gain = 1.0
    else:
        gain = input_rms / output_rms
    return (processed * np.float32(gain)).astype(np.float32, copy=False), {
        "input_linked_rms": input_rms,
        "processed_linked_rms": output_rms,
        "output_over_input_rms": output_rms / max(input_rms, 1e-12),
        "applied_gain": gain,
        "attenuated": gain < 1,
    }


def _region_stats(audio: np.ndarray, first: int, last: int) -> dict:
    piece = audio[first:last]
    return {"rms": _rms(piece), "peak": float(np.max(np.abs(piece)))}


def run(source_path: Path, saved_path: Path, work_dir: Path,
        target: Path, blend_path: Path | None = None,
        regions: list[tuple[float, float]] | None = None,
        preview: tuple[float, float] | None = None) -> dict:
    if target.exists():
        raise FileExistsError(f"Use a fresh output directory: {target}")
    manifest = json.loads((work_dir / "run.json").read_text(encoding="utf-8"))
    source, rate = load_wav(source_path)
    saved, saved_rate = load_wav(saved_path)
    if (rate != saved_rate or rate != manifest["sample_rate"]
            or source.shape != saved.shape
            or source.shape != (manifest["samples"], manifest["channels"])):
        raise ValueError("Source, saved WAV, and checkpoint metadata do not match")
    starts = window_starts(len(source), manifest["chunk_samples"],
                           manifest["overlap_samples"])
    channels = source.shape[1]
    chunks = [[np.load(work_dir / (f"channel_{channel:02d}.chunk_{index:05d}.npy"
                                   if channels == 2 else f"chunk_{index:05d}.npy"),
                       allow_pickle=False).astype(np.float32)
               for index in range(len(starts))] for channel in range(channels)]
    baseline = reassemble(source, chunks, starts, manifest["overlap_samples"], set())
    max_error = float(np.max(np.abs(baseline - saved)))
    if max_error > 2 / (2 ** 23):
        raise RuntimeError(f"Saved-window reconstruction differs: {max_error}")
    candidates = {}
    windows = {"intel_per_channel": [], "linked": [], "guarded_linked": []}
    for name, linked in (("intel_per_channel", False), ("linked", True)):
        scaled = [[] for _ in range(channels)]
        for index, start in enumerate(starts):
            length = len(chunks[0][index])
            raw = np.stack([chunks[channel][index] for channel in range(channels)],
                           axis=1)
            value, detail = match_window_rms(source[start:start + length], raw, linked)
            detail.update({"index": index, "start_seconds": start / rate})
            windows[name].append(detail)
            for channel in range(channels):
                scaled[channel].append(value[:, channel])
        candidates[name] = reassemble(source, scaled, starts,
                                      manifest["overlap_samples"], set())
    decisions = classify_windows(source, starts, manifest["chunk_samples"], rate)
    bypass = {row["index"] for row in decisions if row["decision"] != "process_normally"}
    guarded = [[] for _ in range(channels)]
    for index, start in enumerate(starts):
        length = len(chunks[0][index])
        raw = np.stack([chunks[channel][index] for channel in range(channels)], axis=1)
        value, detail = guarded_linked_window(source[start:start + length], raw)
        detail.update({"index": index, "start_seconds": start / rate,
                       "pre_inference_decision": decisions[index]["decision"]})
        windows["guarded_linked"].append(detail)
        for channel in range(channels):
            guarded[channel].append(value[:, channel])
    candidates["guarded_linked"] = reassemble(
        source, guarded, starts, manifest["overlap_samples"], bypass)
    candidates["guarded_linked_blend"], quiet_detail = limit_quiet_output(
        source, candidates["guarded_linked"], rate, mode="source_blend")
    if blend_path is not None:
        blend, blend_rate = load_wav(blend_path)
        if blend_rate != rate or blend.shape != source.shape:
            raise ValueError("Source-blend comparison does not match the source")
        candidates["source_blend"] = blend
    candidates["source"] = source
    candidates["saved_audiosr"] = saved
    duration = len(source) / rate
    if preview is None:
        first, last = 0, len(source)
    else:
        first = round(preview[0] * rate)
        last = round((preview[0] + preview[1]) * rate)
        if first < 0 or first >= last or last > len(source):
            raise ValueError("Invalid listening preview")
    result = {"status": "trial_complete", "production_modified": False,
              "source": str(source_path), "saved": str(saved_path),
              "window_count": len(starts), "channels": channels,
              "sample_rate": rate, "baseline_max_abs_error": max_error,
              "peak_guard_note": "Trial safety limit of 0.99; Intel's published ratio is uncapped",
              "guarded_linked_policy": {
                  "excess_ratio": 1.25,
                  "attenuation_only": True,
                  "stereo_linked": True,
                  "pre_inference_bypass_windows": sorted(bypass),
                  "pre_inference_decisions": decisions,
                  "post_inference_quiet_guard": quiet_detail,
                  "note": "Offline counterfactual; whole-window attenuation changes active audio",
              },
              "windows": windows, "regions": [], "audio": {}}
    for begin, end in regions or []:
        a, b = round(begin * rate), round(end * rate)
        if a < 0 or a >= b or b > len(source):
            raise ValueError("Invalid analysis region")
        result["regions"].append({"seconds": [begin, end],
                                  **{name: _region_stats(audio, a, b)
                                     for name, audio in candidates.items()}})
    target.mkdir(parents=True, exist_ok=False)
    for name, audio in candidates.items():
        path = target / f"{name}.wav"
        write_pcm24_wav(path, audio[first:last], rate)
        result["audio"][name] = str(path.resolve())
    result["audio_seconds"] = [first / rate, last / rate]
    result["peak_guarded_windows"] = {
        name: sum(any(item["peak_guarded"]) for item in details)
        for name, details in windows.items() if name in ("intel_per_channel", "linked")}
    result["guarded_linked_attenuated_windows"] = sum(
        item["attenuated"] for item in windows["guarded_linked"]
        if item["index"] not in bypass)
    (target / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["report"] = str((target / "report.json").resolve())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--saved", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--blend", type=Path)
    parser.add_argument("--region", nargs=2, type=float, action="append", default=[])
    parser.add_argument("--preview", nargs=2, type=float)
    args = parser.parse_args()
    report = run(args.source, args.saved, args.work_dir, args.output_dir,
                 args.blend, args.region,
                 tuple(args.preview) if args.preview else None)
    print(json.dumps({key: report[key] for key in
                      ("status", "production_modified", "window_count", "channels",
                       "baseline_max_abs_error", "peak_guarded_windows",
                       "guarded_linked_attenuated_windows",
                       "audio", "report")}, indent=2))


if __name__ == "__main__":
    main()
