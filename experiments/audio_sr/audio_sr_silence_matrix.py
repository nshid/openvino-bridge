"""Generate and assess private AudioSR silence controls without changing the effect.

Generation and preflight use NumPy only. Full AudioSR inference is a separate,
explicit step via run_audio_sr_silence_case.ps1.
"""
import experiment_paths

import argparse
import json
import math
from pathlib import Path
import wave

import numpy as np

from denseunet_noise_probe import read_wav_selection, write_pcm24_wav
from audio_sr_silence_policy import classify_windows


def _seconds(value: float, rate: int) -> int:
    return round(value * rate)


def natural_tail_bounds(total_frames: int, rate: int,
                        duration_seconds: float = 12.12) -> tuple[int, int]:
    length = _seconds(duration_seconds, rate)
    if rate <= 0 or total_frames < length or length <= 0:
        raise ValueError("Source is shorter than the requested natural ending")
    return total_frames - length, length


def chunk_plan(frames: int, rate: int, short_tail: bool = True) -> list[dict]:
    """Mirror the tested FP32 5.12 s / 100 ms overlap window schedule."""
    base = _seconds(5.12, rate)
    stride = base - _seconds(0.1, rate)
    starts = [0]
    while starts[-1] + base < frames:
        starts.append(starts[-1] + stride)
    plan = []
    for index, start in enumerate(starts):
        remaining = frames - start
        window = base
        if short_tail and index == len(starts) - 1 and start > 0:
            if remaining <= _seconds(1.28, rate):
                window = _seconds(1.28, rate)
            elif remaining <= _seconds(2.56, rate):
                window = _seconds(2.56, rate)
        plan.append({"index": index, "start_frame": start,
                     "start_seconds": round(start / rate, 5),
                     "window_seconds": round(window / rate, 5),
                     "actual_seconds": round(min(remaining, window) / rate, 5),
                     "window_frames": window})
    return plan


def _fade_edges(segment: np.ndarray, rate: int, start: bool, end: bool):
    segment = segment.copy()
    length = min(_seconds(0.01, rate), len(segment))
    if start:
        segment[:length] *= np.linspace(0, 1, length, dtype=np.float32)[:, None]
    if end:
        segment[-length:] *= np.linspace(1, 0, length, dtype=np.float32)[:, None]
    return segment


def make_cases(head: np.ndarray, continuation: np.ndarray,
               quiet_tail: np.ndarray, rate: int) -> dict[str, tuple[np.ndarray, list]]:
    if head.shape != (_seconds(7.1, rate), 2):
        raise ValueError("Need 7.10 seconds of stereo music")
    if continuation.shape != (_seconds(3.24, rate), 2):
        raise ValueError("Need 3.24 seconds of music continuation")
    if quiet_tail.shape != (_seconds(2.08, rate), 2):
        raise ValueError("Need 2.08 seconds of stereo quiet tail")
    zero_tail = np.zeros_like(quiet_tail)
    short_zero = np.zeros((_seconds(1.0, rate), 2), dtype=np.float32)
    long_zero = np.zeros((_seconds(5.22, rate), 2), dtype=np.float32)
    first = head[:_seconds(5.02, rate)]
    internal_left = _fade_edges(head[:_seconds(1.5, rate)], rate, False, True)
    internal_right = _fade_edges(head[_seconds(1.5, rate):_seconds(3.9, rate)],
                                 rate, True, False)
    long_left = _fade_edges(head[:_seconds(5.0, rate)], rate, False, True)
    long_right = _fade_edges(continuation, rate, True, False)
    return {
        "control_music_7p10": (head, []),
        "tail_zero_7p10": (np.concatenate((first, zero_tail)),
                            [[5.02, 7.10]]),
        "tail_quiet_7p10": (np.concatenate((first, quiet_tail)),
                             [[5.02, 7.10]]),
        "internal_gap_4p90": (np.concatenate((internal_left, short_zero,
                                                internal_right)), [[1.5, 2.5]]),
        "internal_silent_window_13p46": (
            np.concatenate((long_left, long_zero, long_right)), [[5.0, 10.22]]),
        "all_zero_5p12": (np.zeros((_seconds(5.12, rate), 2), dtype=np.float32),
                           [[0.0, 5.12]]),
    }


def make_phone_like_cases(rate: int) -> dict[str, tuple[np.ndarray, list]]:
    """Deterministic mono, phone-band speech-like controls (not real speech)."""
    duration = 12.10
    count = _seconds(duration, rate)
    time = np.arange(count, dtype=np.float64) / rate
    rng = np.random.default_rng(20261027)
    phase = 2 * np.pi * np.cumsum(145 + 24 * np.sin(2 * np.pi * 0.71 * time)) / rate
    voiced = np.zeros(count, dtype=np.float64)
    for harmonic in range(1, 21):
        frequency = harmonic * 145
        formant = (np.exp(-0.5 * ((frequency - 600) / 210) ** 2)
                   + 0.7 * np.exp(-0.5 * ((frequency - 1450) / 320) ** 2))
        voiced += (0.10 + formant) * np.sin(harmonic * phase) / np.sqrt(harmonic)
    syllables = np.maximum(0, np.sin(2 * np.pi * 3.6 * time)) ** 1.5
    noise = rng.standard_normal(count)
    spectrum = np.fft.rfft(noise)
    frequencies = np.fft.rfftfreq(count, 1 / rate)
    spectrum[(frequencies < 300) | (frequencies > 3400)] = 0
    phone_noise = np.fft.irfft(spectrum, n=count)
    phone_noise /= max(np.max(np.abs(phone_noise)), 1e-12)
    active = np.zeros(count, dtype=bool)
    for begin, end in ((0.25, 1.95), (3.60, 6.70), (8.10, 9.90)):
        active[_seconds(begin, rate):_seconds(end, rate)] = True
    voice = (0.09 * voiced * syllables + 0.025 * phone_noise) * active
    voice = voice.astype(np.float32)
    # The exact pause [2.2, 3.4] is well inside one music-containing model window.
    tail_start = _seconds(10.04, rate)
    quiet = voice.copy()
    quiet[tail_start:] = (1e-3 * phone_noise[tail_start:]).astype(np.float32)
    zero = voice.copy()
    zero[tail_start:] = 0
    quiet_lead = zero.copy()
    lead_end = _seconds(2.1, rate)
    quiet_lead[:lead_end] = (1e-3 * phone_noise[:lead_end]).astype(np.float32)
    quiet_middle = zero.copy()
    middle_start, middle_end = _seconds(2.2, rate), _seconds(3.4, rate)
    quiet_middle[middle_start:middle_end] = (
        1e-3 * phone_noise[middle_start:middle_end]).astype(np.float32)
    return {
        "phone_like_zero_tail_12p10": (zero[:, None], [[2.2, 3.4], [10.04, duration]]),
        "phone_like_quiet_tail_12p10": (quiet[:, None], [[2.2, 3.4], [10.04, duration]]),
        "phone_like_quiet_lead_12p10": (quiet_lead[:, None], [[0, 2.1], [2.2, 3.4], [10.04, duration]]),
        "phone_like_quiet_middle_12p10": (quiet_middle[:, None], [[2.2, 3.4], [10.04, duration]]),
    }


def _stats(audio: np.ndarray) -> dict:
    peak = np.max(np.abs(audio), axis=0)
    rms = np.sqrt(np.mean(np.square(audio.astype(np.float64)), axis=0))
    return {"peak": peak.tolist(), "rms": rms.tolist(),
            "exact_zero": bool(np.all(audio == 0))}


def preflight(audio: np.ndarray, rate: int) -> list[dict]:
    result = []
    for item in chunk_plan(len(audio), rate):
        start = item["start_frame"]
        segment = audio[start:start + item["window_frames"]]
        centered = segment - segment.mean(axis=0, keepdims=True)
        peak = np.max(np.abs(centered), axis=0)
        gains = [None if value == 0 else float(0.5 / (value + 1e-8))
                 for value in peak]
        result.append({**{key: val for key, val in item.items()
                          if key != "window_frames"},
                       "source": _stats(segment),
                       "centered_peak": peak.tolist(),
                       "frontend_gain": gains,
                       "frontend_input_remains_zero": bool(np.all(centered == 0))})
    return result


def generate(source: Path, output_dir: Path) -> dict:
    head, rate = read_wav_selection(source, 0, 5.0)
    next_head, next_rate = read_wav_selection(source, 5.0, 2.1)
    continuation, continuation_rate = read_wav_selection(source, 5.0, 3.24)
    quiet, quiet_rate = read_wav_selection(source, 190.76, 2.08)
    if len({rate, next_rate, continuation_rate, quiet_rate}) != 1 or rate != 48_000:
        raise ValueError("Saved source must be stereo 48 kHz throughout")
    cases = make_cases(np.concatenate((head, next_head)), continuation,
                       quiet, rate)
    cases.update(make_phone_like_cases(rate))
    report = {"status": "generated", "source": str(source),
              "sample_rate": rate,
              "note": "Private controlled inputs; model inference has not run",
              "cases": {}}
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, (audio, quiet_regions) in cases.items():
        path = output_dir / (name + ".wav")
        write_pcm24_wav(path, audio, rate)
        for first in range(0, len(audio), 5 * rate):
            count = min(5 * rate, len(audio) - first)
            saved_audio, saved_rate = read_wav_selection(path, first / rate, count / rate)
            if saved_rate != rate or not np.allclose(saved_audio, audio[first:first + count],
                                                     atol=1 / (2 ** 23), rtol=0):
                raise RuntimeError(f"Saved fixture differs from planned input: {name}")
        report["cases"][name] = {
            "input": str(path.resolve()),
            "seconds": len(audio) / rate,
            "quiet_regions_seconds": quiet_regions,
            "windows": preflight(audio, rate),
        }
    (output_dir / "manifest.json").write_text(json.dumps(report, indent=2),
                                                encoding="utf-8")
    return report


def generate_natural_ending(source: Path, output_dir: Path) -> dict:
    """Save the real last 12.12 seconds without splicing or inserting silence."""
    import soundfile as sf
    with sf.SoundFile(source) as handle:
        rate = handle.samplerate
        channels = handle.channels
        total_frames = handle.frames
    if rate != 48_000 or channels != 2:
        raise ValueError("Natural ending trial requires the saved stereo 48 kHz source")
    start_frame, length = natural_tail_bounds(total_frames, rate)
    start_seconds = start_frame / rate
    pieces = []
    for first in range(0, length, 5 * rate):
        count = min(5 * rate, length - first)
        piece, read_rate = read_wav_selection(source, (start_frame + first) / rate,
                                              count / rate)
        if read_rate != rate or piece.shape != (count, channels):
            raise ValueError("Natural ending read did not preserve the source interval")
        pieces.append(piece)
    audio = np.concatenate(pieces)
    if audio.shape != (length, channels):
        raise ValueError("Natural ending read did not preserve the source interval")
    plans = chunk_plan(length, rate)
    decisions = classify_windows(audio, [plan["start_frame"] for plan in plans],
                                 _seconds(5.12, rate), rate)
    if len(plans) != 3 or decisions[-1]["decision"] != "near_silent_final_window":
        raise ValueError("The source ending does not meet the three-window quiet-tail trial")
    name = "natural_end_12p12"
    output_dir.mkdir(parents=True, exist_ok=False)
    path = output_dir / f"{name}.wav"
    write_pcm24_wav(path, audio, rate)
    for first in range(0, length, 5 * rate):
        count = min(5 * rate, length - first)
        saved, saved_rate = read_wav_selection(path, first / rate, count / rate)
        if saved_rate != rate or not np.allclose(saved, audio[first:first + count],
                                                atol=1 / (2 ** 23), rtol=0):
            raise RuntimeError("Saved natural ending differs from source")
    report = {
        "status": "generated", "source": str(source.resolve()),
        "sample_rate": rate,
        "fixture_type": "contiguous-original-ending-no-splice-or-inserted-silence",
        "source_span_seconds": [start_seconds, total_frames / rate],
        "cases": {name: {"input": str(path.resolve()), "seconds": length / rate,
                         "quiet_regions_seconds": [[plans[-1]["start_seconds"], length / rate]],
                         "windows": preflight(audio, rate), "bypass_decisions": decisions}},
    }
    (output_dir / "manifest.json").write_text(json.dumps(report, indent=2),
                                                encoding="utf-8")
    return report


def analyze(manifest: Path, case: str, output: Path) -> dict:
    info = json.loads(manifest.read_text(encoding="utf-8"))
    item = info["cases"][case]
    source = Path(item["input"])
    with wave.open(str(source), "rb") as original, wave.open(str(output), "rb") as rendered:
        if (original.getframerate(), original.getnframes(), original.getnchannels()) != (
                rendered.getframerate(), rendered.getnframes(), rendered.getnchannels()):
            raise ValueError("Output rate, duration, or channels differ from fixture")
        rate = original.getframerate()
    regions = []
    summaries = []
    for begin, end in item["quiet_regions_seconds"]:
        first = len(regions)
        for index in range(math.ceil((end - begin) / 0.1)):
            point = begin + index * 0.1
            duration = min(0.1, end - point)
            if duration < 1 / rate:
                continue
            source_audio, _ = read_wav_selection(source, point, duration)
            output_audio, _ = read_wav_selection(output, point, duration)
            original_stats, output_stats = _stats(source_audio), _stats(output_audio)
            regions.append({"start_seconds": round(point, 3),
                            "input": original_stats, "output": output_stats,
                            "rms_ratio": [None if value == 0 else output_stats["rms"][i] / value
                                          for i, value in enumerate(original_stats["rms"])]})
        sampled = regions[first:]
        summaries.append({"region_seconds": [begin, end],
                          "max_output_peak": max(max(row["output"]["peak"]) for row in sampled),
                          "max_output_rms": max(max(row["output"]["rms"]) for row in sampled),
                          "all_input_bins_zero": all(row["input"]["exact_zero"]
                                                 for row in sampled)})
    tail_start = max(0.0, item["seconds"] - 1.0)
    input_tail, _ = read_wav_selection(source, tail_start, item["seconds"] - tail_start)
    output_tail, _ = read_wav_selection(output, tail_start, item["seconds"] - tail_start)
    return {"status": "analyzed", "case": case, "output": str(output),
            "input": str(source), "windows": item["windows"],
            "final_second": {"input": _stats(input_tail), "output": _stats(output_tail)},
            "quiet_region_summaries": summaries,
            "quiet_region_checks": regions,
            "note": "Level/duration checks only; listen and inspect boundaries separately"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    make = sub.add_parser("generate")
    make.add_argument("--source", required=True, type=Path)
    make.add_argument("--output-dir", required=True, type=Path)
    natural = sub.add_parser("generate-natural-ending")
    natural.add_argument("--source", required=True, type=Path)
    natural.add_argument("--output-dir", required=True, type=Path)
    check = sub.add_parser("analyze")
    check.add_argument("--manifest", required=True, type=Path)
    check.add_argument("--case", required=True)
    check.add_argument("--output", required=True, type=Path)
    check.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = (generate(args.source, args.output_dir) if args.action == "generate"
              else generate_natural_ending(args.source, args.output_dir)
              if args.action == "generate-natural-ending"
              else analyze(args.manifest, args.case, args.output))
    if args.action == "analyze" and args.report:
        args.report.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({key: result[key] for key in (
            "status", "case", "final_second", "quiet_region_summaries")}
            | {"report": str(args.report)}, indent=2), flush=True)
    else:
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
