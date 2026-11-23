"""Transcribe an Audacity WAV to timed labels with optional tinydiarize turns."""

from __future__ import annotations

import json
import math
from pathlib import Path


def label_segments(segments, turn_after, *, speakers: bool, prefix: str = "Speaker",
                   speaker_ids: list[int | None] | None = None) -> list[dict]:
    """Tinydiarize only reports a turn after a segment, not a stable voice ID."""
    if len(segments) != len(turn_after):
        raise ValueError("Speaker turn count does not match segment count")
    if speaker_ids is not None and len(speaker_ids) != len(segments):
        raise ValueError("Speaker ID count does not match segment count")
    name = prefix.strip() or "Speaker"
    if len(name) > 48 or any(ord(char) < 32 for char in name):
        raise ValueError("Speaker prefix must be 1–48 printable characters")
    speaker = 1
    output = []
    for index, (segment, turn) in enumerate(zip(segments, turn_after)):
        start = float(segment.t0) / 100.0
        end = float(segment.t1) / 100.0
        text = segment.text.strip()
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end < start:
            raise ValueError("Invalid Whisper segment timestamp")
        if text:
            identity = speaker_ids[index] if speaker_ids is not None else speaker
            output.append({"start": start, "end": end,
                           "text": f"{name} {identity if identity is not None else '?'}: {text}"
                           if speakers else text})
        if speakers and turn:
            speaker += 1
    return output


def run(input_path: Path, output_path: Path, model_path: Path, *, speakers: bool,
        prefix: str = "Speaker", threads: int = 2, openvino_device: str | None = None,
        match_speakers: bool = False, speaker_model: Path | None = None) -> None:
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from pywhispercpp import model as whisper_model
    import _pywhispercpp as pw

    if output_path.exists():
        raise FileExistsError(output_path)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    speakers = speakers or match_speakers
    if speakers and "tdrz" not in model_path.name.lower():
        raise ValueError("Speaker turns require a tinydiarize (-tdrz) Whisper model")
    audio, rate = sf.read(str(input_path), dtype="float32", always_2d=True)
    if len(audio) == 0 or rate < 8000:
        raise ValueError("Input WAV has no usable audio")
    mono = np.mean(audio, axis=1, dtype=np.float32)
    if rate != 16000:
        divisor = math.gcd(rate, 16000)
        mono = resample_poly(mono, 16000 // divisor, rate // divisor).astype(np.float32)
    mono = np.ascontiguousarray(mono)
    print(f"stage=whisper-model-load-start model={model_path.name}", flush=True)
    kwargs = {"model": str(model_path), "n_threads": max(1, min(int(threads), 32)),
              "tdrz_enable": speakers, "print_progress": False,
              "context_params": {"use_gpu": False}}
    if openvino_device:
        kwargs.update(use_openvino=True, openvino_model_path=str(model_path.parent),
                      openvino_device=openvino_device)
    engine = whisper_model.Model(**kwargs)
    print("stage=whisper-inference-start bridge_progress=0.15", flush=True)
    duration = len(mono) / 16000.0
    def report_segment(segment) -> None:
        progress = min(0.95, max(0.15, 0.15 + 0.8 * (segment.t1 / 100.0) / duration))
        print(f"stage=whisper-segment bridge_progress={progress:.4f}", flush=True)
    segments = engine.transcribe(mono, new_segment_callback=report_segment)
    turns = [bool(pw.whisper_full_get_segment_speaker_turn_next(engine._ctx, i))
             for i in range(len(segments))] if speakers else [False] * len(segments)
    if speakers:
        print(f"stage=speaker-turn-flags count={sum(turns)} segments={len(segments)}", flush=True)
    identities = None
    if match_speakers:
        if speaker_model is None:
            raise ValueError("WeSpeaker model path is not configured")
        from effects.transcription.speaker_matcher import match_turns
        print("stage=speaker-matching-start bridge_progress=0.95", flush=True)
        identities = match_turns(segments, turns, mono, speaker_model, threads=threads)
    labels = label_segments(segments, turns, speakers=speakers, prefix=prefix,
                            speaker_ids=identities)
    payload = {"schema": 1, "speaker_mode": "wespeaker_matching" if match_speakers
               else "experimental_turns" if speakers else "off",
               "segments": labels}
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"stage=whisper-complete segments={len(labels)} bridge_progress=1", flush=True)
