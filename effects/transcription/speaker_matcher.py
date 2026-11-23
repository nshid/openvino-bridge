"""Conservative returning-speaker matching for Whisper segments.

WeSpeaker's ONNX model expects 16 kHz, 80-bin Kaldi fbank features with CMN.
Unknown labels are preferable to an unsupported voice identification claim.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np


# Provisional thresholds. Calibrate with reviewed multi-speaker recordings.
MATCH_COSINE = 0.60
NEW_COSINE = 0.35
MATCH_MARGIN = 0.10
MIN_TURN_SECONDS = 1.5
SHORT_MATCH_COSINE = 0.50
SHORT_MATCH_MARGIN = 0.20


def turn_ranges(turn_after: list[bool]) -> list[range]:
    ranges = []
    start = 0
    for index, turn in enumerate(turn_after):
        if turn or index == len(turn_after) - 1:
            ranges.append(range(start, index + 1))
            start = index + 1
    return ranges


def unit(vector: np.ndarray) -> np.ndarray:
    values = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(values))
    if not np.isfinite(values).all() or not math.isfinite(norm) or norm < 1e-8:
        raise ValueError("Invalid WeSpeaker embedding")
    return values / norm


class SpeakerProfiles:
    def __init__(self) -> None:
        self._vectors: list[np.ndarray] = []
        self._counts: list[int] = []

    def assign(self, embedding: np.ndarray) -> tuple[int | None, float | None]:
        vector = unit(embedding)
        if not self._vectors:
            self._vectors.append(vector)
            self._counts.append(1)
            return 1, None
        scores = [float(np.dot(vector, profile)) for profile in self._vectors]
        best_index = int(np.argmax(scores))
        best = scores[best_index]
        runner_up = max((score for i, score in enumerate(scores) if i != best_index),
                        default=-1.0)
        if best >= MATCH_COSINE and best - runner_up >= MATCH_MARGIN:
            count = self._counts[best_index]
            self._vectors[best_index] = unit(self._vectors[best_index] * count + vector)
            self._counts[best_index] = count + 1
            return best_index + 1, best
        if best < NEW_COSINE:
            self._vectors.append(vector)
            self._counts.append(1)
            return len(self._vectors), best
        return None, best

    def match_short(self, embedding: np.ndarray) -> tuple[int | None, float | None]:
        """Match brief speech to established voices; never create a voice from it."""
        if not self._vectors:
            return None, None
        vector = unit(embedding)
        scores = [float(np.dot(vector, profile)) for profile in self._vectors]
        best_index = int(np.argmax(scores))
        best = scores[best_index]
        runner_up = max((score for i, score in enumerate(scores) if i != best_index),
                        default=-1.0)
        if best >= SHORT_MATCH_COSINE and best - runner_up >= SHORT_MATCH_MARGIN:
            return best_index + 1, best
        return None, best


def _fbank(samples: np.ndarray) -> np.ndarray:
    import kaldi_native_fbank as knf

    options = knf.FbankOptions()
    options.frame_opts.samp_freq = 16000
    options.frame_opts.frame_length_ms = 25
    options.frame_opts.frame_shift_ms = 10
    options.frame_opts.window_type = "hamming"
    options.frame_opts.dither = 0.0
    options.frame_opts.snip_edges = True
    options.mel_opts.num_bins = 80
    options.use_energy = False
    extractor = knf.OnlineFbank(options)
    # The reference WeSpeaker example scales float audio to 16-bit magnitude.
    extractor.accept_waveform(16000, (samples * 32768.0).tolist())
    extractor.input_finished()
    if extractor.num_frames_ready < 10:
        raise ValueError("Speaker turn has too few filterbank frames")
    features = np.stack([extractor.get_frame(i)
                         for i in range(extractor.num_frames_ready)]).astype(np.float32)
    features -= features.mean(axis=0, keepdims=True)
    return features[None, :, :]


def _embed(session, samples: np.ndarray) -> np.ndarray:
    # Cap expensive inference but sample across a long turn.
    window = 5 * 16000
    if len(samples) <= window:
        slices = [samples]
    else:
        offsets = np.linspace(0, len(samples) - window, num=3, dtype=int)
        slices = [samples[start:start + window] for start in offsets]
    input_name = session.get_inputs()[0].name
    vectors = [unit(session.run(None, {input_name: _fbank(piece)})[0]) for piece in slices]
    return unit(np.mean(vectors, axis=0))


def match_turns(segments, turn_after: list[bool], mono: np.ndarray,
                model_path: Path, *, threads: int = 2) -> list[int | None]:
    """Return a tentative stable ID per Whisper segment, or None if uncertain."""
    if len(segments) != len(turn_after):
        raise ValueError("Speaker turn count does not match segment count")
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = max(1, min(int(threads), os.cpu_count() or 1, 4))
    session = ort.InferenceSession(str(model_path), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    ids: list[int | None] = [None] * len(segments)
    profiles = SpeakerProfiles()
    short: list[tuple[int, np.ndarray]] = []
    for index, segment in enumerate(segments):
        left = max(0, int(round(segment.t0 * 160)))
        right = min(len(mono), int(round(segment.t1 * 160)))
        samples = mono[left:right]
        if not len(samples) or float(np.sqrt(np.mean(samples * samples))) < 0.005:
            print(f"stage=speaker-segment index={index} result=unknown reason=quiet-or-empty", flush=True)
            continue
        if len(samples) < 0.5 * 16000:
            print(f"stage=speaker-segment index={index} result=unknown reason=too-short", flush=True)
            continue
        embedding = _embed(session, samples)
        if len(samples) < MIN_TURN_SECONDS * 16000:
            short.append((index, embedding))
            continue
        speaker, score = profiles.assign(embedding)
        ids[index] = speaker
        score_text = "first" if score is None else f"{score:.4f}"
        print(f"stage=speaker-segment index={index} result={speaker or 'unknown'} "
              f"cosine={score_text} turn_after={int(turn_after[index])}", flush=True)
    for index, embedding in short:
        speaker, score = profiles.match_short(embedding)
        ids[index] = speaker
        score_text = "none" if score is None else f"{score:.4f}"
        print(f"stage=speaker-segment index={index} result={speaker or 'unknown'} "
              f"cosine={score_text} reason=short turn_after={int(turn_after[index])}", flush=True)
    return ids
