"""Conservative source-aware silence policies for AudioSR trials."""

import numpy as np


POLICY_NAME = "exact-zero-and-quiet-final-v1"


def centered_peak(audio: np.ndarray) -> float:
    return float(np.max(np.abs(audio - np.mean(audio, axis=0, keepdims=True))))


def classify_windows(source: np.ndarray, starts: list[int], chunk_samples: int,
                     rate: int, absolute_quiet_peak: float = 0.005,
                     relative_quiet_peak: float = 0.02) -> list[dict]:
    """Bypass exact-zero windows anywhere and only a quiet final window.

    Both channels are evaluated together, so stereo windows take the same path.
    Partial silence inside an active window is intentionally not bypassed.
    """
    if source.ndim != 2 or source.shape[1] not in (1, 2):
        raise ValueError("Expected mono or stereo frames")
    if not starts or chunk_samples <= 0 or rate <= 0:
        raise ValueError("Invalid window geometry")
    result = []
    last_active_peak = None
    for index, start in enumerate(starts):
        segment = source[start:start + chunk_samples]
        if not len(segment):
            raise ValueError("Empty model window")
        peak = centered_peak(segment)
        previous_peak = last_active_peak
        if np.all(segment == 0):
            reason = "exact_zero_window"
        elif (index == len(starts) - 1 and previous_peak is not None
              and peak <= absolute_quiet_peak
              and peak <= relative_quiet_peak * previous_peak):
            reason = "near_silent_final_window"
        else:
            reason = "process_normally"
        result.append({"index": index, "start_seconds": start / rate,
                       "centered_peak": peak, "previous_centered_peak": previous_peak,
                       "decision": reason})
        if peak > absolute_quiet_peak:
            last_active_peak = peak
    return result


def limit_quiet_output(source: np.ndarray, enhanced: np.ndarray, rate: int,
                       frame_ms: float = 20.0,
                       max_quiet_rms_ratio: float = 2.0,
                       mode: str = "cap") -> tuple[np.ndarray, dict]:
    """Trial-only level cap for quiet spans, without changing active model audio.

    Measure short-time energy with linked stereo channels. When the source is
    quiet relative to the recording and the model is louder than the source,
    cap its local RMS to twice the source RMS. This is *not* a noise suppressor:
    nonzero room tone remains nonzero. Gains are interpolated between frame
    centers to avoid abrupt sample discontinuities.
    """
    if mode not in ("cap", "source_blend"):
        raise ValueError("Unknown quiet-output trial mode")
    if (source.shape != enhanced.shape or source.ndim != 2
            or source.shape[1] not in (1, 2) or not len(source)
            or rate <= 0 or frame_ms <= 0 or max_quiet_rms_ratio < 1):
        raise ValueError("Expected equal-length nonempty mono/stereo audio")
    if not np.isfinite(source).all() or not np.isfinite(enhanced).all():
        raise ValueError("Audio contains non-finite samples")
    frame = max(1, round(rate * frame_ms / 1000))
    starts = np.arange(0, len(source), frame)
    source_rms = np.empty(len(starts), dtype=np.float64)
    output_rms = np.empty(len(starts), dtype=np.float64)
    for index, start in enumerate(starts):
        stop = min(start + frame, len(source))
        source_rms[index] = max(np.sqrt(np.mean(np.square(source[start:stop, channel],
                                                 dtype=np.float64)))
                                for channel in range(source.shape[1]))
        output_rms[index] = max(np.sqrt(np.mean(np.square(enhanced[start:stop, channel],
                                                 dtype=np.float64)))
                                for channel in range(source.shape[1]))
    active = source_rms[source_rms > 0]
    reference_rms = float(np.percentile(active, 95)) if len(active) else 0.0
    quiet_threshold = min(0.005, 0.05 * reference_rms)
    gain = np.ones(len(starts), dtype=np.float64)
    quiet = source_rms < quiet_threshold if quiet_threshold else source_rms == 0
    gain[quiet] = np.minimum(1.0, max_quiet_rms_ratio * source_rms[quiet]
                             / np.maximum(output_rms[quiet], 1e-12))
    if mode == "source_blend" and quiet_threshold:
        # Restore the original quiet material as its level approaches silence.
        # The cap guards against amplified model residual even near threshold.
        gain[quiet] *= np.square(source_rms[quiet] / quiet_threshold)
        gain[quiet & (output_rms <= source_rms)] = 0.0
    centers = starts.astype(np.float64) + np.minimum(frame, len(source) - starts) / 2
    envelope = np.interp(np.arange(len(source)), centers, gain,
                         left=gain[0], right=gain[-1])
    # Never touch a source-active frame, even next to a quiet transition.
    for index, start in enumerate(starts):
        if not quiet[index]:
            envelope[start:min(start + frame, len(source))] = 1.0
    corrected = (enhanced * envelope[:, None] if mode == "cap" else
                 source + (enhanced - source) * envelope[:, None])
    corrected = corrected.astype(enhanced.dtype, copy=False)
    for index, start in enumerate(starts):
        if not quiet[index]:
            corrected[start:min(start + frame, len(source))] = enhanced[
                start:min(start + frame, len(source))]
    return corrected, {
        "mode": mode,
        "frame_ms": frame_ms,
        "reference_source_rms": reference_rms,
        "quiet_source_rms_threshold": quiet_threshold,
        "quiet_frames": int(np.count_nonzero(quiet)),
        "limited_frames": int(np.count_nonzero(gain < 1)),
        "minimum_gain": float(gain.min()),
    }
