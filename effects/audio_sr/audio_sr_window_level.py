"""Source-relative output level for one AudioSR channel and model window."""

import math
from typing import Sequence


def source_rms_gain(source: Sequence[float], processed: Sequence[float]) -> tuple[float, float, float]:
    """Return the Intel-style per-channel RMS gain for unpadded samples.

    Raw model checkpoints stay untouched. Apply this gain to a window only
    when assembling the output, before its overlap crossfade.
    """
    if (getattr(source, "ndim", 1) != 1 or getattr(processed, "ndim", 1) != 1
            or len(source) != len(processed) or not len(source)):
        raise ValueError("Source and processed windows must have the same nonempty 1-D shape")

    def rms(values: Sequence[float]) -> float:
        energy = 0.0
        for sample in values:
            value = float(sample)
            if not math.isfinite(value):
                raise ValueError("Cannot match RMS of non-finite audio")
            energy += value * value
        return math.sqrt(energy / len(values))

    source_rms = rms(source)
    processed_rms = rms(processed)
    if source_rms <= 1e-12:
        gain = 0.0 if processed_rms > 1e-12 else 1.0
    elif processed_rms <= 1e-12:
        # An empty inference result cannot be restored by a scalar gain.
        gain = 1.0
    else:
        gain = source_rms / processed_rms
    return gain, source_rms, processed_rms
