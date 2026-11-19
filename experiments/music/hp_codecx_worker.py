"""Isolated HP-codecX Music renderer. The upstream checkout and weights are external.

This worker uses the released 16 kHz -> 48 kHz model, one resident codec and
predictor, and independently processes the channels of short overlapping windows.
It deliberately never treats AudioSR's DDIM step count as an HP-codecX setting.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time


def check_install(repo: Path, codec: Path, predictor: Path) -> None:
    required = (repo / "scripts" / "train_codecx.py", repo / "scripts" / "predict.py",
                codec / "dac" / "package.pth",
                predictor / "transformermodel" / "package.pth")
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("HP-codecX installation is incomplete: " + ", ".join(missing))


def window_starts(length: int, rate: int, window_seconds: float = 5.0,
                  overlap_seconds: float = 0.25) -> list[int]:
    if length <= 0 or rate <= 0 or not 0 < overlap_seconds < window_seconds:
        raise ValueError("Invalid HP-codecX window settings")
    window = round(window_seconds * rate)
    stride = window - round(overlap_seconds * rate)
    starts = [0]
    while starts[-1] + window < length:
        starts.append(starts[-1] + stride)
    return starts


def render(args: argparse.Namespace) -> dict:
    check_install(args.repo, args.codec, args.predictor)
    if args.precision != "fp32":
        raise ValueError("HP-codecX FP16 has not been validated; select FP32 for Music")
    if not 0 < args.top_p <= 1:
        raise ValueError("top-p must be in (0, 1]")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    sys.path.insert(0, str(args.repo))
    sys.path.insert(0, str(args.repo / "scripts"))
    import numpy as np
    import scipy.signal
    import soundfile as sf
    import torch
    from types import MethodType
    from audiotools import AudioSignal
    from hpcodec.nn.quantize import ResidualVectorQuantize
    from scripts.train_codecx import DAC, TransformerModel, decode_prediction, sample_tokens

    audio, source_rate = sf.read(args.input, dtype="float32", always_2d=True)
    if source_rate <= 0 or audio.shape[1] not in (1, 2) or not np.isfinite(audio).all():
        raise ValueError("Music input must be finite mono or stereo audio")
    duration = len(audio) / source_rate
    if duration > args.max_seconds:
        raise ValueError(f"Music selection is {duration:.2f}s; pilot limit is {args.max_seconds:.2f}s")
    gcd = math.gcd(source_rate, 48000)
    source_48 = scipy.signal.resample_poly(audio, 48000 // gcd, source_rate // gcd,
                                            axis=0).astype(np.float32)
    target_length = round(duration * 48000)
    source_48 = source_48[:target_length]
    if len(source_48) < target_length:
        source_48 = np.pad(source_48, ((0, target_length - len(source_48)), (0, 0)))
    starts = window_starts(target_length, 48000)
    window = 5 * 48000
    overlap = 12000

    started = time.perf_counter()
    print("music=loading-model device=cpu precision=fp32", flush=True)
    generator, _ = DAC.load_from_folder(folder=str(args.codec), map_location="cpu")
    transformer, _ = TransformerModel.load_from_folder(folder=str(args.predictor),
                                                        map_location="cpu")
    # The released torch.package codec embeds an older RVQ class whose
    # from_codes method was commented out. Its codebook layout matches the
    # current upstream RVQ, so bind that decoding method to the loaded model.
    if not hasattr(generator.quantizer, "from_codes"):
        generator.quantizer.from_codes = MethodType(
            ResidualVectorQuantize.from_codes, generator.quantizer)
    generator.eval()
    transformer.eval()
    low_hop, high_hop = map(int, generator.hop_lengths)
    if low_hop * 3 != high_hop:
        raise RuntimeError(f"Unexpected HP-codecX hop lengths: {generator.hop_lengths}")
    output = np.zeros_like(source_48)
    weights = np.zeros(target_length, np.float32)
    total = len(starts) * source_48.shape[1]
    completed = 0
    with torch.inference_mode():
        for channel in range(source_48.shape[1]):
            for index, start in enumerate(starts):
                stop = min(start + window, target_length)
                full = source_48[start:stop, channel]
                # Both branches must have the same token count. A partial
                # final window otherwise decodes to a shorter high branch.
                pad = (-len(full)) % high_hop
                padded = np.pad(full, (0, pad), mode="reflect") if pad else full
                low = scipy.signal.resample_poly(padded, 1, 3).astype(np.float32)
                low_tensor = torch.from_numpy(low.copy()).reshape(1, 1, -1)
                low_signal = AudioSignal(low_tensor, 16000)
                # Only low-branch tokens are needed; the high branch is predicted.
                encoded = generator.encode([low_tensor], [16000], "full")
                torch.manual_seed(args.seed + channel * 1000003 + index)
                codes = sample_tokens(transformer, encoded[1], n_low_branches=1,
                                      n_pred_tokens=transformer.n_pred_tokens,
                                      top_p=args.top_p)
                decoded = decode_prediction(generator, codes, low_signal,
                                            [16000, 48000], [len(low), len(padded)])[1]
                values = decoded.detach().cpu().numpy().reshape(-1)
                if len(values) < len(full):
                    raise RuntimeError(f"HP-codecX decoded {len(values)} of {len(full)} samples")
                values = values[:len(full)]
                if not np.isfinite(values).all():
                    raise RuntimeError(f"HP-codecX produced nonfinite audio in window {index}")
                fade = np.ones(len(full), np.float32)
                if index:
                    count = min(overlap, len(fade))
                    fade[:count] = np.linspace(0, 1, count, dtype=np.float32)
                if index + 1 < len(starts):
                    count = min(overlap, len(fade))
                    fade[-count:] = np.minimum(fade[-count:],
                                                np.linspace(1, 0, count, dtype=np.float32))
                output[start:stop, channel] += values * fade
                if channel == 0:
                    weights[start:stop] += fade
                completed += 1
                print(f"music=window-complete channel={channel+1}/{source_48.shape[1]} "
                      f"window={index+1}/{len(starts)} bridge_progress={.08+.8*completed/total:.4f}",
                      flush=True)
    output /= np.maximum(weights[:, None], 1e-8)
    peak = float(np.max(np.abs(output)))
    if peak > 1.0:
        raise RuntimeError(f"Music output peak {peak:.5f} exceeds full scale; result retained in memory only")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".partial")
    sf.write(temporary, output, 48000, subtype="PCM_24", format="WAV")
    os.replace(temporary, args.output)
    result = {"status": "complete", "model": "hp-codecx", "precision": args.precision,
              "input_seconds": duration, "channels": source_48.shape[1],
              "window_count": len(starts), "peak": peak,
              "elapsed_seconds": round(time.perf_counter() - started, 3),
              "output": str(args.output)}
    args.output.with_suffix(".music.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--codec", type=Path, required=True)
    parser.add_argument("--predictor", type=Path, required=True)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-seconds", type=float, default=15.0)
    args = parser.parse_args()
    print(json.dumps(render(args), indent=2), flush=True)


if __name__ == "__main__":
    main()
