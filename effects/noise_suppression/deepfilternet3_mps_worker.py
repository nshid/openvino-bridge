# SPDX-License-Identifier: GPL-3.0-only
"""Experimental DeepFilterNet3 PyTorch inference on an Apple Metal GPU."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from pathlib import Path

import numpy as np

from deepfilternet3_worker import write_float32_wav
from denseunet_noise_probe import read_wav_selection


def run(source: Path, output: Path, checkpoint: Path) -> dict:
    if source.resolve() == output.resolve() or output.exists():
        raise ValueError("Output must be a new WAV distinct from input")
    if not (checkpoint / "config.ini").is_file() or not list(
            (checkpoint / "checkpoints").glob("*.ckpt.best")):
        raise FileNotFoundError("DeepFilterNet3 PyTorch checkpoint is missing")
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    import torch
    import torchaudio

    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple Metal GPU is unavailable")
    audio, rate = read_wav_selection(source, 0.0, None, max_seconds=None)
    if audio.ndim != 2 or audio.shape[1] not in (1, 2) or not np.isfinite(audio).all():
        raise ValueError("Expected finite mono or stereo audio")
    modules = [importlib.import_module(name) for name in
               ("df.modules", "df.deepfilternet", "df.enhance")]
    metal = torch.device("mps")
    for module in modules:
        module.get_device = lambda: metal
    enhance_module = modules[-1]
    started = time.monotonic()
    loaded = enhance_module.init_df(model_base_dir=str(checkpoint), log_file=None)
    model, state = loaded[:2]
    if next(model.parameters()).device.type != "mps":
        raise RuntimeError("DeepFilterNet3 model was not placed on the Mac GPU")
    outputs = []
    for index in range(audio.shape[1]):
        channel = torch.from_numpy(audio[:, index].copy()).unsqueeze(0)
        if rate != 48000:
            channel = torchaudio.functional.resample(channel, rate, 48000)
        enhanced = enhance_module.enhance(model, state, channel, pad=True)
        torch.mps.synchronize()
        if rate != 48000:
            enhanced = torchaudio.functional.resample(enhanced, 48000, rate)
        samples = enhanced.reshape(-1).detach().cpu().numpy()
        frames = audio.shape[0]
        outputs.append(np.pad(samples[:frames], (0, max(0, frames - len(samples)))))
        print(f"stage=deepfilternet3-mps channel={index + 1}/{audio.shape[1]} "
              f"bridge_progress={(index + 1) / audio.shape[1]:.4f}", flush=True)
    aligned = np.stack(outputs, axis=1)
    if not np.isfinite(aligned).all():
        raise RuntimeError("Mac GPU inference produced nonfinite audio")
    write_float32_wav(output, aligned, rate)
    return {"device": "mps", "channels": audio.shape[1], "rate": rate,
            "frames": audio.shape[0], "elapsed_seconds": round(time.monotonic() - started, 3),
            "peak": float(np.max(np.abs(aligned))),
            "rms": float(np.sqrt(np.mean(np.square(aligned, dtype=np.float64))))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output, args.checkpoint)), flush=True)


if __name__ == "__main__":
    main()
