#!/usr/bin/env python3
"""Compare the upstream DeepFilterNet3 checkpoint on macOS MPS and CPU.

Run from an isolated macOS arm64 Python environment with torch, torchaudio,
deepfilternet==0.5.6, and DeepFilterLib==0.5.6 installed. This is a research
probe; it does not change the installed Audacity extension.
"""

import argparse
import hashlib
import importlib
import json
import math
import os
import time
import urllib.request
import wave
import zipfile
from pathlib import Path


MODEL_URL = (
    "https://github.com/Rikorose/DeepFilterNet/raw/"
    "d375b2d8309e0935d165700c91da9de862a99c31/models/DeepFilterNet3.zip"
)
MODEL_SHA256 = "49c52edc8947ae1f9bf50d81530beaf3a2c3245aeaf34b6f31ff535cd22284d2"


def model_directory(root: Path) -> Path:
    folder = root / "DeepFilterNet3"
    if (folder / "config.ini").is_file() and (folder / "checkpoints/model_120.ckpt.best").is_file():
        return folder
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "DeepFilterNet3.zip"
    if not archive.is_file() or hashlib.sha256(archive.read_bytes()).hexdigest() != MODEL_SHA256:
        request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "openvino-bridge-model-probe"})
        with urllib.request.urlopen(request, timeout=90) as response, archive.open("wb") as target:
            while block := response.read(1024 * 1024):
                target.write(block)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != MODEL_SHA256:
        raise RuntimeError("DeepFilterNet3 checkpoint checksum mismatch")
    with zipfile.ZipFile(archive) as package:
        for item in package.infolist():
            destination = (root / item.filename).resolve()
            if not destination.is_relative_to(root.resolve()):
                raise RuntimeError("Unsafe checkpoint archive path")
        package.extractall(root)
    matches = [path.parent for path in root.rglob("config.ini")
               if (path.parent / "checkpoints/model_120.ckpt.best").is_file()]
    if len(matches) != 1:
        raise RuntimeError("Expected one DeepFilterNet3 checkpoint directory")
    return matches[0]


def source_audio(path: Path | None, seconds: float, torch, torchaudio):
    sample_rate = 48000
    frames = int(sample_rate * seconds)
    if path is not None:
        import numpy as np

        with wave.open(str(path), "rb") as source:
            rate = source.getframerate()
            channels = source.getnchannels()
            if source.getsampwidth() != 2 or channels not in (1, 2):
                raise ValueError("This probe accepts mono or stereo PCM16 WAV input")
            samples = np.frombuffer(source.readframes(source.getnframes()),
                                    dtype="<i2").astype(np.float32) / 32768
        audio = torch.from_numpy(samples.reshape(-1, channels).T.copy())
        if rate != sample_rate:
            audio = torchaudio.functional.resample(audio, rate, sample_rate)
        audio = audio.mean(dim=0, keepdim=True)
        if audio.shape[-1] < frames:
            raise RuntimeError("Source WAV is shorter than the requested test duration")
        return audio[..., :frames].contiguous()
    generator = torch.Generator().manual_seed(314159)
    time_axis = torch.arange(frames, dtype=torch.float32) / sample_rate
    tone = 0.08 * torch.sin(2 * math.pi * 260 * time_axis)
    tone += 0.04 * torch.sin(2 * math.pi * 510 * time_axis)
    noise = 0.055 * torch.randn(frames, generator=generator)
    return (tone + noise).unsqueeze(0)


def save_pcm16(path: Path, audio, sample_rate: int = 48000):
    import numpy as np

    samples = audio.detach().cpu().numpy().reshape(-1)
    samples = np.clip(np.rint(samples * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(sample_rate)
        target.writeframes(samples.tobytes())


def run_model(device: str, checkpoint: Path, audio, torch, output: Path):
    modules = [importlib.import_module(name) for name in
               ("df.modules", "df.deepfilternet", "df.enhance")]
    selected = torch.device(device)
    for module in modules:
        module.get_device = lambda: selected
    enhance_module = modules[-1]
    print(f"stage=model-load device={device}", flush=True)
    loaded = enhance_module.init_df(model_base_dir=str(checkpoint), log_file=None)
    model, state = loaded[:2]
    actual = next(model.parameters()).device.type
    if actual != device:
        raise RuntimeError(f"Expected model on {device}, found {actual}")
    print(f"stage=model-inference device={device} parameters={actual}", flush=True)
    start = time.monotonic()
    enhanced = enhance_module.enhance(model, state, audio.clone(), pad=True)
    if device == "mps":
        torch.mps.synchronize()
    elapsed = time.monotonic() - start
    if not torch.isfinite(enhanced).all():
        raise RuntimeError(f"{device} inference produced nonfinite samples")
    save_pcm16(output, enhanced)
    return {"device": device, "seconds": round(elapsed, 3),
            "frames": int(enhanced.shape[-1]),
            "peak": float(enhanced.abs().max()),
            "rms": float(enhanced.square().mean().sqrt()),
            "output": str(output)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-wav", type=Path)
    parser.add_argument("--seconds", type=float, default=2.0)
    args = parser.parse_args()
    if not 0.5 <= args.seconds <= 10:
        parser.error("--seconds must be between 0.5 and 10")
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    import torch
    import torchaudio

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = model_directory(args.output_dir / "model")
    audio = source_audio(args.input_wav, args.seconds, torch, torchaudio)
    save_pcm16(args.output_dir / "source.wav", audio)
    results = []
    for device in ("cpu", "mps"):
        results.append(run_model(device, checkpoint, audio, torch,
                                 args.output_dir / f"df3-{device}.wav"))
    report = {"torch": torch.__version__, "sample_rate": 48000,
              "input": str(args.input_wav) if args.input_wav else "synthetic",
              "results": results}
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
