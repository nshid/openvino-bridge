"""Isolated, CPU-first DenseUNet noise-suppression pilot; not an Audacity effect.

The state/patch sequence follows the installed model's ports and the upstream
Audacity 3 effect. This pilot intentionally limits input duration to five seconds.
"""

import argparse
import json
import math
import struct
import time
import wave
from pathlib import Path

import numpy as np


MODEL_NAME = "noise-suppression-denseunet-ll-0001.xml"
MODEL_RATE = 16_000


def read_wav_selection(source: Path, start_seconds: float,
                       duration_seconds: float | None,
                       max_seconds: float | None = 5) -> tuple[np.ndarray, int]:
    """Read PCM/float RIFF WAV; default five-second limit protects the pilot."""
    if start_seconds < 0 or not math.isfinite(start_seconds):
        raise ValueError("Start time must be finite and nonnegative")
    with source.open("rb") as stream:
        header = stream.read(12)
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
            raise ValueError("Pilot input must be a RIFF WAV")
        fmt = None
        data_offset = data_bytes = None
        while True:
            chunk = stream.read(8)
            if not chunk:
                break
            if len(chunk) != 8:
                raise ValueError("Truncated WAV chunk header")
            kind, size = struct.unpack("<4sI", chunk)
            position = stream.tell()
            if kind == b"fmt ":
                if size < 16:
                    raise ValueError("Invalid WAV format chunk")
                fmt = stream.read(min(size, 40))
            elif kind == b"data":
                data_offset, data_bytes = position, size
            stream.seek(position + size + (size % 2))
            if fmt is not None and data_offset is not None:
                break
        if fmt is None or data_offset is None:
            raise ValueError("WAV is missing format or data")
        format_tag, channels, rate, _, block_align, bits = struct.unpack(
            "<HHIIHH", fmt[:16])
        if format_tag == 65534 and len(fmt) >= 40:
            format_tag = struct.unpack("<H", fmt[24:26])[0]
        width = bits // 8
        if channels not in (1, 2) or rate <= 0 or bits not in (16, 24, 32):
            raise ValueError("Unsupported WAV channel count, rate, or bit depth")
        if block_align != channels * width or (format_tag, bits) not in (
                (1, 16), (1, 24), (1, 32), (3, 32)):
            raise ValueError("Pilot supports PCM16/24/32 or float32 WAV")
        available = data_bytes // block_align
        first = round(start_seconds * rate)
        count = (available - first if duration_seconds is None
                 else round(duration_seconds * rate))
        if (count <= 0 or first + count > available
                or (max_seconds is not None and count > max_seconds * rate)):
            raise ValueError("WAV selection is empty, out of range, or exceeds its limit")
        stream.seek(data_offset + first * block_align)
        raw = stream.read(count * block_align)
    if len(raw) != count * block_align:
        raise ValueError("WAV data is truncated")
    if format_tag == 3:
        values = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    elif bits == 16:
        values = np.frombuffer(raw, dtype="<i2").astype(np.float32) / (2 ** 15)
    elif bits == 32:
        values = np.frombuffer(raw, dtype="<i4").astype(np.float32) / (2 ** 31)
    else:
        octets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        integers = (octets[:, 0].astype(np.int32)
                    | (octets[:, 1].astype(np.int32) << 8)
                    | (octets[:, 2].astype(np.int32) << 16))
        values = np.where(integers & 0x800000, integers - 0x1000000,
                          integers).astype(np.float32) / (2 ** 23)
    return values.reshape(count, channels), rate


def process_patches(samples: np.ndarray, session, progress=None) -> np.ndarray:
    """Feed one persistent state chain, padding enough patches for model delay."""
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("Expected finite mono samples")
    patch = session.patch_size
    delay = session.delay
    if patch <= 0 or delay < 0:
        raise ValueError("Invalid model patch size or delay")
    count = 1 + (len(samples) + delay) // patch
    result = np.empty(count * patch, dtype=np.float32)
    for index in range(count):
        block = np.zeros(patch, dtype=np.float32)
        start = index * patch
        remaining = samples[start:start + patch]
        block[:len(remaining)] = remaining
        output = np.asarray(session.run_patch(block), dtype=np.float32).reshape(-1)
        if output.size != patch or not np.isfinite(output).all():
            raise RuntimeError("DenseUNet returned invalid output")
        result[start:start + patch] = output
        if progress is not None and (index + 1 == count or (index + 1) % 500 == 0):
            progress(index + 1, count)
    # The model's output is delayed relative to its input. The extra padded
    # patches above flush the tail so the returned audio keeps its alignment.
    return result[delay:delay + len(samples)]


def write_pcm24_wav(output: Path, audio: np.ndarray, rate: int) -> None:
    """Write a new 24-bit PCM WAV without optional audio I/O packages."""
    if audio.ndim != 2 or audio.shape[1] not in (1, 2) or rate <= 0:
        raise ValueError("Expected mono/stereo frames and a positive sample rate")
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) >= 1.0:
        raise ValueError("Pilot output is non-finite or would clip")
    scaled = np.rint(audio * (2 ** 23)).astype("<i4")
    packed = scaled.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        with wave.open(stream, "wb") as handle:
            handle.setnchannels(audio.shape[1])
            handle.setsampwidth(3)
            handle.setframerate(rate)
            handle.writeframes(packed)


class DenseUnetSession:
    def __init__(self, compiled):
        self.request = compiled.create_infer_request()
        self.patch_size = int(compiled.input("input").shape[1])
        input_ports = {port.get_any_name(): tuple(port.shape)
                       for port in compiled.inputs}
        output_names = {port.get_any_name() for port in compiled.outputs}
        self.states = {}
        for name, shape in input_ports.items():
            if name.startswith("inp_state_"):
                output_name = "out" + name[3:]
                if output_name not in output_names:
                    raise RuntimeError(f"DenseUNet is missing {output_name}")
                self.states[name] = np.zeros(shape, dtype=np.float32)
        if not self.states or "output" not in output_names:
            raise RuntimeError("DenseUNet state/output ports are missing")
        # Probe constant metadata with zero input, then start the real chain
        # from fresh zero states. The Audacity 3 effect likewise probes once.
        zero_inputs = {"input": np.zeros((1, self.patch_size), dtype=np.float32),
                       **self.states}
        self.request.infer(zero_inputs)
        self.delay = (int(self.request.get_tensor("delay").data.reshape(-1)[0])
                      if "delay" in output_names else 0)
        self.states = {name: np.zeros(shape, dtype=np.float32)
                       for name, shape in input_ports.items()
                       if name.startswith("inp_state_")}

    def run_patch(self, patch: np.ndarray) -> np.ndarray:
        self.request.infer({"input": patch.reshape(1, -1), **self.states})
        for name in self.states:
            self.states[name] = np.array(
                self.request.get_tensor("out" + name[3:]).data, copy=True)
        return np.array(self.request.get_tensor("output").data, copy=True)


def run(source: Path, output: Path, model_root: Path, device: str,
        start_seconds: float = 0.0, duration_seconds: float | None = None,
        max_seconds: float | None = 5) -> dict:
    import torch
    import torchaudio.functional

    if source.resolve() == output.resolve() or output.exists():
        raise ValueError("Output must be a new file, distinct from input")
    model_path = model_root / MODEL_NAME
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    start = time.monotonic()
    audio, rate = read_wav_selection(source, start_seconds, duration_seconds,
                                     max_seconds=max_seconds)
    if audio.shape[1] not in (1, 2) or not np.isfinite(audio).all():
        raise ValueError("Pilot requires finite mono or stereo audio")
    import openvino as ov

    core = ov.Core()
    compiled = core.compile_model(str(model_path), device)
    channels = []
    model_delays = []
    for channel in range(audio.shape[1]):
        original = audio[:, channel]
        at_model_rate = torchaudio.functional.resample(
            torch.from_numpy(original.copy()), rate, MODEL_RATE).numpy()
        session = DenseUnetSession(compiled)
        model_delays.append(session.delay)
        def progress(done, count):
            overall = (channel + done / count) / audio.shape[1]
            print(f"stage=denseunet channel={channel + 1}/{audio.shape[1]} "
                  f"patch={done}/{count} bridge_progress={overall:.4f}", flush=True)
        processed = process_patches(at_model_rate, session, progress)
        back = torchaudio.functional.resample(
            torch.from_numpy(processed), MODEL_RATE, rate).numpy()
        channels.append(np.pad(back[:len(original)],
                               (0, max(0, len(original) - len(back)))))
    result = np.column_stack(channels)
    if not np.isfinite(result).all():
        raise RuntimeError("Denoised audio contains non-finite samples")
    write_pcm24_wav(output, result, rate)
    input_rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))
    output_rms = float(np.sqrt(np.mean(np.square(result.astype(np.float64)))))
    return {"status": "pilot_complete", "device": device,
            "input_seconds": round(len(audio) / rate, 3),
            "start_seconds": round(start_seconds, 3),
            "channels": audio.shape[1],
            "model_delay_samples_16khz": model_delays,
            "rms_change_db": round(20 * math.log10(
                max(output_rms, 1e-12) / max(input_rms, 1e-12)), 3),
            "wall_seconds": round(time.monotonic() - start, 3),
            "output": str(output),
            "audacity4_adapter_implemented": max_seconds is None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--device", choices=("CPU",), default="CPU")
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--duration-seconds", type=float)
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output, args.model_root, args.device,
                         args.start_seconds, args.duration_seconds),
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
