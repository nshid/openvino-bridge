"""Isolated stereo vocoder-context A/B using an existing 100-step AudioSR job.

The diffusion/VAE result is held fixed. Only vocoder tile context changes;
the two mono outputs are trimmed and interleaved without normalization.
"""

from __future__ import annotations
import experiment_paths

import argparse
import json
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np

from audio_sr_parallel_tile_trial import _stop_tree, _validate_paths


def merge_stereo(left: Path, right: Path, destination: Path, samples: int) -> None:
    channels = []
    for source in (left, right):
        with wave.open(str(source), "rb") as reader:
            if (reader.getnchannels() != 1 or reader.getsampwidth() != 2
                    or reader.getframerate() != 48000 or reader.getnframes() < samples):
                raise ValueError(f"Invalid mono A/B audio: {source}")
            channels.append(np.frombuffer(reader.readframes(samples), dtype="<i2"))
    if any(channel.size != samples for channel in channels):
        raise ValueError("Mono A/B audio is shorter than the job")
    stereo = np.stack(channels, axis=1).astype("<i2", copy=False)
    with wave.open(str(destination), "wb") as writer:
        writer.setnchannels(2)
        writer.setsampwidth(2)
        writer.setframerate(48000)
        writer.writeframes(stereo.tobytes())


def run(args: argparse.Namespace) -> int:
    if not args.confirm_job_stopped or not args.confirm_gpu_risk:
        raise ValueError("Close Audacity and confirm the isolated GPU trial")
    manifest_path = args.work_dir / "run.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = manifest.get("samples")
    if (manifest.get("steps") != 100 or manifest.get("channels") != 2
            or manifest.get("sample_rate") != 48000
            or not isinstance(samples, int) or samples <= 0):
        raise ValueError("Expected a complete 100-step, 48 kHz stereo AudioSR job")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a fresh output directory: {args.output_dir}")
    checkpoint = Path(manifest["vocoder_checkpoint"])
    for path in (checkpoint, args.gpu_python, args.generator_source):
        if not path.is_file():
            raise FileNotFoundError(path)
    sources = [args.work_dir / f"channel_{channel:02d}.chunk_00000.hybrid-vocoder"
               for channel in range(2)]
    for source in sources:
        _validate_paths(source, args.output_dir)
        if not all((source / f"vocoder_tile_{tile:03d}.npz").is_file()
                   for tile in range(4)):
            raise FileNotFoundError(f"Incomplete saved vocoder window: {source}")
    args.output_dir.mkdir(parents=True)
    results = []
    runner = Path(__file__).with_name("audio_sr_vocoder_context_trial.py")
    for channel, source in enumerate(sources):
        output = args.output_dir / f"channel_{channel:02d}"
        order = (64, 32) if channel == 0 else (32, 64)
        command = [sys.executable, str(runner), "--work-dir", str(source),
                   "--output-dir", str(output), "--gpu-python", str(args.gpu_python),
                   "--checkpoint", str(checkpoint),
                   "--generator-source", str(args.generator_source),
                   "--contexts", *(str(value) for value in order),
                   "--confirm-job-stopped", "--confirm-gpu-risk"]
        print(f"trial=channel-start channel={channel} order={order}", flush=True)
        log_path = args.output_dir / f"channel_{channel:02d}.log"
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       cwd=Path(__file__).parent)
            try:
                code = process.wait(timeout=480)
            finally:
                _stop_tree(process)
        if code:
            raise RuntimeError(f"Channel {channel} failed; see {log_path}")
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        results.append(report)
        print(f"trial=channel-complete channel={channel} "
              f"context_32_seconds={report['contexts']['32']['inference_seconds']} "
              f"context_64_seconds={report['contexts']['64']['inference_seconds']}",
              flush=True)
    audio = {}
    for context in (64, 32):
        destination = args.output_dir / f"context_{context:02d}_100step_stereo.wav"
        merge_stereo(
            Path(results[0]["contexts"][str(context)]["audio"]),
            Path(results[1]["contexts"][str(context)]["audio"]),
            destination, samples)
        audio[str(context)] = str(destination)
    timing = {str(context): round(sum(
        result["contexts"][str(context)]["inference_seconds"] for result in results), 3)
        for context in (64, 32)}
    report = {"status": "measured", "production_modified": False,
              "source_steps": 100, "source_samples": samples,
              "note": "Raw vocoder-only stereo A/B; not the final AudioSR postprocessed waveform.",
              "contexts": results, "inference_seconds": timing,
              "speedup_32_vs_64": round(timing["64"] / timing["32"], 3),
              "audio": audio}
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "contexts"},
                     indent=2), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-python", type=Path, required=True)
    parser.add_argument("--generator-source", type=Path, required=True)
    parser.add_argument("--confirm-job-stopped", action="store_true")
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    args = parser.parse_args()
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"trial=error type={type(exc).__name__} detail={exc}",
              file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
