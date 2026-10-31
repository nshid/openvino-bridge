"""CPU-only equivalence check for batched AudioSR front-end fixtures."""

from __future__ import annotations
import experiment_paths

import argparse
import json
from pathlib import Path
import sys
import tempfile
import types

import numpy as np
import soundfile as sf
import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, required=True)
    args = parser.parse_args()
    if "openvino" not in sys.modules:
        try:
            import openvino  # noqa: F401
        except ImportError:
            stub = types.ModuleType("openvino")
            stub.opset13 = types.SimpleNamespace()
            sys.modules["openvino"] = stub
    import audio_sr_runner as sr

    work = args.job_dir / "output.wav.audiosr-work"
    manifest = json.loads((work / "run.json").read_text(encoding="utf-8"))
    input_audio, rate = sf.read(args.job_dir / "input.wav", dtype="float32",
                                always_2d=True)
    if rate != sr.SAMPLE_RATE or input_audio.shape != (manifest["samples"], 2):
        raise RuntimeError("Saved input is not the expected stereo 48-kHz fixture")
    wav = torch.from_numpy(input_audio.T.copy())
    torch.set_num_threads(1)
    mel_basis = sr.load_mel_basis(Path(manifest["models"]))
    starts = [0]
    while starts[-1] + manifest["chunk_samples"] < manifest["samples"]:
        starts.append(starts[-1] + manifest["chunk_samples"] - manifest["overlap_samples"])
    with tempfile.TemporaryDirectory(prefix="audiosr-stage-reuse-",
                                     dir=Path(__file__).parent / "trial-output") as scratch:
        for channel, index in ((0, 0), (0, len(starts) - 1),
                               (1, 0), (1, len(starts) - 1)):
            start = starts[index]
            short = index == len(starts) - 1
            window = sr.TAIL_CHUNK_SAMPLES if short else manifest["chunk_samples"]
            prefix = f"channel_{channel:02d}.chunk_{index:05d}"
            if short:
                prefix += ".tail256"
            item = sr._prepare_stage_reuse_item(
                wav[channel, start:start + manifest["chunk_samples"]],
                mel_basis, window, manifest["seed"] + channel * len(starts) + index,
                Path(scratch) / prefix)
            original_fixture = work / f"{prefix}.after_ddim.conditioner" / "fixture.npz"
            original_prepared = work / f"{prefix}.hybrid-vocoder" / "prepared.npz"
            with np.load(item["fixture"], allow_pickle=False) as actual, \
                    np.load(original_fixture, allow_pickle=False) as reference:
                if not all(np.array_equal(actual[name], reference[name])
                           for name in ("mel", "noise")):
                    raise RuntimeError(f"Conditioner fixture differs: {prefix}")
            with np.load(original_prepared, allow_pickle=False) as reference:
                if not all(np.array_equal(item[name], reference[name])
                           for name in ("lowpass_wave", "lowpass_mel")):
                    raise RuntimeError(f"Prepared conditioning differs: {prefix}")
            condition = np.load(
                work / f"{prefix}.after_ddim.conditioner" / "condition.npy",
                allow_pickle=False)
            arrays = sr._directml_fixture_arrays(
                condition, manifest["steps"], manifest["guidance"],
                sr._sampler_generator_after_encode(
                    manifest["seed"] + channel * len(starts) + index,
                    tuple(condition.shape)))
            with np.load(work / f"{prefix}.after_ddim.directml" / "fixture.npz",
                         allow_pickle=False) as reference:
                if set(reference.files) != set(arrays) or any(
                        not np.array_equal(arrays[name], reference[name])
                        for name in arrays):
                    raise RuntimeError(f"DDIM fixture differs: {prefix}")
            print(f"fixture=exact channel={channel} chunk={index} frames={window // sr.HOP}",
                  flush=True)
    print("stage-reuse-front-end-and-ddim-fixtures=exact", flush=True)


if __name__ == "__main__":
    main()
