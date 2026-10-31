"""Run AudioSR's vocoder as resumable OpenVINO GPU subgraphs.

Each invocation processes exactly one segment and writes its output atomically.
The model is never compiled as one full GPU graph by this tool. Run each segment
in its own process so a native plugin failure is isolated and completed
checkpoints can be reused.
"""
from __future__ import annotations
import experiment_paths

import argparse
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import openvino as ov

# These are residual-block group boundaries in Audacity/OpenVINO's AudioSR
# vocoder IR. A group comprises one upsampling stage and four residual blocks.
BOUNDARIES = (
    "/resblocks.3/Add_2",
    "/resblocks.7/Add_2",
    "/resblocks.11/Add_2",
    "/resblocks.15/Add_2",
    "/resblocks.19/Add_2",
)
SEGMENT_COUNT = len(BOUNDARIES) + 1


def log(message: str) -> None:
    print(message, flush=True)


def atomic_save(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)
    log(f"checkpoint={path}")


def load_array(path: Path, key: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if key not in archive:
            raise ValueError(f"Checkpoint {path} has no {key!r} array")
        value = np.asarray(archive[key], dtype=np.float32).copy()
    if not np.isfinite(value).all():
        raise ValueError(f"Checkpoint {path}:{key} contains NaN or infinity")
    return value


def source_signature(work: Path, frames: int) -> str:
    """Bind resumable segment files to the exact decoded input and frame size."""
    digest = hashlib.sha256()
    digest.update(f"frames={frames};".encode("ascii"))
    for filename, key in (("decoded.npz", "decoded"), ("prepared.npz", "lowpass_mel")):
        path = work / filename
        with np.load(path, allow_pickle=False) as archive:
            value = np.asarray(archive[key], dtype=np.float32)
        digest.update(filename.encode("utf-8"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def initial_vocoder_input(work: Path, frames: int) -> np.ndarray:
    """Reproduce the bridge's current decoded/low-pass conditioning exactly."""
    with np.load(work / "decoded.npz", allow_pickle=False) as archive:
        decoded = np.asarray(archive["decoded"], dtype=np.float32).copy()
    with np.load(work / "prepared.npz", allow_pickle=False) as archive:
        lowpass_mel = np.asarray(archive["lowpass_mel"], dtype=np.float32).copy()
    if decoded.shape != (1, 1024, 256) or lowpass_mel.shape != (1024, 256):
        raise ValueError(
            "Expected decoded=(1,1024,256) and lowpass_mel=(1024,256); "
            f"got {decoded.shape} and {lowpass_mel.shape}"
        )

    decoded = decoded[:, :frames, :]
    lowpass_mel = lowpass_mel[:frames, :]
    mel_energy = np.exp(lowpass_mel).sum(axis=0).cumsum(axis=0)
    total = float(mel_energy[-1])
    cutoff = 256
    if np.isfinite(total) and total > 1e-12:
        threshold = total * 0.985
        for i in range(1, mel_energy.size + 1):
            if float(mel_energy[-i]) < threshold:
                cutoff = max(0, mel_energy.size - i)
                break
    decoded[:, :, :cutoff] = lowpass_mel[None, :, :cutoff]
    result = np.ascontiguousarray(decoded.transpose(0, 2, 1), dtype=np.float32)
    log(f"input=vocoder-mel shape={result.shape} lowband_cutoff_mel={cutoff}")
    return result


def make_segment(model_path: Path, segment_index: int, frames: int):
    """Cut one contiguous graph interval at an explicit tensor boundary."""
    model = ov.Core().read_model(model_path)
    if frames != 1024:
        model.reshape({model.input(0): [1, 256, frames]})
    ops = [node for node in model.get_ordered_ops()]
    by_name = {node.get_friendly_name(): node for node in ops}
    required = set(BOUNDARIES)
    missing = sorted(required - by_name.keys())
    if missing:
        raise ValueError(f"Model IR is missing expected AudioSR boundaries: {missing}")

    start_name = BOUNDARIES[segment_index - 1] if segment_index else None
    end_name = BOUNDARIES[segment_index] if segment_index < len(BOUNDARIES) else None
    if end_name is None:
        end_output = model.output(0)
        end_label = "model-output"
    else:
        end_node = by_name[end_name]
        end_output = end_node.output(0)
        end_label = end_name

    if start_name is None:
        segment = ov.Model([end_output], model.get_parameters(),
                           f"audiosr_vocoder_segment_{segment_index:02d}")
        input_label = "original-mel-input"
    else:
        start_output = by_name[start_name].output(0)
        consumers = list(start_output.get_target_inputs())
        if not consumers:
            raise ValueError(f"Boundary {start_name!r} has no downstream consumers")
        parameter = ov.opset13.parameter(
            start_output.get_shape(), start_output.get_element_type(),
            name=f"segment_{segment_index:02d}_input",
        )
        replacement = parameter.output(0)
        for consumer in consumers:
            consumer.replace_source_output(replacement)
        segment = ov.Model([end_output], [parameter],
                           f"audiosr_vocoder_segment_{segment_index:02d}")
        input_label = start_name

    segment.validate_nodes_and_infer_types()
    if len(segment.inputs) != 1 or len(segment.outputs) != 1:
        raise RuntimeError(
            f"Segment {segment_index} unexpectedly has {len(segment.inputs)} inputs "
            f"and {len(segment.outputs)} outputs"
        )
    return segment, input_label, end_label


def run_segment(args: argparse.Namespace) -> None:
    work = Path(args.work_dir)
    model_path = Path(args.models) / "vocoder.xml"
    if not model_path.is_file():
        raise FileNotFoundError(f"AudioSR vocoder IR not found: {model_path}")

    started = time.perf_counter()
    idx = args.segment
    signature = source_signature(work, args.frames)
    if idx == 0:
        value = initial_vocoder_input(work, args.frames)
    else:
        input_path = work / f"vocoder_{args.frames:04d}_segment_{idx - 1:02d}.npz"
        with np.load(input_path, allow_pickle=False) as archive:
            if "run_id" not in archive or str(archive["run_id"].item()) != signature:
                raise ValueError(
                    f"Checkpoint {input_path} is from a different input or frame size; "
                    "start again at segment 0 in a clean work directory"
                )
            value = np.asarray(archive["tensor"], dtype=np.float32).copy()
        if not np.isfinite(value).all():
            raise ValueError(f"Checkpoint {input_path} contains NaN or infinity")

    log(f"stage=graph-cut-start segment={idx}")
    segment, input_label, output_label = make_segment(model_path, idx, args.frames)
    log(f"stage=graph-cut-complete segment={idx}")
    expected_shape = tuple(segment.input(0).get_shape())
    if tuple(value.shape) != expected_shape:
        raise ValueError(
            f"Segment {idx} input shape mismatch: checkpoint {value.shape}, "
            f"model expects {expected_shape} (boundary {input_label})"
        )
    if segment.input(0).get_element_type() != ov.Type.f32:
        raise ValueError(f"Unexpected segment input type: {segment.input(0).get_element_type()}")

    core = ov.Core()
    cache_dir = work / "openvino_compiled_cache_segments"
    cache_dir.mkdir(parents=True, exist_ok=True)
    core.set_property({ov.properties.cache_dir(): str(cache_dir)})
    config = {}
    if args.device.upper().startswith("CPU"):
        config[ov.properties.inference_num_threads()] = args.threads
        config[ov.properties.num_streams()] = 1

    log(
        f"segment={idx + 1}/{SEGMENT_COUNT} input_boundary={input_label} "
        f"output_boundary={output_label} input_shape={value.shape} device={args.device}"
    )
    log(f"stage=compile-start cache={cache_dir}")
    compile_started = time.perf_counter()
    compiled = core.compile_model(segment, args.device, config)
    log(f"stage=compile-complete elapsed_seconds={time.perf_counter() - compile_started:.3f}")

    log("stage=inference-start")
    inference_started = time.perf_counter()
    result = compiled({compiled.input(0): value})
    output = np.asarray(result[compiled.output(0)], dtype=np.float32)
    if not np.isfinite(output).all():
        raise RuntimeError(f"Segment {idx} produced NaN or infinity")
    log(
        f"stage=inference-complete elapsed_seconds={time.perf_counter() - inference_started:.3f} "
        f"output_shape={output.shape}"
    )

    destination = work / f"vocoder_{args.frames:04d}_segment_{idx:02d}.npz"
    atomic_save(destination, tensor=output, run_id=np.asarray(signature))
    if idx == SEGMENT_COUNT - 1 and args.frames == 1024:
        # Preserve compatibility with audio_sr_stage_probe.py postprocess.
        atomic_save(work / "vocoder.npz", waveform=output)
    log(f"stage=segment-complete elapsed_seconds={time.perf_counter() - started:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, help="Directory containing vocoder.xml")
    parser.add_argument("--work-dir", required=True, help="AudioSR stage-probe work directory")
    parser.add_argument("--segment", type=int, choices=range(SEGMENT_COUNT),
                        help=f"Segment index 0..{SEGMENT_COUNT - 1}; each index runs in isolation")
    parser.add_argument("--frames", type=int, choices=(128, 256, 512, 1024), default=1024,
                        help="Input time frames; begin with 128 for a low-risk smoke test")
    parser.add_argument("--device", default="GPU", help="OpenVINO device, default GPU")
    parser.add_argument("--threads", type=int, default=2,
                        help="CPU thread limit; GPU plugin ignores this setting")
    parser.add_argument("--list-segments", action="store_true",
                        help="Print the fixed partition plan and exit")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    if args.list_segments:
        for index in range(SEGMENT_COUNT):
            start = "original-mel-input" if index == 0 else BOUNDARIES[index - 1]
            end = BOUNDARIES[index] if index < len(BOUNDARIES) else "model-output"
            print(f"{index}: {start} -> {end}")
        return
    if args.segment is None:
        parser.error("--segment is required unless --list-segments is used")
    run_segment(args)


if __name__ == "__main__":
    main()
