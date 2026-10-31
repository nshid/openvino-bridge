"""Offline content-addressed cache trial on two completed AudioSR jobs.

Records actual stage inputs and outputs (not model weights or unsaved internal
operator tensors). A hit is useful only when the later output is exactly equal;
this never changes the installed effect or either saved job.
"""

from __future__ import annotations
import experiment_paths

import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np


def digest_file(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def arrays(path: Path) -> dict[str, np.ndarray]:
    saved = np.load(path, allow_pickle=False)
    if isinstance(saved, np.ndarray):
        result = {"value": np.ascontiguousarray(saved)}
    else:
        with saved:
            result = {name: np.ascontiguousarray(saved[name]) for name in saved.files}
    if not result or any(value.dtype.hasobject or not np.isfinite(value).all()
                         for value in result.values()):
        raise ValueError(f"Invalid stage tensor: {path}")
    return result


class CacheTrial:
    def __init__(self, folder: Path, byte_limit: int, reuse_existing: bool = False,
                 eligible_keys: set[str] | None = None):
        self.folder = folder
        self.folder.mkdir(exist_ok=reuse_existing)
        self.stored_bytes = (sum(path.stat().st_size for path in self.folder.glob("*.npz"))
                             if reuse_existing else 0)
        self.byte_limit = self.stored_bytes if reuse_existing else byte_limit
        self.eligible_keys = eligible_keys
        self.records: list[dict] = []

    def record(self, run: int, stage: str, window: str, scope: str,
               inputs: dict[str, np.ndarray], outputs: dict[str, np.ndarray]):
        started = time.perf_counter()
        key = hashlib.sha256()
        key.update(json.dumps(["stage-cache-v1", stage, scope],
                              separators=(",", ":")).encode())
        for name, value in sorted(inputs.items()):
            value = np.ascontiguousarray(value)
            key.update(name.encode())
            key.update(value.dtype.str.encode())
            key.update(json.dumps(value.shape).encode())
            key.update(value.tobytes())
        key_seconds = time.perf_counter() - started
        path = self.folder / f"{key.hexdigest()}.npz"
        hit = path.is_file() and (run == 0 or self.eligible_keys is None
                                  or key.hexdigest() in self.eligible_keys)
        exact = None
        lookup_seconds = 0.0
        store_seconds = 0.0
        stored = False
        if hit:
            started = time.perf_counter()
            with np.load(path, allow_pickle=False) as saved:
                exact = ({f"out_{name}" for name in outputs}.issubset(saved.files)
                         and all(np.array_equal(saved[f"out_{name}"], value)
                                 for name, value in outputs.items()))
            lookup_seconds = time.perf_counter() - started
        elif self.stored_bytes < self.byte_limit:
            started = time.perf_counter()
            payload = {f"in_{name}": value for name, value in inputs.items()}
            payload.update({f"out_{name}": value for name, value in outputs.items()})
            pending = path.with_suffix(".npz.pending")
            with pending.open("wb") as stream:
                np.savez_compressed(stream, **payload)
            if pending.stat().st_size + self.stored_bytes <= self.byte_limit:
                pending.replace(path)
                self.stored_bytes += path.stat().st_size
                stored = True
            else:
                pending.unlink()
            store_seconds = time.perf_counter() - started
        self.records.append({"run": run, "stage": stage, "window": window,
                             "key": key.hexdigest(), "hit": hit, "exact_output": exact,
                             "stored": stored, "key_seconds": round(key_seconds, 6),
                             "lookup_seconds": round(lookup_seconds, 6),
                             "store_seconds": round(store_seconds, 6),
                             "input_bytes": sum(value.nbytes for value in inputs.values()),
                             "output_bytes": sum(value.nbytes for value in outputs.values())})


def analyze_job(trial: CacheTrial, run: int, root: Path, torch) -> dict:
    manifest = json.loads((root / "run.json").read_text(encoding="utf-8"))
    input_path = root.parent / "input.wav"
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    import soundfile as sf
    audio, rate = sf.read(input_path, dtype="float32", always_2d=True)
    if rate != 48000 or audio.shape[1] != manifest["channels"]:
        raise ValueError("Unexpected saved AudioSR input format")
    checkpoint_scope = digest_file(Path(manifest["vocoder_checkpoint"]))
    conditioner_scope = manifest.get("conditioner_model", "")
    model_root = Path(manifest["models"])
    feature_scope = digest_file(model_root / "mel_24000_cpu.raw")
    windows = 0
    for fixture_path in sorted(root.glob("stage-reuse-*/channel_*_chunk_*/conditioner_fixture.npz")):
        item = fixture_path.parent
        match = re.fullmatch(r"channel_(\d+)_chunk_(\d+)", item.name)
        if not match:
            raise ValueError(f"Unexpected stage fixture folder: {item}")
        channel, index = (int(part) for part in match.groups())
        frames = int(item.parent.name.split("-")[2])
        prefix = f"channel_{channel:02d}.chunk_{index:05d}"
        suffix = ".tail256" if frames == 256 else ""
        hybrid = root / f"{prefix}{suffix}.hybrid-vocoder"
        chunk_path = root / f"{prefix}.npy"
        if not hybrid.is_dir() or not chunk_path.is_file():
            raise FileNotFoundError(f"Saved result missing for {prefix}")
        window = f"{prefix}:{frames}"
        start = index * (int(manifest["chunk_samples"]) - int(manifest["overlap_samples"]))
        raw = np.ascontiguousarray(audio[start:start + int(manifest["chunk_samples"]), channel])
        prepared = arrays(hybrid / "prepared.npz")
        trial.record(run, "prepare", window, feature_scope,
                     {"raw": raw, "frames": np.asarray([frames], dtype=np.int32)},
                     prepared)
        conditioner = arrays(fixture_path)
        trial.record(run, "conditioner", window, conditioner_scope,
                     conditioner, arrays(item / "condition.npy"))
        with np.load(item / "ddim_fixture.npz", allow_pickle=False) as saved:
            cond, start_latent = saved["cond"].copy(), saved["start"].copy()
            noises, times = saved["noises"].copy(), saved["times"].copy()
            at, ap, sigmas = (saved[name].copy() for name in
                              ("alpha_t", "alpha_prev", "sigmas"))
            guidance = saved["guidance"].copy()
        identity = json.loads((item / "steps" / "identity.json").read_text(encoding="utf-8"))
        sample = start_latent
        for step in range(len(times)):
            next_sample = arrays(item / "steps" / f"step_{step + 1:03d}.npy")["value"]
            scheduler_index = len(times) - step - 1
            trial.record(run, "ddim_step", f"{window}:step_{step + 1:03d}",
                         identity["model_sha256"],
                         {"sample": sample, "condition": cond, "noise": noises[step],
                          "time": times[scheduler_index:scheduler_index + 1],
                          "alpha_t": at[scheduler_index:scheduler_index + 1],
                          "alpha_prev": ap[scheduler_index:scheduler_index + 1],
                          "sigma": sigmas[scheduler_index:scheduler_index + 1],
                          "guidance": guidance},
                         {"sample": next_sample})
            sample = next_sample
        decoded = arrays(hybrid / "decoded.npz")
        trial.record(run, "vae", window, checkpoint_scope,
                     {"latent": sample}, decoded)
        from audio_sr_vocoder_window_reuse_trial import _mel_for_window
        mel = _mel_for_window(torch, hybrid).numpy()
        tiles = []
        for tile in range(frames // 128):
            start_tile = tile * 128
            context = np.ascontiguousarray(mel[:, max(0, start_tile - 64):
                                               min(frames, start_tile + 192), :])
            tile_output = arrays(hybrid / f"vocoder_tile_{tile:03d}.npz")
            trial.record(run, "vocoder_tile", f"{window}:tile_{tile}", checkpoint_scope,
                         {"mel_context": context}, tile_output)
            tiles.append(tile_output["waveform"])
        generated = arrays(hybrid / "vocoder.npz")
        if not np.array_equal(np.concatenate(tiles, axis=-1), generated["waveform"]):
            raise ValueError(f"Saved vocoder tiles do not match assembled waveform: {window}")
        trial.record(run, "postprocess", window, "postprocess-v1",
                     {"waveform": generated["waveform"],
                      "lowpass_wave": prepared["lowpass_wave"],
                      "actual_samples": np.asarray([min(raw.size, frames * 480)],
                                                   dtype=np.int32)},
                     arrays(chunk_path))
        windows += 1
    if windows != int(manifest["channels"]) * 3:
        raise ValueError(f"Expected all six saved stereo windows; found {windows}")
    return {"windows": windows, "steps": manifest["steps"],
            "input_sha256": digest_file(input_path), "source": str(root)}


def run(args) -> dict:
    if args.output_dir.exists() and not args.reuse_existing:
        raise FileExistsError(f"Use a fresh cache trial directory: {args.output_dir}")
    if any(args.output_dir.resolve().is_relative_to(root.resolve())
           for root in args.work_dirs):
        raise ValueError("Cache output must not be inside a production job")
    args.output_dir.mkdir(parents=True, exist_ok=args.reuse_existing)
    import torch
    eligible_keys = None
    if args.reuse_existing:
        original = json.loads((args.output_dir / "report.json").read_text(encoding="utf-8"))
        eligible_keys = {row["key"] for row in original["records"]
                         if row["run"] == 0 and row["stored"]}
    trial = CacheTrial(args.output_dir / "values", args.max_cache_mib * 1024**2,
                       reuse_existing=args.reuse_existing,
                       eligible_keys=eligible_keys)
    jobs = [analyze_job(trial, index, root, torch)
            for index, root in enumerate(args.work_dirs)]
    if jobs[0]["input_sha256"] != jobs[1]["input_sha256"]:
        raise ValueError("The selected jobs did not use identical input WAV bytes")
    summary = {}
    for stage in sorted({row["stage"] for row in trial.records}):
        rows = [row for row in trial.records if row["stage"] == stage and row["run"] == 1]
        hits = [row for row in rows if row["hit"]]
        summary[stage] = {"second_run_calculations": len(rows), "cache_hits": len(hits),
                          "exact_hits": sum(row["exact_output"] is True for row in hits),
                          "divergent_hits": sum(row["exact_output"] is False for row in hits),
                          "hit_lookup_seconds": round(sum(row["key_seconds"] + row["lookup_seconds"]
                                                          for row in hits), 4)}
    report = {"status": "analyzed", "production_modified": False,
              "scope": "saved stage-boundary tensors and each DDIM step; no internal ONNX nodes",
              "jobs": jobs, "cache_bytes": trial.stored_bytes,
              "cache_limit_bytes": trial.byte_limit, "summary": summary,
              "warning": "Hit counts are not processing-speedup measurements; compare actual stage compute time with lookup time before enabling a production cache.",
              "records": trial.records}
    report_path = args.output_dir / ("report-rechecked.json" if args.reuse_existing
                                     else "report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "summary": summary,
                      "cache_bytes": trial.stored_bytes, "report": str(report_path)},
                     indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dirs", nargs=2, type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-cache-mib", type=int, default=256)
    parser.add_argument("--reuse-existing", action="store_true",
                        help="Recheck an existing trial cache without adding values")
    args = parser.parse_args()
    if not 32 <= args.max_cache_mib <= 1024:
        parser.error("Cache limit must be 32..1024 MiB")
    run(args)


if __name__ == "__main__":
    main()
