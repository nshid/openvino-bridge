"""Isolated 4-vs-12-window DirectML stage-session reuse benchmark.

Uses immutable fixtures from a completed Audacity job. All checkpoints and
reports are written to a fresh trial directory, never to the source job.
"""

from __future__ import annotations
import experiment_paths

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def save_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def source_items(work_dir: Path, stage: str) -> list[dict]:
    groups = sorted(work_dir.glob("stage-reuse-512-*/"))
    if len(groups) != 3:
        raise ValueError(f"Expected three completed four-window groups; found {len(groups)}")
    items = []
    for group in groups:
        data = json.loads((group / f"{stage}-batch.json").read_text(encoding="utf-8"))
        if data["stage"] != stage or len(data["items"]) != 4:
            raise ValueError(f"Unexpected source manifest: {group}")
        for item in data["items"]:
            if not Path(item["fixture"]).is_file():
                raise FileNotFoundError(item["fixture"])
            items.append(item)
    if len(items) != 12:
        raise ValueError("Expected exactly twelve saved fixtures")
    return items


def result_path(item: dict, stage: str) -> Path:
    if stage == "conditioner":
        return Path(item["output"])
    paths = sorted(Path(item["step_dir"]).glob("step_*.npy"))
    if not paths:
        raise FileNotFoundError(f"No DDIM checkpoints in {item['step_dir']}")
    return paths[-1]


def compare(left: Path, right: Path) -> dict:
    a = np.load(left, allow_pickle=False)
    b = np.load(right, allow_pickle=False)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"Invalid outputs: {left}, {right}")
    diff = a.astype(np.float64) - b.astype(np.float64)
    rmse = math.sqrt(float(np.mean(diff * diff)))
    scale = math.sqrt(float(np.mean(a.astype(np.float64) ** 2)))
    return {"exact": bool(np.array_equal(a, b)), "rmse": rmse,
            "relative_rmse": rmse / max(scale, 1e-12),
            "max_abs_difference": float(np.max(np.abs(diff)))}


def run(args: argparse.Namespace) -> dict:
    if args.output_dir.exists():
        raise FileExistsError(f"Use a fresh trial directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    report_path = args.output_dir / "report.json"
    report = {"status": "running", "production_modified": False,
              "source_work_dir": str(args.work_dir), "stages": {}}
    save_report(report_path, report)
    worker = experiment_paths.runtime_file("audio_sr_gpu_stage_batch_worker.py")
    try:
        for stage in args.stages:
            source = source_items(args.work_dir, stage)
            stage_report = {"arms": {}, "comparison": []}
            report["stages"][stage] = stage_report
            for arm, size in (("four", 4), ("long", args.max_windows)):
                arm_dir = args.output_dir / stage / arm
                arm_dir.mkdir(parents=True)
                arm_report = {"group_size": size, "groups": [], "outputs": []}
                stage_report["arms"][arm] = arm_report
                arm_started = time.perf_counter()
                for start in range(0, len(source), size):
                    group_dir = arm_dir / f"group_{start // size:02d}"
                    group_dir.mkdir()
                    items = []
                    for index, original in enumerate(source[start:start + size], start):
                        item = {"fixture": original["fixture"]}
                        if stage == "conditioner":
                            item["output"] = str(group_dir / f"item_{index:02d}" / "condition.npy")
                        else:
                            item["step_dir"] = str(group_dir / f"item_{index:02d}" / "steps")
                        items.append(item)
                    manifest = group_dir / "manifest.json"
                    manifest.write_text(json.dumps({"stage": stage, "items": items}, indent=2),
                                        encoding="utf-8")
                    cmd = [str(args.onnx_python), str(worker), "--stage", stage,
                           "--batch-manifest", str(manifest), "--model",
                           str(args.conditioner_model if stage == "conditioner" else args.ddpm_dir),
                           "--precision", "fp32", "--min-free-gib", str(args.min_free_gib),
                           "--experimental-max-items", str(size), "--fast-unprofiled",
                           "--confirm-gpu-risk"]
                    if args.allow_short_tail:
                        cmd.append("--allow-short-tail")
                    log = group_dir / "worker.log"
                    print(f"trial=start stage={stage} arm={arm} group={start // size} items={len(items)}",
                          flush=True)
                    started = time.perf_counter()
                    with log.open("w", encoding="utf-8") as stream:
                        try:
                            result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                                    timeout=args.timeout_seconds, check=False)
                        except subprocess.TimeoutExpired as exc:
                            raise RuntimeError(f"Worker timed out; see {log}") from exc
                    elapsed = round(time.perf_counter() - started, 3)
                    arm_report["groups"].append({"seconds": elapsed, "exit_code": result.returncode,
                                                 "log": str(log)})
                    save_report(report_path, report)
                    if result.returncode:
                        raise RuntimeError(f"Worker failed; see {log}")
                    for item in items:
                        arm_report["outputs"].append(str(result_path(item, stage)))
                    print(f"trial=complete stage={stage} arm={arm} group={start // size} "
                          f"seconds={elapsed}", flush=True)
                arm_report["wall_seconds"] = round(time.perf_counter() - arm_started, 3)
                save_report(report_path, report)
            baseline = stage_report["arms"]["four"]
            candidate = stage_report["arms"]["long"]
            stage_report["comparison"] = [compare(Path(a), Path(b)) for a, b in zip(
                baseline["outputs"], candidate["outputs"], strict=True)]
            stage_report["speedup"] = round(baseline["wall_seconds"] /
                                             candidate["wall_seconds"], 3)
            stage_report["max_relative_rmse"] = max(
                item["relative_rmse"] for item in stage_report["comparison"])
            save_report(report_path, report)
        report["status"] = "measured"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save_report(report_path, report)
        print(f"trial=report path={report_path}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--onnx-python", type=Path, required=True)
    parser.add_argument("--conditioner-model", type=Path, required=True)
    parser.add_argument("--ddpm-dir", type=Path, required=True)
    parser.add_argument("--max-windows", type=int, choices=(8, 12), default=12)
    parser.add_argument("--stages", nargs="+", choices=("conditioner", "ddim"),
                        default=("conditioner", "ddim"))
    parser.add_argument("--min-free-gib", type=float, default=4.0)
    parser.add_argument("--timeout-seconds", type=int, default=1200)
    parser.add_argument("--allow-short-tail", action="store_true")
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({"status": result["status"], "stages": {
        stage: {"speedup": data["speedup"], "max_relative_rmse": data["max_relative_rmse"]}
        for stage, data in result["stages"].items()}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
