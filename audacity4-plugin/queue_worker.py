"""Process one WAV queued by the Audacity 4 Nyquist AudioSR plug-in.

The worker is deliberately opt-in. The Nyquist plug-in never starts Python or
holds Audacity open for the long inference job.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys


def queued_jobs(queue_dir: Path) -> list[Path]:
    return sorted(queue_dir.glob("*.wav.ready"), key=lambda path: path.stat().st_mtime)


def job_paths(marker: Path, output_dir: Path, steps: int) -> tuple[Path, Path]:
    if not marker.name.endswith(".wav.ready"):
        raise ValueError("Expected a .wav.ready marker")
    source = marker.with_suffix("")
    target = output_dir / f"{source.stem}.AudioSR-{steps}step.wav"
    return source, target


def check_source(source: Path, marker: Path) -> None:
    if marker.read_text(encoding="ascii").strip() != "audiosr-queue-v1":
        raise ValueError(f"Invalid queue marker: {marker}")
    if not source.is_file() or source.stat().st_size < 44:
        raise ValueError(f"Queued WAV is missing or empty: {source}")
    with source.open("rb") as handle:
        header = handle.read(12)
    if header[:4] not in (b"RIFF", b"RF64") or header[8:12] != b"WAVE":
        raise ValueError(f"Queued file is not a WAV: {source}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True,
                        help="Machine-specific ov_bridge JSON configuration")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--timeout-seconds", type=int, default=10800)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.steps <= 100 or args.threads < 1 or args.timeout_seconds <= 0:
        parser.error("steps must be 1..100; threads and timeout must be positive")
    if not args.config.is_file():
        parser.error(f"Configuration not found: {args.config}")
    jobs = queued_jobs(args.queue_dir)
    if not jobs:
        print(f"queue=empty folder={args.queue_dir}", flush=True)
        return 2
    marker = jobs[0]
    source, output = job_paths(marker, args.output_dir, args.steps)
    check_source(source, marker)
    work_dir = Path(str(output) + ".audiosr-work")
    if output.exists():
        raise FileExistsError(f"Output already exists; no overwrite: {output}")
    bridge = Path(__file__).resolve().parent.parent / "ov_bridge.py"
    command = [sys.executable, str(bridge), "--config", str(args.config),
               "super-resolve", "--input", str(source), "--output", str(output),
               "--steps", str(args.steps), "--threads", str(args.threads),
               "--overall-timeout-seconds", str(args.timeout_seconds)]
    if work_dir.exists():
        command.append("--resume")
    if args.dry_run:
        command.append("--dry-run")
    print(f"queue=selected source={source}", flush=True)
    print(f"output={output}", flush=True)
    if args.dry_run:
        print("queue=dry-run marker retained; no inference", flush=True)
        return subprocess.run(command, check=False).returncode
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log = args.output_dir / f"{source.stem}.AudioSR-{args.steps}step.{datetime.now():%Y%m%d-%H%M%S}.log"
    print(f"log={log}", flush=True)
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace")
        assert process.stdout is not None
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                handle.write(line)
                handle.flush()
            code = process.wait()
        except KeyboardInterrupt:
            if process.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                   capture_output=True, check=False)
                else:
                    process.kill()
                process.wait(timeout=10)
            print("queue=interrupted marker retained", flush=True)
            return 130
    if code != 0 or not output.is_file():
        print(f"queue=failed code={code} marker retained for retry", flush=True)
        return code or 1
    marker.rename(marker.with_suffix(".done"))
    print(f"queue=complete import={output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
