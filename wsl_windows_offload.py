"""Opt-in WSL AudioSR dispatch to an installed Windows bridge.

The Windows bridge retains ownership of its GPU workers and system sleep request.
This module only stages files on a shared Windows drive and supervises the call.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time


def _windows_path(path: Path) -> str:
    result = subprocess.run(["wslpath", "-w", str(path.resolve())],
                            capture_output=True, text=True, check=True, timeout=15)
    converted = result.stdout.strip()
    if not converted or converted.startswith("\\\\"):
        raise ValueError("WSL Windows offload needs a Windows-mounted drive, not a network path")
    return converted


@contextmanager
def _stage_dir(shared: Path):
    stage = Path(tempfile.mkdtemp(prefix="openvino-bridge-wsl-", dir=shared))
    try:
        yield stage
    finally:
        if (stage / ".completed").is_file():
            shutil.rmtree(stage)
        else:
            print(f"bridge=wsl-windows-offload retained_failure={stage}", flush=True)


def run_offload(settings: dict, source: Path, output: Path, *, steps: int,
                precision: str | None, model: str, output_rms: str,
                seed: int, guidance: float, resume: bool, dry_run: bool,
                timeout_seconds: float | None, prevent_sleep: bool) -> int:
    if not Path("/proc/sys/kernel/osrelease").is_file() or "microsoft" not in Path(
            "/proc/sys/kernel/osrelease").read_text().lower():
        raise ValueError("Windows offload requires WSL")
    required = ("python", "script", "config", "shared_dir")
    for key in required:
        if not isinstance(settings.get(key), str) or not settings[key]:
            raise ValueError(f"wsl_windows_bridge.{key} must be a path")
    paths = {key: Path(settings[key]).expanduser().resolve() for key in required}
    for key in ("python", "script", "config"):
        if not paths[key].is_file():
            raise FileNotFoundError(paths[key])
        _windows_path(paths[key])
    if paths["python"].suffix.lower() != ".exe":
        raise ValueError("wsl_windows_bridge.python must point to Windows python.exe")
    for dependency in ("job_sleep_guard.py", "awake_clock.py", "job_expiry.py"):
        if not paths["script"].with_name(dependency).is_file():
            raise FileNotFoundError(f"Windows bridge dependency missing: {dependency}")
    shared = paths["shared_dir"]
    if not shared.is_dir():
        raise FileNotFoundError(shared)
    _windows_path(shared)
    if resume:
        raise ValueError("Resume the Windows offload job from its Windows job directory")
    if model not in ("basic", "speech"):
        raise ValueError("Unknown AudioSR model")
    if not source.is_file():
        raise FileNotFoundError(source)
    with _stage_dir(shared) as stage:
        staged_input = stage / "input.wav"
        staged_output = stage / "output.wav"
        shutil.copy2(source, staged_input)
        command = [_windows_path(paths["python"]), _windows_path(paths["script"]),
                   "--config", _windows_path(paths["config"]), "super-resolve",
                   "--input", _windows_path(staged_input),
                   "--output", _windows_path(staged_output),
                   "--steps", str(steps), "--model", model,
                   "--output-rms", output_rms, "--seed", str(seed),
                   "--guidance", str(guidance),
                   "--prevent-sleep-during-job", "on" if prevent_sleep else "off"]
        if precision:
            command += ["--precision", precision]
        if dry_run:
            command.append("--dry-run")
        if timeout_seconds:
            command += ["--overall-timeout-seconds", str(timeout_seconds)]
        host = Path(__file__).with_name("wsl_windows_job_host.py")
        staged_host = stage / host.name
        shutil.copy2(host, staged_host)
        request = stage / "command.json"
        request.write_text(json.dumps({"command": command,
                                       "timeout_seconds": timeout_seconds or 12 * 3600}),
                           encoding="utf-8")
        print(f"bridge=wsl-windows-offload stage=start model={model} steps={steps} "
              f"precision={precision or 'default'}", flush=True)
        start = time.monotonic()
        # The Windows host owns a kill-on-close Job Object. Its stdin remains
        # open while this WSL owner runs; EOF cancels the Windows process tree.
        host_command = [str(paths["python"]), _windows_path(staged_host),
                        _windows_path(request)]
        process = None
        relay = None
        try:
            process = subprocess.Popen(host_command, stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       bufsize=0)

            def relay_output() -> None:
                assert process is not None and process.stdout is not None
                with (stage / "process.log").open("wb") as log:
                    while chunk := os.read(process.stdout.fileno(), 4096):
                        log.write(chunk)
                        log.flush()
                        try:
                            sys.stdout.buffer.write(chunk)
                            sys.stdout.buffer.flush()
                        except BrokenPipeError:
                            pass

            relay = threading.Thread(target=relay_output, daemon=True)
            relay.start()
            code = process.wait(timeout=(timeout_seconds or 12 * 3600) + 60)
        except subprocess.TimeoutExpired as exc:
            if process is not None and process.stdin:
                process.stdin.close()
            if process is not None:
                process.kill()
                process.wait(timeout=30)
            raise TimeoutError("Windows AudioSR offload exceeded its deadline") from exc
        except BaseException:
            if process is not None:
                if process.stdin:
                    process.stdin.close()
                process.kill()
                process.wait(timeout=30)
            raise
        finally:
            if process is not None and process.stdin and not process.stdin.closed:
                process.stdin.close()
            if relay is not None:
                relay.join(timeout=10)
            if process is not None and process.stdout:
                process.stdout.close()
        print(f"bridge=wsl-windows-offload stage=end exit={code} "
              f"elapsed_seconds={time.monotonic() - start:.1f}", flush=True)
        if code == 0 and not dry_run:
            if not staged_output.is_file():
                raise FileNotFoundError("Windows bridge succeeded without an output WAV")
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(staged_output, output)
        if code == 0:
            (stage / ".completed").write_text("ok", encoding="ascii")
        return code
