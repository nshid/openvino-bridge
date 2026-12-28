"""Keep the host awake only while an AudioSR job owns this process."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import datetime as dt
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time


ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
WSL_HOLDER_STARTUP_TIMEOUT_SECONDS = 120
WSL_HOLDER_STARTUP_POLL_SECONDS = 15


def _log(event: str, job_id: str, **fields: object) -> None:
    stamp = dt.datetime.now(dt.timezone.utc).isoformat()
    values = " ".join(f"{key}={value}" for key, value in fields.items())
    print(f"bridge=job-power timestamp={stamp} job_id={job_id} event={event} {values}", flush=True)


def _power_plan(command: str) -> str:
    try:
        result = subprocess.run([command, "/getactivescheme"], capture_output=True,
                                text=True, timeout=10, check=False)
        return " ".join((result.stdout or result.stderr).split())[:240]
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"unavailable:{type(exc).__name__}"


def _is_wsl() -> bool:
    if os.environ.get("WSL_DISTRO_NAME"):
        return True
    try:
        return "microsoft" in Path("/proc/sys/kernel/osrelease").read_text().lower()
    except OSError:
        return False


def _host_kind() -> str:
    if os.name == "nt":
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "wsl" if _is_wsl() else "linux"


# This script runs in a persistent Windows process when the bridge is in WSL.
# Its stdin is held by the Linux job owner. EOF (including a killed owner) and
# the independent maximum runtime both release the Windows thread request.
_WSL_HOLDER = r'''
$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class BridgeSleep {
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern uint SetThreadExecutionState(uint flags);
}
'@
$request = [BridgeSleep]::SetThreadExecutionState([uint32]2147483649)
if ($request -eq 0) { [Console]::Out.WriteLine('POWER_ERROR'); exit 2 }
[Console]::Out.WriteLine('POWER_ACQUIRED')
[Console]::Out.Flush()
try {
    $inputTask = [Console]::In.ReadLineAsync()
    $deadline = [DateTime]::UtcNow.AddHours([double]__MAX_HOURS__)
    while (-not $inputTask.Wait(1000)) {
        if ([DateTime]::UtcNow -ge $deadline) {
            [Console]::Out.WriteLine('POWER_TIMEOUT')
            break
        }
    }
} finally {
    [void][BridgeSleep]::SetThreadExecutionState([uint32]2147483648)
    [Console]::Out.WriteLine('POWER_RELEASED')
}
'''


@contextmanager
def hold_job_awake(job_id: str, enabled: bool, max_hours: float,
                   outcome: dict | None = None):
    if not enabled:
        _log("disabled", job_id)
        _log("start", job_id, host=_host_kind(), max_hours=max_hours)
        try:
            yield
            _log("end", job_id, status="success" if outcome is None or outcome.get("code") == 0
                 else "cancel" if outcome.get("code") == 130 else "failure")
        except BaseException as exc:
            _log("end", job_id, status="cancel" if isinstance(exc, KeyboardInterrupt) else "failure",
                 error=type(exc).__name__)
            raise
        return
    holder = None
    release = None
    host = _host_kind()
    _log("start", job_id, host=host, max_hours=max_hours)
    try:
        if host == "windows":
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            call = kernel.SetThreadExecutionState
            call.argtypes = [ctypes.c_uint]
            call.restype = ctypes.c_uint
            if not call(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
                raise OSError(ctypes.get_last_error(), "SetThreadExecutionState failed")
            release = lambda: call(ES_CONTINUOUS)
            _log("power_plan", job_id, plan=_power_plan("powercfg.exe"))
        elif host == "wsl":
            import base64
            holder_script = _WSL_HOLDER.replace("__MAX_HOURS__", repr(float(max_hours)))
            encoded = base64.b64encode(holder_script.encode("utf-16-le")).decode("ascii")
            distro = os.environ.get("WSL_DISTRO_NAME", "unknown")
            _log("wsl_launch", job_id, distro=distro,
                 command="powershell.exe -NoProfile -NonInteractive -EncodedCommand <embedded holder>")
            holder = subprocess.Popen(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, bufsize=1)
            ready: queue.Queue[str] = queue.Queue(maxsize=1)
            reader = threading.Thread(target=lambda: ready.put(holder.stdout.readline()), daemon=True)
            reader.start()
            started = time.monotonic()
            deadline = started + WSL_HOLDER_STARTUP_TIMEOUT_SECONDS
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("Windows sleep holder did not start within "
                                       f"{WSL_HOLDER_STARTUP_TIMEOUT_SECONDS} seconds")
                try:
                    response = ready.get(timeout=min(WSL_HOLDER_STARTUP_POLL_SECONDS,
                                                     remaining)).strip()
                    break
                except queue.Empty:
                    _log("startup_wait", job_id, host=host,
                         elapsed_seconds=round(time.monotonic() - started, 1),
                         timeout_seconds=WSL_HOLDER_STARTUP_TIMEOUT_SECONDS)
            if response != "POWER_ACQUIRED":
                if not response and holder.poll() is not None and holder.stderr:
                    response = holder.stderr.read(300).strip()
                raise RuntimeError(f"Windows sleep holder failed: {response}")
            _log("power_plan", job_id, plan=_power_plan("powercfg.exe"))
        elif host == "macos":
            mac_holder = subprocess.Popen(
                ["caffeinate", "-i", "-w", str(os.getpid()),
                 "-t", str(max(1, int(max_hours * 3600)))],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL)
            if mac_holder.poll() is not None:
                raise RuntimeError("macOS sleep inhibitor failed to start")
            def release_macos() -> bool:
                mac_holder.terminate()
                try:
                    mac_holder.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    mac_holder.kill()
                    mac_holder.wait(timeout=5)
                return True
            release = release_macos
        else:
            holder = subprocess.Popen(
                ["systemd-inhibit", "--what=idle", "--mode=block",
                 "--why=AudioSR job", "bash", "-c", "echo POWER_ACQUIRED; read -r _ || true"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1)
            ready = queue.Queue(maxsize=1)
            reader = threading.Thread(target=lambda: ready.put(holder.stdout.readline()), daemon=True)
            reader.start()
            try:
                response = ready.get(timeout=30).strip()
            except queue.Empty as exc:
                raise RuntimeError("Linux sleep inhibitor did not start within 30 seconds") from exc
            if response != "POWER_ACQUIRED":
                raise RuntimeError(f"Linux sleep inhibitor failed: {response}")
        _log("acquired", job_id, host=host)
        yield
        _log("end", job_id, status="success" if outcome is None or outcome.get("code") == 0
             else "cancel" if outcome.get("code") == 130 else "failure",
             exit_code=outcome.get("code") if outcome is not None else "none")
    except BaseException as exc:
        _log("end", job_id, status="cancel" if isinstance(exc, KeyboardInterrupt) else "failure",
             error=type(exc).__name__)
        raise
    finally:
        if release is not None:
            try:
                if not release():
                    _log("cleanup_failure", job_id, reason="SetThreadExecutionState")
                else:
                    _log("released", job_id, host=host)
            except Exception as exc:
                _log("cleanup_failure", job_id, reason="SetThreadExecutionState",
                     error=type(exc).__name__)
        if holder is not None:
            try:
                if holder.stdin and not holder.stdin.closed:
                    holder.stdin.close()
                try:
                    holder.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    holder.kill()
                    holder.wait(timeout=5)
                    _log("cleanup_failure", job_id, reason="holder_required_termination")
                if holder.returncode:
                    _log("cleanup_failure", job_id, reason="holder_exit", exit_code=holder.returncode)
                _log("released", job_id, host=host, exit_code=holder.returncode)
            except Exception as exc:
                _log("cleanup_failure", job_id, reason="holder_cleanup", error=type(exc).__name__)
                try:
                    holder.kill()
                except OSError:
                    pass
            finally:
                for stream in (holder.stdout, holder.stderr):
                    if stream:
                        try:
                            stream.close()
                        except OSError:
                            pass
