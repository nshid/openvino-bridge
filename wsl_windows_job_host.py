"""Windows-side owner for a WSL-launched AudioSR process tree.

The Job Object closes on host exit and terminates every Windows GPU worker.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time


class _BasicLimits(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD)]


class _IoCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in
                ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                 "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _BasicLimits),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


def main() -> int:
    if os.name != "nt" or len(sys.argv) != 2:
        raise SystemExit("Usage: Windows python wsl_windows_job_host.py COMMAND_JSON")
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    command, timeout = request["command"], float(request["timeout_seconds"])
    if not isinstance(command, list) or not command or not 0 < timeout <= 168 * 3600:
        raise ValueError("Invalid Windows offload request")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                               ctypes.c_void_p, wintypes.DWORD]
    kernel.SetInformationJobObject.restype = wintypes.BOOL
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    kernel.GetStdHandle.argtypes = [wintypes.DWORD]
    kernel.GetStdHandle.restype = wintypes.HANDLE
    kernel.PeekNamedPipe.argtypes = [wintypes.HANDLE, ctypes.c_void_p,
                                     wintypes.DWORD, ctypes.c_void_p,
                                     ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    kernel.PeekNamedPipe.restype = wintypes.BOOL
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    child = None
    try:
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits),
                                              ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL)
        if not kernel.AssignProcessToJobObject(job, wintypes.HANDLE(int(child._handle))):
            error = ctypes.get_last_error()
            child.kill()
            raise ctypes.WinError(error)
        stdin_handle = kernel.GetStdHandle(wintypes.DWORD(-10).value)
        deadline = time.monotonic() + timeout
        while True:
            code = child.poll()
            if code is not None:
                return code
            available = wintypes.DWORD()
            if not kernel.PeekNamedPipe(stdin_handle, None, 0, None,
                                        ctypes.byref(available), None):
                print("bridge=wsl-windows-offload event=cancelled", flush=True)
                return 130
            if time.monotonic() >= deadline:
                print("bridge=wsl-windows-offload event=timeout", flush=True)
                return 124
            time.sleep(0.2)
    finally:
        # Closing this handle is idempotent cleanup for child and descendants.
        kernel.CloseHandle(job)
        if child is not None:
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)


if __name__ == "__main__":
    raise SystemExit(main())
