"""Elapsed working time for inference deadlines (excluding system sleep)."""

from __future__ import annotations

import os
import time

if os.name == "nt":
    import ctypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _query_unbiased = _kernel32.QueryUnbiasedInterruptTime
    _query_unbiased.argtypes = [ctypes.POINTER(ctypes.c_ulonglong)]
    _query_unbiased.restype = ctypes.c_int


def seconds() -> float:
    """Return monotonic seconds while the machine was awake.

    Windows' ordinary monotonic clock includes sleep/hibernation on this host.
    QueryUnbiasedInterruptTime deliberately excludes both. On other platforms
    Python's monotonic clock is used; this bridge currently ships on Windows.
    """
    if os.name != "nt":
        return time.monotonic()
    ticks = ctypes.c_ulonglong()
    if not _query_unbiased(ctypes.byref(ticks)):
        raise OSError(ctypes.get_last_error(), "QueryUnbiasedInterruptTime failed")
    return ticks.value / 10_000_000.0
