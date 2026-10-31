"""Read the calling process's DXGI GPU-memory budget on Windows.

The budget is per process, not a system-wide free-VRAM measurement. Callers
must combine it with their own observed model usage and a safety reserve;
missing telemetry must never authorize concurrent GPU model loads.
"""

from __future__ import annotations

import ctypes
import json
import sys
import uuid


class GUID(ctypes.Structure):
    _fields_ = [("data1", ctypes.c_uint32), ("data2", ctypes.c_uint16),
                ("data3", ctypes.c_uint16), ("data4", ctypes.c_ubyte * 8)]

    @classmethod
    def parse(cls, value: str) -> "GUID":
        return cls.from_buffer_copy(uuid.UUID(value).bytes_le)


class LUID(ctypes.Structure):
    _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_int32)]


class AdapterDesc1(ctypes.Structure):
    _fields_ = [("description", ctypes.c_wchar * 128),
                ("vendor_id", ctypes.c_uint32), ("device_id", ctypes.c_uint32),
                ("subsystem_id", ctypes.c_uint32), ("revision", ctypes.c_uint32),
                ("dedicated_video_memory", ctypes.c_size_t),
                ("dedicated_system_memory", ctypes.c_size_t),
                ("shared_system_memory", ctypes.c_size_t),
                ("adapter_luid", LUID), ("flags", ctypes.c_uint32)]


class VideoMemoryInfo(ctypes.Structure):
    _fields_ = [("budget", ctypes.c_uint64),
                ("current_usage", ctypes.c_uint64),
                ("available_for_reservation", ctypes.c_uint64),
                ("current_reservation", ctypes.c_uint64)]


def _com_method(interface, index, result_type, *argument_types):
    vtable = ctypes.cast(interface, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(result_type, ctypes.c_void_p, *argument_types)(vtable[index])


def _checked_hresult(value: int, operation: str) -> None:
    if value < 0:
        raise OSError(f"{operation} failed with HRESULT 0x{value & 0xffffffff:08x}")


def query_video_memory(adapter_index: int = 0) -> dict:
    """Return DXGI local/nonlocal budgets and this process's usage, or raise."""
    if sys.platform != "win32":
        raise OSError("DXGI memory telemetry is available only on Windows")
    if adapter_index < 0:
        raise ValueError("adapter_index must be nonnegative")
    dxgi = ctypes.WinDLL("dxgi.dll")
    create = dxgi.CreateDXGIFactory1
    create.argtypes = (ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p))
    create.restype = ctypes.c_long
    factory = ctypes.c_void_p()
    iid_factory1 = GUID.parse("770aae78-f26f-4dba-a829-253c83d1b387")
    _checked_hresult(create(ctypes.byref(iid_factory1), ctypes.byref(factory)),
                     "CreateDXGIFactory1")
    adapter = ctypes.c_void_p()
    adapter3 = ctypes.c_void_p()
    try:
        enum_adapters1 = _com_method(factory, 12, ctypes.c_long,
                                     ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))
        _checked_hresult(enum_adapters1(factory, adapter_index, ctypes.byref(adapter)),
                         "IDXGIFactory1::EnumAdapters1")
        description = AdapterDesc1()
        get_desc1 = _com_method(adapter, 10, ctypes.c_long,
                                ctypes.POINTER(AdapterDesc1))
        _checked_hresult(get_desc1(adapter, ctypes.byref(description)),
                         "IDXGIAdapter1::GetDesc1")
        iid_adapter3 = GUID.parse("645967a4-1392-4310-a798-8053ce3e93fd")
        query_interface = _com_method(adapter, 0, ctypes.c_long,
                                      ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p))
        _checked_hresult(query_interface(adapter, ctypes.byref(iid_adapter3),
                                         ctypes.byref(adapter3)),
                         "IDXGIAdapter1::QueryInterface(IDXGIAdapter3)")
        query = _com_method(adapter3, 14, ctypes.c_long,
                            ctypes.c_uint32, ctypes.c_uint32,
                            ctypes.POINTER(VideoMemoryInfo))
        local = VideoMemoryInfo()
        nonlocal_memory = VideoMemoryInfo()
        _checked_hresult(query(adapter3, 0, 0, ctypes.byref(local)),
                         "IDXGIAdapter3::QueryVideoMemoryInfo(local)")
        _checked_hresult(query(adapter3, 0, 1, ctypes.byref(nonlocal_memory)),
                         "IDXGIAdapter3::QueryVideoMemoryInfo(nonlocal)")
        return {
            "adapter_index": adapter_index,
            "adapter_name": description.description.rstrip("\x00"),
            "dedicated_capacity_bytes": int(description.dedicated_video_memory),
            "shared_capacity_bytes": int(description.shared_system_memory),
            "local_budget_bytes": int(local.budget),
            "local_process_usage_bytes": int(local.current_usage),
            "nonlocal_budget_bytes": int(nonlocal_memory.budget),
            "nonlocal_process_usage_bytes": int(nonlocal_memory.current_usage),
            "scope": "process_budget_and_usage_not_global_free_vram",
        }
    finally:
        for interface in (adapter3, adapter, factory):
            if interface.value:
                _com_method(interface, 2, ctypes.c_uint32)(interface)


if __name__ == "__main__":
    print(json.dumps(query_video_memory(), indent=2))
