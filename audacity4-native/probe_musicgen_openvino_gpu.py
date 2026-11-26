"""Report whether OpenVINO can see an Intel GPU for MusicGen decoding."""

import openvino as ov


def intel_gpu_available(core=None) -> bool:
    try:
        core = core or ov.Core()
        devices = core.available_devices
    except Exception:
        return False
    for device in devices:
        if device != "GPU" and not device.startswith("GPU."):
            continue
        try:
            name = str(core.get_property(device, "FULL_DEVICE_NAME"))
        except Exception:
            continue
        if "intel" in name.lower():
            return True
    return False


if __name__ == "__main__":
    print("true" if intel_gpu_available() else "false")
