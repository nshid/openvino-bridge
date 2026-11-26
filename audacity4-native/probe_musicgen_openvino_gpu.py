"""Report whether OpenVINO can see an Intel GPU for MusicGen decoding."""

import argparse
import openvino as ov


def intel_gpu_device(core=None) -> str:
    try:
        core = core or ov.Core()
        devices = core.available_devices
    except Exception:
        return ""
    for device in devices:
        if device != "GPU" and not device.startswith("GPU."):
            continue
        try:
            name = str(core.get_property(device, "FULL_DEVICE_NAME"))
        except Exception:
            continue
        if "intel" in name.lower():
            return device
    return ""


def intel_gpu_available(core=None) -> bool:
    return bool(intel_gpu_device(core))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", action="store_true",
                        help="Print the concrete OpenVINO device ID, or an empty line")
    args = parser.parse_args()
    device = intel_gpu_device()
    print(device if args.device else ("true" if device else "false"))
