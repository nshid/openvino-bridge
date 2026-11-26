"""Exercise MusicGen GPU selection without requiring GPU hardware."""

import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from effects.music_generation.musicgen_mono_worker import compile_ir
from ov_bridge import resolve_musicgen_device


spec = importlib.util.spec_from_file_location(
    "musicgen_gpu_probe", ROOT / "audacity4-native/probe_musicgen_openvino_gpu.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class FakeCore:
    available_devices = ["CPU", "GPU.0"]

    def __init__(self, name="Intel Arc"):
        self.name = name
        self.compiled_device = None

    def get_property(self, device, property_name):
        assert device == "GPU.0" and property_name == "FULL_DEVICE_NAME"
        return self.name

    def read_model(self, *args):
        return self

    def reshape(self, shapes):
        assert shapes == {"input": [2, 1]}

    def compile_model(self, model, device):
        assert model is self
        self.compiled_device = device
        return self


def main():
    assert probe.intel_gpu_available(FakeCore())
    assert probe.intel_gpu_device(FakeCore()) == "GPU.0"
    assert not probe.intel_gpu_available(FakeCore("Radeon RX 550"))
    assert probe.intel_gpu_device(FakeCore("Radeon RX 550")) == ""
    assert resolve_musicgen_device("GPU", {"openvino_gpu_available": True}, 1) == "OPENVINO_GPU"
    assert resolve_musicgen_device("GPU", {"gpu_stereo_available": True}, 2) == "DML"
    assert resolve_musicgen_device("CPU", {}, 1) == "CPU"
    for config, channels in (({}, 2), ({"gpu_stereo_available": True}, 1)):
        try:
            resolve_musicgen_device("GPU", config, channels)
        except ValueError:
            pass
        else:
            raise AssertionError("Unavailable GPU route was accepted")
    core = FakeCore()
    compile_ir(core, Path("decoder.xml"), reshape={"input": [2, 1]},
               device=probe.intel_gpu_device(core))
    assert core.compiled_device == "GPU.0"
    print("MusicGen GPU backend selection: OK")


if __name__ == "__main__":
    main()
