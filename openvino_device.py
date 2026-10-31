"""OpenVINO device selection and explicit GPU-to-CPU model fallback."""

import re


def validate_device(device: str) -> str:
    if not isinstance(device, str) or not re.fullmatch(r"CPU|GPU(?:\.[0-9]+)?", device):
        raise ValueError("OpenVINO device must be CPU, GPU, or GPU.<index>")
    return device


def device_available(requested: str, available) -> bool:
    validate_device(requested)
    names = set(available)
    if requested == "GPU":
        return any(name == "GPU" or name.startswith("GPU.") for name in names)
    return requested in names or (requested == "GPU.0" and "GPU" in names)


class CompiledModelWithCpuFallback:
    """Retry one failed GPU inference on a freshly compiled CPU model."""

    def __init__(self, primary, compile_cpu, name: str, device: str,
                 require_gpu: bool = False):
        self.active = primary
        self.compile_cpu = compile_cpu
        self.name = name
        self.device = device
        self.require_gpu = require_gpu

    def __call__(self, inputs):
        try:
            return self.active(inputs)
        except Exception as exc:
            if self.device == "CPU" or self.require_gpu:
                raise
            print(f"stage=openvino-gpu-inference-failed model={self.name} "
                  f"reason={type(exc).__name__}: {exc} fallback=CPU", flush=True)
            self.active = self.compile_cpu()
            self.device = "CPU"
            return self.active(inputs)

    def output(self, index):
        return self.active.output(index)

    @property
    def inputs(self):
        return self.active.inputs

    @property
    def outputs(self):
        return self.active.outputs


def compile_with_cpu_fallback(compile_for, device: str, name: str,
                              require_gpu: bool = False):
    validate_device(device)
    try:
        compiled = compile_for(device)
        print(f"stage=openvino-model-compiled model={name} device={device}", flush=True)
    except Exception as exc:
        if device == "CPU" or require_gpu:
            raise
        print(f"stage=openvino-gpu-compile-failed model={name} "
              f"reason={type(exc).__name__}: {exc} fallback=CPU", flush=True)
        compiled = compile_for("CPU")
        device = "CPU"
        print(f"stage=openvino-model-compiled model={name} device=CPU", flush=True)
    return CompiledModelWithCpuFallback(
        compiled, lambda: compile_for("CPU"), name, device, require_gpu)
