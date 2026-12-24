"""Select a GPU for the upstream AudioSR worker and verify WSL DirectML."""

from pathlib import Path


def wsl_gpu_available() -> bool:
    try:
        release = Path("/proc/sys/kernel/osrelease").read_text(encoding="utf-8")
    except OSError:
        return False
    return "microsoft" in release.lower() and Path("/dev/dxg").exists()


def gpu_device(provider: str):
    if provider == "DML":
        if not wsl_gpu_available():
            raise RuntimeError("DirectML requires WSL 2 with /dev/dxg exposed by the Windows GPU driver")
        import torch
        import torch_directml

        device = torch_directml.device()
        if device.type != "privateuseone":
            raise RuntimeError(f"DirectML returned an unexpected device: {device}")
        # Force one operation to execute before loading the much larger model.
        signal = torch.arange(5, dtype=torch.float32).reshape(1, 1, 5)
        kernel = torch.ones(1, 1, 3)
        actual = torch.nn.functional.conv1d(signal.to(device), kernel.to(device)).cpu()
        if not torch.allclose(actual, torch.tensor([[[3., 6., 9.]]])):
            raise RuntimeError("DirectML convolution preflight produced incorrect values")
        try:
            raw_name = torch_directml.device_name(0)
            name = (raw_name.decode() if isinstance(raw_name, bytes) else str(raw_name)).rstrip("\x00")
        except (AttributeError, RuntimeError, TypeError, ValueError, IndexError):
            name = str(device)
        return device, name

    if provider not in ("CUDA", "ROCM"):
        raise ValueError("Upstream PyTorch GPU device must be CUDA, ROCM, or DML")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(f"{provider} GPU is not visible to this PyTorch environment")
    if provider == "ROCM" and not torch.version.hip:
        raise RuntimeError("ROCM requested but this PyTorch build has no HIP support")
    if provider == "CUDA" and not torch.version.cuda:
        raise RuntimeError("CUDA requested but this PyTorch build has no NVIDIA CUDA support")
    return torch.device("cuda:0"), torch.cuda.get_device_name(0)
