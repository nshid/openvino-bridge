"""Run one AudioSR vocoder operation on DirectML in a bounded child process.

Synthetic CPU tensors are used; no checkpoint or Audacity job is touched.
After a previous black-screen incident, this tool deliberately runs only one
explicitly selected operation per invocation. A process timeout cannot stop
an operating-system or GPU-driver hang.
"""

from __future__ import annotations
import experiment_paths

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


OPS = {
    "transfer": "GPU upload and readback of a tiny tensor",
    "leaky_relu": "LeakyReLU activation",
    "add": "Residual tensor addition",
    "tanh": "Final waveform activation",
    "conv1d_tiny": "Small 1-D convolution",
    "conv1d_dilated": "Small dilated residual 1-D convolution",
    "conv_transpose1d": "Small stride-6 1-D upsampling convolution",
    "residual_pair": "Two small convolutions, activations, and residual add",
    "conv_pre_shape": "Full-channel input convolution at 16 mel frames",
    "upsample_shape": "Full-channel first upsampling convolution at 16 frames",
}


def _make_case(torch, name: str):
    torch.manual_seed(42)
    nn = torch.nn
    if name in ("transfer", "leaky_relu", "add", "tanh"):
        x = torch.randn(1, 16, 16)
        funcs = {
            "transfer": lambda value: value,
            "leaky_relu": lambda value: torch.nn.functional.leaky_relu(value, 0.1),
            "add": lambda value: value + value,
            "tanh": torch.tanh,
        }
        return x, funcs[name], None
    if name == "conv1d_tiny":
        return torch.randn(1, 16, 16), None, nn.Conv1d(16, 32, 7, padding=3).eval()
    if name == "conv1d_dilated":
        return torch.randn(1, 16, 96), None, nn.Conv1d(
            16, 16, 3, padding=5, dilation=5).eval()
    if name == "conv_transpose1d":
        return torch.randn(1, 16, 16), None, nn.ConvTranspose1d(
            16, 8, 12, stride=6, padding=3).eval()
    if name == "residual_pair":
        class ResidualPair(nn.Module):
            def __init__(self):
                super().__init__()
                self.first = nn.Conv1d(16, 16, 3, padding=5, dilation=5)
                self.second = nn.Conv1d(16, 16, 3, padding=1)

            def forward(self, value):
                branch = nn.functional.leaky_relu(value, 0.1)
                branch = self.first(branch)
                branch = nn.functional.leaky_relu(branch, 0.1)
                return value + self.second(branch)

        return torch.randn(1, 16, 96), None, ResidualPair().eval()
    if name == "conv_pre_shape":
        return torch.randn(1, 256, 16), None, nn.Conv1d(
            256, 1536, 7, padding=3).eval()
    if name == "upsample_shape":
        return torch.randn(1, 1536, 16), None, nn.ConvTranspose1d(
            1536, 768, 12, stride=6, padding=3).eval()
    raise ValueError(f"Unknown operation: {name}")


def _worker(name: str) -> int:
    import torch
    import torch_directml

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(f"stage=torch-ready version={torch.__version__} op={name}", flush=True)
    x, function, module = _make_case(torch, name)
    print(f"stage=case-ready input_shape={tuple(x.shape)}", flush=True)
    with torch.no_grad():
        cpu_start = time.monotonic()
        reference = module(x) if module is not None else function(x)
        cpu_seconds = time.monotonic() - cpu_start
        print(f"stage=cpu-reference-complete output_shape={tuple(reference.shape)}", flush=True)
        device = torch_directml.device()
        print(f"stage=directml-device-ready device={device}", flush=True)
        transfer_start = time.monotonic()
        gpu_module = module.to(device) if module is not None else None
        gpu_input = x.to(device)
        transfer_seconds = time.monotonic() - transfer_start
        print(f"stage=gpu-transfer-complete elapsed_seconds={transfer_seconds:.4f}", flush=True)
        gpu_start = time.monotonic()
        gpu_output = gpu_module(gpu_input) if gpu_module is not None else function(gpu_input)
        if gpu_output.device.type != device.type:
            raise RuntimeError(f"GPU operation returned on {gpu_output.device}, not {device}")
        # Readback synchronizes the GPU before recording elapsed time.
        actual = gpu_output.cpu()
        gpu_seconds = time.monotonic() - gpu_start
        print(f"stage=gpu-operation-complete elapsed_seconds={gpu_seconds:.4f}", flush=True)
    if actual.shape != reference.shape or not torch.isfinite(actual).all():
        raise ValueError(f"Bad GPU output shape/values: {tuple(actual.shape)}")
    difference = (actual - reference).float()
    rmse = float(difference.square().mean().sqrt())
    rms_reference = float(reference.float().square().mean().sqrt())
    result = {"operation": name, "input_shape": list(x.shape),
              "output_shape": list(actual.shape), "gpu_output_device": str(gpu_output.device),
              "cpu_seconds": cpu_seconds,
              "gpu_operation_and_readback_seconds": gpu_seconds,
              "gpu_transfer_seconds": transfer_seconds,
              "rmse": rmse, "relative_rmse": rmse / max(rms_reference, 1e-12),
              "max_abs_difference": float(difference.abs().max())}
    print("result=" + json.dumps(result, sort_keys=True), flush=True)
    return 0


def _stop_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=15, check=False)
    else:
        process.kill()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def _supervise(args: argparse.Namespace) -> int:
    if not args.confirm_gpu_risk:
        raise ValueError("Save your work, then pass --confirm-gpu-risk for one GPU operation")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log = args.output_dir / f"{args.op}.log"
    report = args.output_dir / f"{args.op}.json"
    if log.exists() or report.exists():
        raise FileExistsError(f"Existing result for {args.op}; choose a fresh output directory")
    command = [sys.executable, "-u", str(Path(__file__).resolve()),
               "--worker", "--op", args.op]
    started = time.monotonic()
    print(f"probe=start op={args.op} timeout_seconds={args.timeout_seconds} log={log}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        try:
            code = process.wait(timeout=args.timeout_seconds)
        except subprocess.TimeoutExpired:
            _stop_tree(process)
            code = 124
    elapsed = time.monotonic() - started
    result = {"operation": args.op, "exit_code": code, "wall_seconds": round(elapsed, 3),
              "log": str(log), "status": "passed" if code == 0 else "failed"}
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("result="):
            result["metrics"] = json.loads(line[len("result="):])
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0 if code == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-ops", action="store_true", help="List tests without using the GPU")
    parser.add_argument("--op", choices=tuple(OPS))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--timeout-seconds", type=float, default=60)
    parser.add_argument("--confirm-gpu-risk", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.list_ops:
        for name, description in OPS.items():
            print(f"{name}: {description}")
        return 0
    if not args.op:
        parser.error("--op is required unless --list-ops is used")
    if args.worker:
        return _worker(args.op)
    if not args.output_dir or not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        parser.error("--output-dir and a positive finite --timeout-seconds are required")
    try:
        return _supervise(args)
    except Exception as error:
        print(f"probe=error type={type(error).__name__} detail={error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"stage=error type={type(error).__name__} detail={error}", flush=True)
        traceback.print_exc(file=sys.stdout)
        raise SystemExit(1)
