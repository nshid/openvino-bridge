#!/usr/bin/env python3
"""Enable a backed-up, manually installed Mac DeepFilterNet3 GPU trial."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extension", type=Path, required=True)
    parser.add_argument("--mps-python", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    extension = args.extension.expanduser().resolve()
    python = args.mps_python.expanduser().absolute()  # Preserve the venv symlink.
    checkpoint = args.checkpoint.expanduser().resolve()
    if extension.name != "openvino-bridge-noise-suppression":
        raise ValueError("Unexpected extension target")
    if not python.is_file() or not (checkpoint / "config.ini").is_file():
        raise FileNotFoundError("Mac MPS Python or checkpoint is missing")
    expected = (
        extension / "deepfilternet3_mps_worker.py",
        extension / "effects/noise_suppression.js",
        extension / "ov_bridge.py",
    )
    if any(not path.is_file() for path in expected):
        raise FileNotFoundError("Mac MPS extension files are incomplete")
    config_path = extension / "bridge_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    noise = config.get("noise_suppression")
    if not isinstance(noise, dict) or "deepfilternet3" not in noise.get("available_models", []):
        raise ValueError("DeepFilterNet3 is not installed in this extension")
    noise.update({"available_devices": ["CPU", "GPU"], "gpu_backend": "mps",
                  "mps_python": str(python), "mps_checkpoint": str(checkpoint)})
    pending = config_path.with_suffix(".json.mps-pending")
    with pending.open("x", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")
    os.replace(pending, config_path)
    print("Mac DeepFilterNet3 CPU and Apple GPU choices configured")


if __name__ == "__main__":
    main()
