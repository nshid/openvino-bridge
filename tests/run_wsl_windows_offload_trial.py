"""Run an isolated WSL-to-Windows AudioSR bridge trial without changing installs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("linux-config", "windows-python", "windows-bridge",
                 "windows-config", "shared-dir", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp32")
    parser.add_argument("--model", choices=("basic", "speech"), default="basic")
    parser.add_argument("--guidance", type=float, default=3.5)
    parser.add_argument("--overall-timeout-seconds", type=float, default=1800)
    parser.add_argument("--prevent-sleep", choices=("on", "off"), default="on")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.linux_config.read_text(encoding="utf-8"))
    config.setdefault("super_resolution", {})["wsl_windows_bridge"] = {
        "enabled": True,
        "python": str(args.windows_python.resolve()),
        "script": str(args.windows_bridge.resolve()),
        "config": str(args.windows_config.resolve()),
        "shared_dir": str(args.shared_dir.resolve()),
    }
    with tempfile.TemporaryDirectory(prefix="openvino-bridge-trial-") as folder:
        config_path = Path(folder) / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        command = [sys.executable, str(Path(__file__).resolve().parents[1] / "ov_bridge.py"),
                   "--config", str(config_path), "super-resolve", "--input", str(args.source),
                   "--output", str(args.output), "--steps", str(args.steps),
                   "--precision", args.precision, "--model", args.model,
                   "--guidance", str(args.guidance),
                   "--overall-timeout-seconds", str(args.overall_timeout_seconds),
                   "--prevent-sleep-during-job", args.prevent_sleep]
        if args.dry_run:
            command.append("--dry-run")
        return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
