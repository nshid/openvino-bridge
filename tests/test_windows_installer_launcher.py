"""Exercise the packaged launcher with an isolated fake setup worker."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "audacity4-native/package/windows_setup_launcher.ps1"


def run_case(mode: str) -> None:
    with tempfile.TemporaryDirectory(prefix="openvino-installer-test-") as tmp:
        root = Path(tmp)
        package = root / "package"
        package.mkdir()
        shutil.copy2(LAUNCHER, package / "windows_setup_launcher.ps1")
        (root / "setup_package_windows.ps1").write_text(
            "param([string]$AudacityExe,[string]$ExtensionRoot,[string]$ModelRoot,"
            "[string]$EffectList,[string]$AudioSrModelList,"
            "[string]$AudioSrPrecisionList,[string]$NoiseModelList,"
            "[string]$MusicGenStereo,[string]$WhisperSpeakerTurns,"
            "[string]$WhisperModelList)\n"
            "$target = Join-Path $ExtensionRoot 'openvino-bridge'\n"
            "Set-Content -LiteralPath (Join-Path $target 'marker.txt') -Value 'new'\n"
            "Write-Output 'bridge_stage=Installing selected effects'\n"
            "Write-Output 'Requirement already satisfied: numpy==1.26.4'\n"
            "Write-Output 'Downloading https://example.invalid/torch-2.4.1.whl (201.7 MB)'\n"
            + ("throw 'Simulated failure'\n" if mode == "failure" else "")
            + ("1..100 | ForEach-Object { Write-Output \"step=$_\"; Start-Sleep -Milliseconds 30 }\n"
               if mode == "cancel" else "")
            + "Write-Output 'bridge_task_done=AudioSR'\n",
            encoding="utf-8",
        )
        extension_root = root / "extensions"
        target = extension_root / "openvino-bridge"
        target.mkdir(parents=True)
        (target / "marker.txt").write_text("old", encoding="utf-8")
        progress = root / "progress.log"
        status = root / "status.txt"
        cancel = root / "cancel.flag"
        env = dict(os.environ, LOCALAPPDATA=str(root / "local"))
        cmd = [
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
            str(package / "windows_setup_launcher.ps1"),
            "-ExtensionRoot", str(extension_root), "-EffectList", "AudioSR",
            "-ProgressFile", str(progress), "-StatusFile", str(status),
            "-CancelFile", str(cancel),
        ]
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, env=env)
        if mode == "cancel":
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if progress.exists() and "step=" in progress.read_text(errors="replace"):
                    cancel.write_text("cancel", encoding="ascii")
                    break
                time.sleep(0.05)
            else:
                process.kill()
                process.communicate(timeout=10)
                raise AssertionError("fake worker did not reach the cancellation point")
        output, _ = process.communicate(timeout=30)
        expected = 0 if mode == "success" else 1
        assert process.returncode == expected, (mode, process.returncode, output)
        assert status.read_text(encoding="ascii") == str(expected), (mode, output)
        details = progress.read_text(errors="replace")
        assert "bridge_stage=" in details
        assert "Downloading Python package: torch-2.4.1.whl (201.7 MB)" in details
        assert "Requirement already satisfied:" not in details
        marker = (target / "marker.txt").read_text(encoding="utf-8").strip()
        assert marker == ("new" if mode == "success" else "old"), (mode, marker, output)
        print(f"{mode}: status={expected}, extension={marker}")


if __name__ == "__main__":
    for case in ("success", "failure", "cancel"):
        run_case(case)
