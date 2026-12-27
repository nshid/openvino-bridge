"""Run Inno's real post-install path against a disposable PowerShell worker.

All destinations and logs are redirected to a workspace temporary directory.
No models are downloaded, and no Audacity profile is touched.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
ISS = ROOT / "audacity4-native/package/windows_setup.iss"
LAUNCHER = ROOT / "audacity4-native/package/windows_setup_launcher.ps1"
DETECT = ROOT / "audacity4-native/package/detect_installed_components.ps1"
ISCC = ROOT / "release/tooling/InnoSetup6/ISCC.exe"
SCRATCH = ROOT / "trial-output"
SCRATCH.mkdir(exist_ok=True)
assert SCRATCH.resolve().is_relative_to(ROOT.resolve())

MOCK_SETUP = r"""param(
    [string]$AudacityExe, [string]$ExtensionRoot, [string]$ModelRoot,
    [string]$EffectList, [string]$AudioSrModelList,
    [string]$AudioSrPrecisionList, [string]$NoiseModelList,
    [string]$MusicGenStereo, [string]$WhisperSpeakerTurns,
    [string]$WhisperModelList
)
$target = Join-Path $ExtensionRoot 'openvino-bridge'
Set-Content -LiteralPath (Join-Path $target 'marker.txt') -Value 'new'
Write-Output 'bridge_total_tasks=3'
Write-Output 'bridge_stage=Simulated installation'
Write-Output 'Requirement already satisfied: numpy==1.26.4'
Write-Output 'Downloading https://example.invalid/torch-2.4.1.whl (201.7 MB)'
Write-Output 'bridge_task_done=first task'
if ($env:OPENVINO_SETUP_SIM_MODE -eq 'failure') { throw 'Simulated setup failure' }
1..30 | ForEach-Object {
    Write-Output "bridge_stage=Simulated step $_"
    Start-Sleep -Milliseconds 50
}
Write-Output 'bridge_task_done=second task'
"""


def replace_once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def run_case(mode: str) -> None:
    with tempfile.TemporaryDirectory(prefix=f"inno-{mode}-", dir=SCRATCH) as name:
        temp = Path(name).resolve()
        stage = temp / "stage"
        package = stage / "audacity4-native/package"
        package.mkdir(parents=True)
        shutil.copy2(LAUNCHER, package / LAUNCHER.name)
        (stage / "audacity4-native/setup_package_windows.ps1").write_text(
            MOCK_SETUP, encoding="utf-8"
        )
        shutil.copy2(DETECT, temp / DETECT.name)
        (stage / "marker.txt").write_text("simulation", encoding="ascii")
        extensions = temp / "extensions"
        prior = extensions / "openvino-bridge"
        prior.mkdir(parents=True)
        (prior / "marker.txt").write_text("old", encoding="ascii")
        models = temp / "models"
        models.mkdir()
        logs = temp / "logs"
        src = ISS.read_text(encoding="utf-8")
        src = replace_once(src, "AppId={{E0F95D23-C0DD-40CE-9B64-39747CB95563}",
                           "AppId={{" + str(uuid4()).upper() + "}")
        src = replace_once(src, "DefaultDirName={localappdata}\\OpenVINO-Bridge\\package",
                           f"DefaultDirName={temp / 'installed'}")
        src = replace_once(src, "LicenseFile=../../LICENSE", f"LicenseFile={ROOT / 'LICENSE'}")
        src = src.replace("UninstallDisplayName=OpenVINO Bridge for Audacity 4",
                          "Uninstallable=no\nCreateUninstallRegKey=no\nUsePreviousAppDir=no")
        src = re.sub(r"\[Icons\]\n.*?\n\[Code\]", "[Code]", src, flags=re.S)
        src = replace_once(
            src,
            "ExtensionsPage.Values[0] := ExpandConstant('{localappdata}\\Audacity\\Audacity4\\extensions');",
            f"ExtensionsPage.Values[0] := '{extensions}';",
        )
        src = replace_once(
            src,
            "ModelsPage.Values[0] := ExpandConstant('{localappdata}\\OpenVINO-Bridge\\models');",
            f"ModelsPage.Values[0] := '{models}';",
        )
        src = replace_once(
            src,
            "BridgeLogDir := ExpandConstant('{localappdata}\\OpenVINO-Bridge\\setup-logs');",
            f"BridgeLogDir := '{logs}';",
        )
        src = replace_once(
            src,
            "RegWriteStringValue(HKCU, 'Software\\OpenVINOBridgeAudacity4', 'ExtensionsRoot', SelectedExtensions(''));",
            "Log('Simulation completed without changing the real registry');",
        )
        if mode == "cancel":
            src = replace_once(
                src,
                "  external 'DispatchMessageW@user32.dll stdcall';",
                "  external 'DispatchMessageW@user32.dll stdcall';\n"
                "function SendMessage(Handle, Msg, WParam, LParam: LongWord): LongInt;\n"
                "  external 'SendMessageW@user32.dll stdcall';",
            )
            src = replace_once(
                src,
                "    ReadBridgeProgress(ProgressFile);\n    if FileExists(StatusFile)",
                "    ReadBridgeProgress(ProgressFile);\n"
                "    if (BridgeTasksDone > 0) and (not BridgeCancelRequested) then\n"
                "    begin\n"
                "      SendMessage(BridgeDetailsButton.Handle, $F5, 0, 0);\n"
                "      if not BridgeDetailsMemo.Visible then\n"
                "        RaiseException('Show details button did not open the log');\n"
                 "      if Pos('Working on: Simulated installation', BridgeDetailsText) = 0 then\n"
                 "        RaiseException('Readable stage label is missing from details');\n"
                 "      if Pos('Downloading Python package:', BridgeDetailsText) = 0 then\n"
                 "        RaiseException('Readable download label is missing from details');\n"
                "      SendMessage(BridgeCancelButton.Handle, $F5, 0, 0);\n"
                "    end;\n"
                "    if FileExists(StatusFile)",
            )
        source = temp / "simulation.iss"
        source.write_text(src, encoding="utf-8")
        built = subprocess.run(
            [str(ISCC), f"/dStage={stage}", f"/dOutputDir={temp}", str(source)],
            text=True, capture_output=True, timeout=60,
        )
        assert built.returncode == 0, built.stdout[-2000:] + built.stderr
        executable = next(temp.glob("*windows-x64-setup.exe"))
        setup_log = temp / "inno.log"
        env = dict(os.environ, LOCALAPPDATA=str(temp / "local"),
                   OPENVINO_SETUP_SIM_MODE=mode)
        result = subprocess.run(
            [str(executable), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART",
             f"/LOG={setup_log}"],
            env=env, timeout=60, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        inno_log = setup_log.read_text(errors="replace") if setup_log.exists() else ""
        assert "Runtime error" not in inno_log, inno_log[-2000:]
        status_files = list(logs.glob("status-*.txt"))
        assert len(status_files) == 1, (mode, result.returncode, inno_log[-1500:])
        expected_status = "0" if mode == "success" else "1"
        actual_status = status_files[0].read_text().strip()
        assert actual_status == expected_status, (
            mode, result.returncode, actual_status, inno_log[-2000:]
        )
        marker = (prior / "marker.txt").read_text().strip()
        assert marker == ("new" if mode == "success" else "old")
        if mode == "success":
            assert result.returncode == 0, inno_log[-2000:]
        else:
            assert result.returncode != 0, inno_log[-2000:]
        progress_files = list(logs.glob("progress-*.log"))
        assert len(progress_files) == 1
        details = progress_files[0].read_text(errors="replace")
        assert "Downloading Python package: torch-2.4.1.whl (201.7 MB)" in details
        assert "Requirement already satisfied:" not in details
        print(f"Inno {mode}: exit={result.returncode}, status={expected_status}, marker={marker}")


if __name__ == "__main__":
    for case in (sys.argv[1:] or ("success", "failure", "cancel")):
        run_case(case)
