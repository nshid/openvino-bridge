"""Execute the installer's timestamp expression in the real Inno runtime."""

from pathlib import Path
import re
import subprocess
import tempfile


root = Path(__file__).resolve().parents[1]
script = (root / "audacity4-native/package/windows_setup.iss").read_text()
match = re.search(r"RunID := (GetDateTimeString\([^;]+\));", script)
assert match, "Installer run timestamp not found"
compiler = root / "release/tooling/InnoSetup6/ISCC.exe"
scratch = root / "trial-output"
scratch.mkdir(exist_ok=True)
assert scratch.resolve().is_relative_to(root.resolve())

with tempfile.TemporaryDirectory(prefix="openvino-inno-date-", dir=scratch) as name:
    temp = Path(name).resolve()
    source = temp / "probe.iss"
    source.write_text(
        "[Setup]\nAppId={{9880404F-1E13-4B5B-958E-15CA06898208}\n"
        "AppName=Inno Date Probe\nAppVersion=1\nPrivilegesRequired=lowest\n"
        f"DefaultDirName={temp / 'installed'}\n"
        "DisableDirPage=yes\nUninstallable=no\nCreateUninstallRegKey=no\n"
        f"OutputDir={temp}\nOutputBaseFilename=probe\n"
        "[Code]\nprocedure CurStepChanged(CurStep: TSetupStep);\n"
        "var RunID: String;\nbegin\n"
        "  if CurStep <> ssPostInstall then Exit;\n"
        f"  RunID := {match.group(1)};\n"
        "  Log('INNO_DATE_PROBE=' + RunID);\nend;\n",
        encoding="utf-8",
    )
    compilation = subprocess.run([str(compiler), str(source)], capture_output=True, text=True)
    assert compilation.returncode == 0, compilation.stdout + compilation.stderr
    log = temp / "setup.log"
    result = subprocess.run(
        [str(temp / "probe.exe"), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART",
         f"/LOG={log}"],
        timeout=20,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    content = log.read_text(errors="replace") if log.exists() else ""
    assert result.returncode == 0 and "INNO_DATE_PROBE=" in content, (
        result.returncode, content[-1000:]
    )
    print("Inno runtime timestamp: OK")
