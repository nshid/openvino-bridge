"""Stage Audacity 4 setup payload and compile the Windows EXE.

The Linux packages use the same stage through build_linux_packages.sh.
Model weights, virtual environments, and machine-specific configurations are
intentionally excluded.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

from build_linux_portable import VERSION as PORTABLE_VERSION, build as build_portable


ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "release"
STAGE = RELEASE / "staging" / "openvino-bridge"


def include(relative: Path) -> bool:
    parts = relative.parts
    if len(parts) == 1 and relative.suffix == ".py":
        return True
    if parts[0] == "effects" and relative.suffix == ".py":
        return True
    if parts[0] == "audacity4-native":
        if relative.as_posix() in {
            "audacity4-native/package/wheels/pywhispercpp-1.5.1-cp312-cp312-win_amd64.whl",
            "audacity4-native/package/wheels/NOTICE.txt",
        }:
            return True
        if len(parts) == 2 and relative.suffix in {".ps1", ".sh", ".py", ".json"}:
            return True
        if len(parts) == 3 and parts[1] in {"effects", "package"}:
            return relative.suffix in {".js", ".ps1", ".sh", ".py", ".iss", ".txt"}
    return relative.as_posix() in {"tests/test_native.py", "LICENSE"}


def main() -> None:
    version = os.environ.get("OPENVINO_BRIDGE_PACKAGE_VERSION", PORTABLE_VERSION)
    if version != PORTABLE_VERSION:
        raise ValueError("Windows and portable Linux package versions differ")
    if not STAGE.resolve().is_relative_to(RELEASE.resolve()):
        raise ValueError("Package stage must stay inside the release directory")
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    tracked = subprocess.check_output(
        ["git", "-c", f"safe.directory={ROOT.as_posix()}", "ls-files", "-z"],
        cwd=ROOT,
    ).split(b"\0")
    candidates = [Path(name.decode("utf-8")) for name in tracked if name]
    candidates += [
        Path("audacity4-native/install_windows_audio_sr.ps1"),
        Path("audacity4-native/setup_package_windows.ps1"),
        Path("audacity4-native/setup_package_linux.sh"),
        Path("audacity4-native/fetch_models.py"),
        Path("audacity4-native/package/build_linux_packages.sh"),
        Path("audacity4-native/package/windows_setup.iss"),
        Path("audacity4-native/package/windows_setup_launcher.ps1"),
        Path("audacity4-native/package/ensure_windows_python.ps1"),
        Path("audacity4-native/package/create_windows_venv.ps1"),
        Path("audacity4-native/package/expand_tar_gz.ps1"),
        Path("audacity4-native/package/ensure_windows_vc_runtime.ps1"),
        Path("audacity4-native/package/setup_information.txt"),
        Path("audacity4-native/package/wheels/pywhispercpp-1.5.1-cp312-cp312-win_amd64.whl"),
        Path("audacity4-native/package/wheels/NOTICE.txt"),
        Path("LICENSE"),
    ]
    for relative in sorted(set(candidates)):
        if not include(relative):
            continue
        source = ROOT / relative
        if not source.is_file():
            raise FileNotFoundError(source)
        target = STAGE / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for platform, name in (
        ("windows", "openvino_bridge_native.dll"),
        ("linux", "openvino_bridge_native.so"),
    ):
        relative = Path("audacity4-native/build") / platform / "x86_64" / name
        source = ROOT / relative
        if not source.is_file():
            raise FileNotFoundError(f"Build the {platform} native bridge first: {source}")
        target = STAGE / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    (STAGE / "SETUP-NOTES.txt").write_text(
        f"OpenVINO Bridge for Audacity 4 version {version}\n"
        "Run the setup command as the Audacity user after installing this package.\n"
        "Windows setup downloads a verified portable Python 3.12 runtime when needed.\n"
        "Model weights and Python inference packages are downloaded when needed.\n"
        "Audacity 4 itself is not modified.\n"
        "AudioSR offers FP16/FP32 in its effect menu where matching models exist.\n"
        "MusicGen mono/stereo availability depends on the supplied model files.\n"
        "Bridge source: GPL-3.0-only; model assets have separate licenses.\n",
        encoding="utf-8",
    )
    print(f"Staged {sum(1 for path in STAGE.rglob('*') if path.is_file())} files: {STAGE}")
    portable = RELEASE / f"openvino-bridge-audacity4-{PORTABLE_VERSION}-linux-x86_64-portable.tar.gz"
    build_portable(STAGE, portable)
    print(f"Built {portable} SHA256 {hashlib.sha256(portable.read_bytes()).hexdigest()}")
    if sys.platform == "win32":
        compiler = RELEASE / "tooling" / "InnoSetup6" / "ISCC.exe"
        if not compiler.is_file():
            raise FileNotFoundError(f"Inno Setup compiler is missing: {compiler}")
        cmd = [str(compiler), f"/dStage={STAGE}", f"/dOutputDir={RELEASE}",
               f"/dBridgeVersion={version}",
               str(ROOT / "audacity4-native/package/windows_setup.iss")]
        subprocess.run(cmd, check=True)
        exe = RELEASE / f"openvino-bridge-audacity4-{version}-windows-x64-setup.exe"
        print(f"Built {exe} SHA256 {hashlib.sha256(exe.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
