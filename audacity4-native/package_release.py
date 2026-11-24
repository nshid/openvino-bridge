"""Build source-based Audacity 4 installer archives from a clean Git commit."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import tarfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def git(*args: str, capture: bool = False) -> str:
    command = ["git", "-c", f"safe.directory={ROOT.as_posix()}", *args]
    result = subprocess.run(command, cwd=ROOT, check=True,
                            capture_output=capture, text=capture)
    return result.stdout.strip() if capture else ""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True,
                        help="Release candidate identifier, for example 0.1.0-rc1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "release")
    parser.add_argument("--allow-unlicensed-candidate", action="store_true",
                        help="Build a private test candidate before the repository license is chosen")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:-rc[0-9]+)?", args.version):
        parser.error("--version must be MAJOR.MINOR.PATCH or MAJOR.MINOR.PATCH-rcN")
    if git("status", "--porcelain", capture=True):
        raise RuntimeError("Commit all source changes before packaging")
    if not (ROOT / "LICENSE").is_file() and not args.allow_unlicensed_candidate:
        raise RuntimeError("Add the chosen LICENSE before packaging a publishable release")
    if args.allow_unlicensed_candidate and "-rc" not in args.version:
        raise RuntimeError("An unlicensed test package must use an -rc version")
    commit = git("rev-parse", "HEAD", capture=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    prefix = f"openvino-bridge-audacity4-{args.version}/"
    archive_base = f"openvino-bridge-audacity4-{args.version}"
    assets = [
        ("zip", output / f"{archive_base}-windows.zip"),
        ("tar.gz", output / f"{archive_base}-linux.tar.gz"),
    ]
    for fmt, path in assets:
        git("archive", f"--format={fmt}", f"--prefix={prefix}",
            f"--output={path}", commit)
        if fmt == "zip":
            with zipfile.ZipFile(path) as archive:
                shell_files = ((name, archive.read(name)) for name in archive.namelist()
                               if name.endswith(".sh"))
                bad = [name for name, data in shell_files if b"\r\n" in data]
        else:
            with tarfile.open(path, "r:gz") as archive:
                shell_files = ((entry.name, archive.extractfile(entry).read())
                               for entry in archive if entry.isfile() and entry.name.endswith(".sh"))
                bad = [name for name, data in shell_files if b"\r\n" in data]
        if bad:
            raise RuntimeError(f"Archive contains CRLF shell scripts: {bad[:3]}")
    checksums = "".join(f"{sha256(path)}  {path.name}\n" for _, path in assets)
    (output / "SHA256SUMS").write_text(checksums, encoding="ascii")
    (output / "SOURCE_COMMIT").write_text(commit + "\n", encoding="ascii")
    print(f"Source commit: {commit}")
    for _, path in assets:
        print(f"{path.name}: {path.stat().st_size} bytes, SHA-256 {sha256(path)}")
    if args.allow_unlicensed_candidate:
        print("Private test candidate only: LICENSE is not yet selected")


if __name__ == "__main__":
    main()
