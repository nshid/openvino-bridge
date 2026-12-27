"""Flag likely private paths and credentials in reachable Git history and source.

This reports categories and paths, never the matched value. Review every hit
before changing repository visibility. It is intentionally a screening tool.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "user-home-path": re.compile(
        rb"(?i)(?:[a-z]:[\\/]Users[\\/][a-z0-9_.-]+|"
        rb"/mnt/[a-z]/Users/[a-z0-9_.-]+|"
        rb"/home/(?!user(?:name)?(?:[\\/]|\b)|example(?:[\\/]|\b))[a-z0-9_.-]+)"
    ),
    "machine-name": re.compile(rb"(?i)\bDESKTOP-[A-Z0-9]{6,}\b"),
    "absolute-drive-path": re.compile(rb"(?i)\b[a-z]:[\\/](?:[a-z0-9_. -]+[\\/]){2,}"),
    "developer-drive": re.compile(rb"(?i)\b[h-j]:[\\/]"),
    "developer-mount": re.compile(rb"(?i)/mnt/[h-j]/"),
    "email-address": re.compile(rb"(?i)\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b"),
    "github-token": re.compile(rb"\b(?:gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{25,})\b"),
    "cloud-key": re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "private-key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}


def git(*args: str, input: bytes | None = None) -> bytes:
    proc = subprocess.run(
        ["git", "-c", f"safe.directory={ROOT.as_posix()}", *args],
        cwd=ROOT, input=input, capture_output=True, check=True,
    )
    return proc.stdout


def inspect(label: str, data: bytes, findings: set[tuple[str, str]]) -> None:
    if len(data) > 10_000_000 or b"\x00" in data[:8192]:
        return
    for kind, pattern in PATTERNS.items():
        if pattern.search(data):
            findings.add((kind, label))


def main() -> None:
    objects = {}
    refs = sys.argv[1:] or ["--all"]
    for line in git("rev-list", "--objects", *refs).splitlines():
        sha, _, name = line.partition(b" ")
        objects[sha] = name.decode("utf-8", "replace") or sha.decode("ascii")
    stream = git("cat-file", "--batch", input=b"\n".join(objects) + b"\n")
    pos = 0
    findings: set[tuple[str, str]] = set()
    blobs = 0
    for _ in objects:
        end = stream.index(b"\n", pos)
        sha, kind, size = stream[pos:end].split()
        count = int(size)
        data = stream[end + 1:end + 1 + count]
        pos = end + 2 + count
        if kind == b"blob":
            blobs += 1
            inspect("history:" + objects[sha], data, findings)
    current = git("ls-files", "--cached", "--others", "--exclude-standard", "-z")
    for raw in filter(None, current.split(b"\x00")):
        name = raw.decode("utf-8", "replace")
        path = ROOT / name
        if path.is_file():
            inspect("current:" + name, path.read_bytes(), findings)
    print(f"Scanned {blobs} historical blobs and the current source tree.")
    for kind, name in sorted(findings):
        print(f"{kind}: {name}")
    print(f"Findings: {len(findings)}")


if __name__ == "__main__":
    main()
