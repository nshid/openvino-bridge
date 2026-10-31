"""Conservative, on-next-run expiry for Audacity's idle AudioSR jobs.

Only immediate plugin-owned job directories under the configured root are eligible.
The lock is held by the bridge for the whole effect run, including retries.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import re
import shutil
import tempfile
import time


_JOB_NAME = re.compile(r"job-\d+-\d+-\d+\Z")
_LOCK_NAME = ".active.lock"
_WORK_NAME = "output.wav.audiosr-work"


def _is_link(path: Path) -> bool:
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def plugin_job_root(output: Path, configured_root: str | None = None) -> Path | None:
    """Return only the configured root for our Audacity staging layout."""
    folder = output.parent
    root = folder.parent
    expected = (Path(configured_root) if configured_root
                else Path(tempfile.gettempdir()) / "OpenVINOBridge")
    if (output.name != "output.wav" or not _JOB_NAME.fullmatch(folder.name)
            or not expected.is_absolute() or expected == Path(expected.anchor)
            or root != expected or _is_link(root) or _is_link(folder)):
        return None
    return root


@contextmanager
def job_lock(folder: Path):
    """Hold a cross-process byte lock; yield False if a job is already active."""
    # Keep the handle outside the job: Windows cannot remove a directory that
    # contains an open lock file, even if this process owns that lock.
    locks = folder.parent / ".locks"
    if _is_link(locks):
        raise OSError("Refusing a redirected AudioSR lock directory")
    locks.mkdir(exist_ok=True)
    path = locks / (folder.name + ".lock")
    with path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _contents_are_owned(folder: Path) -> bool:
    """Refuse folders with unfamiliar top-level entries or any reparse link."""
    for entry in folder.iterdir():
        if _is_link(entry):
            return False
        if entry.name not in ("input.wav", "output.wav", _WORK_NAME, _LOCK_NAME) \
                and not re.fullmatch(r"process-\d+\.log", entry.name):
            return False
        if entry.name == _WORK_NAME and not entry.is_dir():
            return False
        if entry.name != _WORK_NAME and not entry.is_file():
            return False
    for current, dirs, files in os.walk(folder, followlinks=False):
        for name in dirs + files:
            if _is_link(Path(current) / name):
                return False
    return True


def _last_activity(folder: Path, fallback: float) -> float:
    latest = fallback
    for current, dirs, files in os.walk(folder, followlinks=False):
        for name in dirs + files:
            path = Path(current) / name
            if path == folder / _LOCK_NAME:
                continue
            latest = max(latest, path.stat().st_mtime)
    return latest


def prune_expired_jobs(root: Path, retention_days: int, keep: Path,
                       now: float | None = None) -> list[Path]:
    """Remove idle owned jobs older than retention; never touch `keep`."""
    if retention_days < 7 or retention_days > 365:
        raise ValueError("job retention must be 7..365 days")
    if _is_link(root) or not root.is_dir():
        return []
    cutoff = (time.time() if now is None else now) - retention_days * 86400
    removed: list[Path] = []
    for folder in root.iterdir():
        try:
            if (folder == keep or not _JOB_NAME.fullmatch(folder.name)
                    or _is_link(folder) or not folder.is_dir()):
                continue
            original_activity = _last_activity(folder, folder.stat().st_mtime)
            if original_activity >= cutoff or not _contents_are_owned(folder):
                continue
            with job_lock(folder) as acquired:
                if not acquired:
                    continue
                # Ignore the lock we just created, but catch new progress/logs.
                if (_last_activity(folder, original_activity) >= cutoff
                        or not _contents_are_owned(folder)):
                    continue
                shutil.rmtree(folder)
                removed.append(folder)
                print(f"bridge=job-expired removed={folder}", flush=True)
        except OSError as exc:
            print(f"bridge=job-expiry-skip path={folder} reason={exc}", flush=True)
    return removed
