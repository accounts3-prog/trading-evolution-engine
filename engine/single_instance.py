"""Allows only one engine per bot. Two copies would trade the same account at the same time."""
from __future__ import annotations

from pathlib import Path


class AlreadyRunning(RuntimeError):
    pass


def hold_lock(path: Path):
    """Lock ``path`` until this process ends. Windows drops the lock even after a crash or power cut, so a
    leftover file never blocks the next start. Keep the returned handle referenced."""
    f = open(path, "a+b")
    try:
        f.seek(0)
        try:
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except ImportError:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        f.close()
        raise AlreadyRunning(str(path)) from exc
    return f
