"""Advisory whole-file locks used by the local stores."""

import os

if os.name != "nt":
    from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock
else:
    import errno
    import msvcrt

    import pywintypes
    import win32con
    import win32file

    LOCK_EX = 1
    LOCK_NB = 2
    LOCK_UN = 4

    def flock(file, operation: int) -> None:
        fd = file if isinstance(file, int) else file.fileno()
        handle = msvcrt.get_osfhandle(fd)
        overlapped = pywintypes.OVERLAPPED()
        if operation == LOCK_UN:
            win32file.UnlockFileEx(handle, 0, 0xFFFFFFFF, 0xFFFFFFFF, overlapped)
            return
        flags = win32con.LOCKFILE_EXCLUSIVE_LOCK
        if operation & LOCK_NB:
            flags |= win32con.LOCKFILE_FAIL_IMMEDIATELY
        try:
            win32file.LockFileEx(handle, flags, 0, 0xFFFFFFFF, 0xFFFFFFFF, overlapped)
        except pywintypes.error as exc:
            if exc.winerror == 33:
                raise BlockingIOError(errno.EWOULDBLOCK, "file is locked") from exc
            raise
