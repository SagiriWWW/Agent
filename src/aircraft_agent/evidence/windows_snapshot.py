"""Windows evidence persistence using a single atomically replaced v2 snapshot."""

from contextlib import contextmanager
import errno
from pathlib import Path

import pywintypes
import win32con
import win32file

from aircraft_agent.common import file_locks
from aircraft_agent.common.utils import stable_json, write_json
from aircraft_agent.evidence.storage import (
    LOG_FILE, PENDING_FILE, PROTOCOL_FILE, RECOVERY_DIR, RECOVERY_FILE, SNAPSHOT_FILE,
    EvidenceStorageError, _entry_exists, _envelope,
)
from aircraft_agent.evidence.verification import verify_evidence_snapshot_bytes

MODE = "windows_snapshot"


@contextmanager
def _open_windows_path(path: Path, *, directory: bool = False):
    flags = win32file.FILE_FLAG_OPEN_REPARSE_POINT
    sharing = win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE
    if directory:
        flags |= win32con.FILE_FLAG_BACKUP_SEMANTICS
    else:
        sharing |= win32con.FILE_SHARE_DELETE
    try:
        handle = win32file.CreateFile(
            str(path), win32con.GENERIC_READ, sharing, None,
            win32con.OPEN_EXISTING, flags, None,
        )
    except pywintypes.error as exc:
        if exc.winerror in (2, 3):
            raise FileNotFoundError(errno.ENOENT, str(path)) from exc
        raise OSError(str(exc)) from exc
    try:
        attributes = win32file.GetFileInformationByHandle(handle)[0]
        if attributes & win32con.FILE_ATTRIBUTE_REPARSE_POINT:
            raise OSError(errno.ELOOP, "Evidence paths cannot be reparse points", str(path))
        if bool(attributes & win32con.FILE_ATTRIBUTE_DIRECTORY) != directory:
            raise OSError(errno.ENOTDIR, "Unexpected evidence path type", str(path))
        yield handle
    finally:
        handle.Close()


def read_snapshot(root: Path, run_id: str) -> bytes:
    run_dir = root / run_id
    with _open_windows_path(root, directory=True), _open_windows_path(run_dir, directory=True):
        with _open_windows_path(run_dir / SNAPSHOT_FILE) as handle:
            chunks = []
            while True:
                try:
                    _, data = win32file.ReadFile(handle, 65536)
                except pywintypes.error as exc:
                    if exc.winerror == 38:
                        break
                    raise OSError(str(exc)) from exc
                if not data:
                    break
                chunks.append(data)
            return b"".join(chunks)


class WindowsSnapshotStorage:
    """Serialize cooperative writers and reject stale or invalid snapshots."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.mode = "uninitialized"
        self.nodes = []
        self.tail = []
        raw = self._read()
        if raw is None:
            return
        if isinstance(raw, dict) and raw.get("storage_mode") == MODE:
            self.mode = MODE
            self.nodes = raw["nodes"]
            self.tail = raw["tail_node_ids"]
        else:
            self.mode = "legacy_snapshot"

    def _read(self):
        if any(_entry_exists(self.run_dir / name) for name in
               (PROTOCOL_FILE, LOG_FILE, PENDING_FILE, RECOVERY_FILE, RECOVERY_DIR)):
            raise EvidenceStorageError("Windows 快照存储不能继续写入 JSONL 证据运行。")
        try:
            data = read_snapshot(self.run_dir.parent, self.run_dir.name)
        except FileNotFoundError:
            return None
        raw, verdict = verify_evidence_snapshot_bytes(data)
        if isinstance(raw, dict) and raw.get("storage_mode") == MODE:
            tail = raw.get("tail_node_ids")
            if verdict["status"] != "pass" or not isinstance(tail, list) or len(tail) > 1 or any(
                not isinstance(node_id, str)
                or node_id not in {node["node_id"] for node in raw["nodes"]}
                for node_id in tail
            ):
                raise EvidenceStorageError("Windows 证据快照校验失败。")
        elif raw is None:
            raise EvidenceStorageError("无法读取现有证据快照。")
        return raw

    @staticmethod
    def _snapshot(nodes, tail):
        return {**_envelope(nodes), "storage_mode": MODE, "tail_node_ids": tail}

    @contextmanager
    def writer(self):
        if self.mode == "legacy_snapshot":
            raise EvidenceStorageError("旧证据快照只读。")
        with _open_windows_path(self.run_dir, directory=True):
            with (self.run_dir / ".windows-evidence.lock").open("a+b") as lock:
                file_locks.flock(lock, file_locks.LOCK_EX)
                raw = self._read()
                if self.mode == "uninitialized" and raw is None:
                    self._write([], [])
                elif stable_json(raw) != stable_json(self._snapshot(self.nodes, self.tail)):
                    raise EvidenceStorageError("Windows 证据快照已被其他写入者更新。", state="stale_instance")
                yield

    def validate_memory(self, nodes, tail):
        if stable_json(nodes) != stable_json(self.nodes) or tail != self.tail:
            raise EvidenceStorageError("内存与已保存的 Windows 证据快照不一致。", state="stale_instance")

    def _write(self, nodes, tail):
        snapshot = self._snapshot(nodes, tail)
        _, verdict = verify_evidence_snapshot_bytes(stable_json(snapshot).encode("utf-8"))
        if verdict["status"] != "pass":
            raise EvidenceStorageError("待保存的 Windows 证据快照校验失败。", state="not_committed")
        write_json(self.run_dir / SNAPSHOT_FILE, snapshot)
        self.mode = MODE
        self.nodes, self.tail = nodes, tail

    def commit(self, node, tail):
        self._write([*self.nodes, node], tail)
