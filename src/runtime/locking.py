from __future__ import annotations

from contextlib import AbstractContextManager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from .errors import RuntimeGuardError
from .paths import assert_no_reparse_in_chain


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path).expanduser().absolute()
    assert_no_reparse_in_chain(path, "control document")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeGuardError("STATE_WRITE_FAILED", f"cannot create control directory {path.parent}: {exc}") from exc
    assert_no_reparse_in_chain(path, "control document")
    try:
        fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    except OSError as exc:
        raise RuntimeGuardError("STATE_WRITE_FAILED", f"cannot create temporary control file in {path.parent}: {exc}") from exc
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        assert_no_reparse_in_chain(path, "control document")
        os.replace(temporary, path)
    except OSError as exc:
        raise RuntimeGuardError("STATE_WRITE_FAILED", f"cannot write {path}: {exc}") from exc
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def _acquire_file_lock(lock_path: Path, *, busy_code: str = "SYNC_MUTEX_BUSY"):
    lock_path = Path(lock_path).expanduser().absolute()
    assert_no_reparse_in_chain(lock_path, "writer mutex")
    try:
        handle = lock_path.open("a+b")
    except OSError as exc:
        raise RuntimeGuardError(busy_code, f"cannot open writer mutex: {lock_path}") from exc
    try:
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert_no_reparse_in_chain(lock_path, "writer mutex")
        if os.name == "nt":
            _assert_windows_handle_path(handle, lock_path)
    except RuntimeGuardError:
        handle.close()
        raise
    except (OSError, IOError) as exc:
        handle.close()
        raise RuntimeGuardError(busy_code, f"writer mutex is busy: {lock_path}") from exc
    return handle


def _assert_windows_handle_path(handle, expected: Path) -> None:
    """Prove a Windows lock handle was not opened through a reparse alias."""
    if os.name != "nt":
        return
    import ctypes
    import msvcrt

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_final_path = kernel32.GetFinalPathNameByHandleW
    get_final_path.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32]
    get_final_path.restype = ctypes.c_uint32
    buffer = ctypes.create_unicode_buffer(32768)
    result = get_final_path(msvcrt.get_osfhandle(handle.fileno()), buffer, len(buffer), 0)
    if result == 0 or result >= len(buffer):
        raise RuntimeGuardError("REPARSE_POINT", f"cannot verify writer mutex handle: {expected}")
    actual = buffer.value
    if actual.startswith("\\\\?\\"):
        actual = actual[4:]
    expected_key = os.path.normcase(os.path.normpath(os.path.abspath(os.fspath(expected))))
    actual_key = os.path.normcase(os.path.normpath(actual))
    if actual_key != expected_key:
        raise RuntimeGuardError("REPARSE_POINT", f"writer mutex resolves outside its approved path: {expected}")


def _release_file_lock(handle) -> None:
    if handle is None:
        return
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


class FileMutex(AbstractContextManager["FileMutex"]):
    """A cross-process file lock."""

    def __init__(self, lock_path: Path):
        self.lock_path = Path(lock_path).expanduser().absolute()
        self._handle = None

    @property
    def is_held(self) -> bool:
        """Whether this mutex currently owns its cross-process lock."""
        return self._handle is not None

    def __enter__(self) -> "FileMutex":
        assert_no_reparse_in_chain(self.lock_path, "writer mutex")
        try:
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeGuardError("SYNC_MUTEX_FAILED", f"cannot create mutex directory: {self.lock_path.parent}") from exc
        assert_no_reparse_in_chain(self.lock_path, "writer mutex")
        self._handle = _acquire_file_lock(self.lock_path)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        handle, self._handle = self._handle, None
        _release_file_lock(handle)
        return False


class WriterLease(FileMutex):
    """Exclusive lease for writes under one scientific runtime root."""

    def __init__(self, runtime_root: Path, *, job_id: str):
        self.runtime_root = Path(runtime_root).expanduser().absolute()
        self.job_id = job_id
        # Keep the on-disk lock location used by existing scientific runs.
        self.control_root = self.runtime_root / ".sync"
        self.writer_state_path = self.control_root / "writer_state.json"
        super().__init__(self.control_root / "mutex.lock")

    def __enter__(self) -> "WriterLease":
        if not self.runtime_root.exists() or not self.runtime_root.is_dir():
            raise RuntimeGuardError("RUNTIME_ROOT_INVALID", f"runtime root is not a directory: {self.runtime_root}")
        assert_no_reparse_in_chain(self.runtime_root, "runtime root")
        assert_no_reparse_in_chain(self.control_root, "writer control directory")
        try:
            self.control_root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeGuardError("RUNTIME_ROOT_INVALID", f"cannot create writer control directory: {self.control_root}") from exc
        assert_no_reparse_in_chain(self.writer_state_path, "writer state")
        try:
            super().__enter__()
            _write_json_atomic(
                self.writer_state_path,
                {"job_id": self.job_id, "pid": os.getpid(), "status": "running", "started_utc": _utc_now()},
            )
        except BaseException:
            handle, self._handle = self._handle, None
            _release_file_lock(handle)
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            _write_json_atomic(
                self.writer_state_path,
                {
                    "job_id": self.job_id,
                    "pid": os.getpid(),
                    "status": "failed" if exc is not None else "released",
                    "finished_utc": _utc_now(),
                },
            )
        finally:
            super().__exit__(exc_type, exc, tb)
        return False
