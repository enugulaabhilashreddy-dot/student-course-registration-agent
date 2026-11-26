"""Small helpers for reading and safely writing UTF-8 JSON files."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


_lock_registry: dict[str, threading.Lock] = {}
_lock_registry_guard = threading.Lock()


class JsonStorageError(RuntimeError):
    """Raised when a JSON file cannot be read or written safely."""


def read_json_file(path: Path) -> Any:
    """Read JSON from *path* using standard UTF-8 and clear errors."""
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError as error:
        raise JsonStorageError(f"JSON file does not exist: {path}") from error
    except json.JSONDecodeError as error:
        raise JsonStorageError(f"Invalid JSON in {path}: {error.msg}") from error
    except UnicodeError as error:
        raise JsonStorageError(f"JSON file {path} is not valid UTF-8: {error}") from error
    except OSError as error:
        raise JsonStorageError(f"Could not read JSON file {path}: {error}") from error


def write_json_file_atomic(path: Path, data: Any) -> None:
    """Atomically replace *path* with indented, UTF-8 JSON without a BOM."""
    temporary_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(data, temporary_file, ensure_ascii=False, indent=2, allow_nan=False)
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
    except (OSError, TypeError, ValueError) as error:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise JsonStorageError(f"Could not safely write JSON file {path}: {error}") from error


@contextmanager
def exclusive_file_lock(path: Path) -> Iterator[None]:
    """Lock a stable sidecar file across threads and processes while updating *path*."""
    lock_key = str(path.resolve()).casefold()
    with _lock_registry_guard:
        thread_lock = _lock_registry.setdefault(lock_key, threading.Lock())

    lock_path = path.with_name(f".{path.name}.lock")
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with thread_lock:
            with lock_path.open("a+b") as lock_file:
                if os.name == "nt":
                    import msvcrt

                    lock_file.seek(0, os.SEEK_END)
                    if lock_file.tell() == 0:
                        lock_file.write(b"0")
                        lock_file.flush()
                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
                    try:
                        yield
                    finally:
                        lock_file.seek(0)
                        msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                    try:
                        yield
                    finally:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    except OSError as error:
        raise JsonStorageError(f"Could not lock JSON file {path}: {error}") from error
