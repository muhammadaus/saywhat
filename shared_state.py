"""Durable shared state for SayWhat prompt coaching.

Voice recognition needs to remain specific to the active Hermes profile, but prompt
phrasing habits are useful across the user's profiles. This store therefore holds
the prompt-coaching history at one user-level path, and the doubtful words kept for
review (review.py), which the daily report and the phone transcriber also need.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, TextIO

try:  # Unix hosts: lock across profile/gateway processes.
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback still has thread safety.
    fcntl = None


_DEFAULT_PATH = Path.home() / ".hermes" / "plugin-data" / "saywhat" / "shared-coaching.json"


class SharedCoachingStore:
    """Small JSON key-value store shared by all profiles of one OS user.

    ``transaction()`` prevents concurrent gateway processes from overwriting one
    another when a prompt review updates several related keys.
    """

    def __init__(self, path: str | Path | None = None):
        configured = os.environ.get("HERMES_SAYWHAT_SHARED_COACHING_PATH", "").strip()
        self.path = Path(path or configured or _DEFAULT_PATH).expanduser()
        self._mutex = threading.RLock()
        self._depth = 0
        self._data: dict[str, Any] | None = None
        self._dirty = False
        self._lock_file: TextIO | None = None

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return {}

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.path.parent.chmod(0o700)
        except OSError:
            pass
        fd, tmp_name = tempfile.mkstemp(prefix=".shared-coaching-", dir=self.path.parent, text=True)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False, separators=(",", ":"))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp_name, 0o600)
            os.replace(tmp_name, self.path)
        finally:
            try:
                os.unlink(tmp_name)
            except FileNotFoundError:
                pass

    @contextmanager
    def transaction(self) -> Iterator["SharedCoachingStore"]:
        with self._mutex:
            outer = self._depth == 0
            if outer:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._lock_file = self.path.with_suffix(self.path.suffix + ".lock").open("a+", encoding="utf-8")
                if fcntl is not None:
                    fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_EX)
                self._data = self._read()
                self._dirty = False
            self._depth += 1
            try:
                yield self
            finally:
                self._depth -= 1
                if outer:
                    try:
                        if self._dirty:
                            self._write(self._data or {})
                    finally:
                        lock_file = self._lock_file
                        if lock_file is not None and fcntl is not None:
                            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                        if lock_file is not None:
                            lock_file.close()
                        self._lock_file = None
                        self._data = None
                        self._dirty = False

    def get(self, key: str, default: Any = None) -> Any:
        if self._depth:
            return copy.deepcopy((self._data or {}).get(key, default))
        with self.transaction():
            return copy.deepcopy((self._data or {}).get(key, default))

    def set(self, key: str, value: Any) -> None:
        if self._depth:
            assert self._data is not None
            self._data[key] = copy.deepcopy(value)
            self._dirty = True
            return
        with self.transaction():
            assert self._data is not None
            self._data[key] = copy.deepcopy(value)
            self._dirty = True
