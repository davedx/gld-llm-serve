"""Append-only structured JSONL request/response logger for gld-serve.

Writes one JSON record per generation request (200, cancelled, 429, 4xx/5xx) off the GPU
thread so logs are immediately tail-able and directly queryable via `jq` or `duckdb`.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class RequestLogger:
    def __init__(self, path: str | Path, *, rotate_mb: float = 256.0):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rotate_bytes = int(rotate_mb * 1024 * 1024) if rotate_mb > 0 else 0
        self._lock = threading.Lock()
        self._fh = open(self.path, "a", encoding="utf-8")
        self.records_written = 0

    def _maybe_rotate(self) -> None:
        if self.rotate_bytes <= 0:
            return
        if self._fh.tell() < self.rotate_bytes:
            return
        self._fh.close()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        rotated = self.path.with_name(f"{self.path.stem}.{stamp}{self.path.suffix}")
        self.path.rename(rotated)
        self._fh = open(self.path, "a", encoding="utf-8")

    def log(self, record: dict[str, Any]) -> None:
        if "ts" not in record:
            record = {"ts": utc_now_iso(), **record}
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            if self._fh.closed:
                return
            self._maybe_rotate()
            self._fh.write(line)
            self._fh.flush()
            self.records_written += 1

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.flush()
                self._fh.close()
