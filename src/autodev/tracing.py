"""Run tracing: append-only JSONL event log + JSON artifacts per run (replayable, secret-redacted)."""

from __future__ import annotations

import json
import threading
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any

from autodev.security import redact


class Tracer:
    def __init__(self, run_dir: Path | None = None, run_id: str = "") -> None:
        self.run_dir = run_dir
        self.run_id = run_id
        self.counts: Counter[str] = Counter()
        self._lock = threading.Lock()
        self._fh: IO[str] | None = None
        if run_dir is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
            self._fh = (run_dir / "trace.jsonl").open("a", encoding="utf-8")

    def event(self, kind: str, **data: Any) -> None:
        record = {"ts": round(time.time(), 3), "run_id": self.run_id, "kind": kind, **data}
        line = redact(json.dumps(record, default=str, ensure_ascii=False))
        with self._lock:
            self.counts[kind] += 1
            if self._fh is not None:
                self._fh.write(line + "\n")
                self._fh.flush()

    @contextmanager
    def span(self, kind: str, **data: Any) -> Iterator[None]:
        started = time.monotonic()
        self.event(f"{kind}.start", **data)
        try:
            yield
        except BaseException as exc:
            self.event(
                f"{kind}.error",
                error=f"{type(exc).__name__}: {exc}"[:1000],
                duration_s=self._since(started),
                **data,
            )
            raise
        self.event(f"{kind}.end", duration_s=self._since(started), **data)

    def write_json(self, name: str, obj: Any) -> Path | None:
        return self.write_text(name, json.dumps(obj, indent=2, default=str, ensure_ascii=False))

    def write_text(self, name: str, text: str) -> Path | None:
        if self.run_dir is None:
            return None
        path = self.run_dir / name
        path.write_text(redact(text), encoding="utf-8")
        return path

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None

    @staticmethod
    def _since(started: float) -> float:
        return round(time.monotonic() - started, 3)
