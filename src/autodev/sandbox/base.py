"""Sandbox abstraction for executing untrusted commands (tests, builds, agent shell commands)."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Protocol

from autodev.utils import strip_ansi, truncate_middle

HEAD_BYTES = 400_000
TAIL_BYTES = 1_200_000


@dataclass
class ExecResult:
    command: str
    exit_code: int
    output: str
    duration_s: float
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def render(self, max_chars: int = 8_000) -> str:
        status = "TIMED OUT" if self.timed_out else f"exit code {self.exit_code}"
        body = truncate_middle(self.output.strip(), max_chars) or "(no output)"
        return f"$ {self.command}\n[{status}, {self.duration_s:.1f}s]\n{body}"


class Sandbox(Protocol):
    name: str
    workdir: Path

    def run(self, command: str, *, timeout: float | None = None) -> ExecResult: ...

    def lockdown(self) -> None:
        """Called after the setup phase (e.g. to cut network access)."""

    def close(self) -> None: ...


def _drain(stream: IO[bytes], sink: dict[str, object]) -> None:
    head, tail, total = bytearray(), bytearray(), 0
    reader = getattr(stream, "read1", stream.read)
    while chunk := reader(65536):
        total += len(chunk)
        if len(head) < HEAD_BYTES:
            take = HEAD_BYTES - len(head)
            head += chunk[:take]
            chunk = chunk[take:]
        if chunk:
            tail += chunk
            if len(tail) > TAIL_BYTES:
                del tail[: len(tail) - TAIL_BYTES]
    sink.update(head=bytes(head), tail=bytes(tail), total=total)


def execute(argv: list[str], *, cwd: Path, env: dict[str, str], timeout: float, display: str) -> ExecResult:
    """Run ``argv`` in its own process group with a hard timeout and bounded output capture."""
    started = time.monotonic()
    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    sink: dict[str, object] = {}
    assert proc.stdout is not None
    thread = threading.Thread(target=_drain, args=(proc.stdout, sink), daemon=True)
    thread.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        proc.wait()
    thread.join(timeout=10)
    head = sink.get("head", b"")
    tail = sink.get("tail", b"")
    total = sink.get("total", 0)
    assert isinstance(head, bytes) and isinstance(tail, bytes) and isinstance(total, int)
    dropped = total - len(head) - len(tail)
    raw = head + (f"\n... [{dropped} bytes of output dropped] ...\n".encode() if dropped > 0 else b"") + tail
    output = strip_ansi(raw.decode("utf-8", errors="replace"))
    return ExecResult(
        display,
        proc.returncode if not timed_out else -9,
        output,
        round(time.monotonic() - started, 2),
        timed_out,
    )
