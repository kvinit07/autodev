"""Host-process sandbox: scrubbed env, own process group, hard timeouts, ulimits.

Use it on disposable machines (GitHub Actions runners, CI, dev containers). For untrusted code on a
long-lived host prefer :class:`~autodev.sandbox.docker.DockerSandbox`.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path

from autodev.sandbox.base import ExecResult, execute
from autodev.security import scrub_env

_ULIMITS = "ulimit -c 0 2>/dev/null; ulimit -f 2097152 2>/dev/null; "


class LocalSandbox:
    name = "local"

    def __init__(
        self, workdir: Path, *, default_timeout: float = 900, env: Mapping[str, str] | None = None
    ) -> None:
        self.workdir = Path(workdir).resolve()
        self.default_timeout = default_timeout
        self._env = scrub_env(env)
        self._shell = shutil.which("bash") or "/bin/sh"

    def run(self, command: str, *, timeout: float | None = None) -> ExecResult:
        return execute(
            [self._shell, "-c", _ULIMITS + command],
            cwd=self.workdir,
            env=self._env,
            timeout=timeout or self.default_timeout,
            display=command,
        )

    def lockdown(self) -> None:
        return None

    def close(self) -> None:
        return None
