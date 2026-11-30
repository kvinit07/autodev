"""Docker sandbox: one throwaway container per run, the repo bind-mounted at /workspace.

Hardening: no new privileges, all capabilities dropped, memory/CPU/PID limits, host uid (so files stay
owned by the runner), and network access only during the setup phase (``docker_network=setup``).
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from autodev.sandbox.base import ExecResult, execute
from autodev.security import scrub_env

log = logging.getLogger(__name__)

Runner = Callable[..., Any]


class DockerSandbox:
    name = "docker"

    def __init__(
        self,
        workdir: Path,
        *,
        image: str,
        memory: str = "4g",
        cpus: str = "2",
        network: str = "setup",
        default_timeout: float = 900,
        docker: str = "docker",
        runner: Runner = subprocess.run,
    ) -> None:
        self.workdir = Path(workdir).resolve()
        self.image = image
        self.memory = memory
        self.cpus = cpus
        self.network = network
        self.default_timeout = default_timeout
        self.docker = shutil.which(docker) or docker
        self.container = f"autodev-{uuid.uuid4().hex[:12]}"
        self._runner = runner
        self._started = False

    def start_command(self) -> list[str]:
        cmd = [
            self.docker, "run", "-d", "--rm", "--name", self.container,
            "--network", "none" if self.network == "none" else "bridge",
            "--memory", self.memory, "--cpus", self.cpus, "--pids-limit", "1024",
            "--security-opt", "no-new-privileges", "--cap-drop", "ALL",
            "-e", "HOME=/tmp", "-e", "CI=true", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "NO_COLOR=1",
            "-v", f"{self.workdir}:/workspace", "-w", "/workspace",
        ]  # fmt: skip
        if hasattr(os, "getuid"):
            cmd += ["--user", f"{os.getuid()}:{os.getgid()}"]
        return [*cmd, self.image, "sleep", "infinity"]

    def start(self) -> None:
        if self._started:
            return
        self._runner(self.start_command(), check=True, capture_output=True, text=True, timeout=600)
        self._started = True
        log.info("started sandbox container %s (%s)", self.container, self.image)

    def exec_command(self, command: str, timeout: float) -> list[str]:
        return [
            self.docker, "exec", "-w", "/workspace", self.container,
            "timeout", "-s", "KILL", str(int(timeout)), "sh", "-c", command,
        ]  # fmt: skip

    def run(self, command: str, *, timeout: float | None = None) -> ExecResult:
        self.start()
        limit = timeout or self.default_timeout
        result = execute(
            self.exec_command(command, limit),
            cwd=self.workdir,
            env=scrub_env(),
            timeout=limit + 30,
            display=command,
        )
        if result.exit_code == 137 and result.duration_s >= limit - 1:
            result.timed_out = True
        return result

    def lockdown(self) -> None:
        if self._started and self.network == "setup":
            self._runner(
                [self.docker, "network", "disconnect", "-f", "bridge", self.container],
                check=False, capture_output=True, text=True, timeout=60,
            )  # fmt: skip
            log.info("network access removed from %s", self.container)

    def close(self) -> None:
        if self._started:
            self._runner(
                [self.docker, "rm", "-f", self.container],
                check=False,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self._started = False
