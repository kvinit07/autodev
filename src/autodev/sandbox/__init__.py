"""Command execution sandboxes."""

from __future__ import annotations

import shutil
from pathlib import Path

from autodev.config import ConfigError, Settings
from autodev.sandbox.base import ExecResult, Sandbox
from autodev.sandbox.docker import DockerSandbox
from autodev.sandbox.local import LocalSandbox

__all__ = ["DockerSandbox", "ExecResult", "LocalSandbox", "Sandbox", "create_sandbox"]


def create_sandbox(settings: Settings, workdir: Path, *, image: str | None = None) -> Sandbox:
    if settings.sandbox == "docker":
        if not shutil.which("docker"):
            raise ConfigError("AUTODEV_SANDBOX=docker but the docker CLI is not installed")
        return DockerSandbox(
            workdir,
            image=image or settings.docker_image,
            memory=settings.docker_memory,
            cpus=settings.docker_cpus,
            network=settings.docker_network,
            default_timeout=settings.command_timeout_s,
        )
    return LocalSandbox(workdir, default_timeout=settings.command_timeout_s)
