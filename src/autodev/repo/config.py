"""Per-repository configuration (``.autodev.yml``) and build/test command auto-detection."""

from __future__ import annotations

import json
import logging
import re
import tomllib
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, ValidationError

log = logging.getLogger(__name__)

CONFIG_FILES = (".autodev.yml", ".autodev.yaml")


class RepoConfig(BaseModel):
    setup: str | None = None  # e.g. pip install -e ".[dev]"
    test: str | None = None  # e.g. python -m pytest -q
    lint: str | None = None
    instructions: str = ""  # house rules appended to the agent prompt
    exclude: list[str] = Field(default_factory=list)  # globs hidden from the index
    protected_paths: list[str] = Field(default_factory=list)  # globs the agent may not modify
    max_changed_lines: int = 1500
    docker_image: str | None = None


def load_repo_config(root: Path) -> RepoConfig:
    for name in CONFIG_FILES:
        path = root / name
        if path.is_file():
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
                return RepoConfig.model_validate(data)
            except (yaml.YAMLError, ValidationError) as exc:
                log.warning("ignoring invalid %s: %s", name, exc)
    return RepoConfig()


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def detect_commands(root: Path) -> tuple[str | None, str | None]:
    """Best-effort (setup, test) commands for common ecosystems."""
    setup: str | None
    if (root / "package.json").is_file():
        try:
            pkg = json.loads(_read(root / "package.json"))
        except json.JSONDecodeError:
            pkg = {}
        if (root / "pnpm-lock.yaml").exists():
            setup, runner = "pnpm install --frozen-lockfile", "pnpm"
        elif (root / "yarn.lock").exists():
            setup, runner = "yarn install --frozen-lockfile", "yarn"
        elif (root / "package-lock.json").exists():
            setup, runner = "npm ci --no-audit --no-fund", "npm"
        else:
            setup, runner = "npm install --no-audit --no-fund", "npm"
        script = (pkg.get("scripts") or {}).get("test", "")
        test: str | None = None
        if script and "no test specified" not in script:
            test = f"{runner} test" if runner != "npm" else "npm test --silent"
        return setup, test

    pyproject = root / "pyproject.toml"
    if pyproject.is_file() or (root / "setup.py").is_file() or (root / "requirements.txt").is_file():
        setup = None
        text = _read(pyproject)
        extras: dict[str, list[str]] = {}
        if text:
            try:
                extras = (tomllib.loads(text).get("project") or {}).get("optional-dependencies") or {}
            except tomllib.TOMLDecodeError:
                extras = {}
        for req in (
            "requirements-dev.txt",
            "requirements_dev.txt",
            "requirements-test.txt",
            "dev-requirements.txt",
        ):
            if (root / req).is_file():
                setup = f"python -m pip install -q -r {req}"
                break
        if setup is None:
            extra = next((e for e in ("dev", "test", "tests", "testing") if e in extras), None)
            if extra and (pyproject.is_file() or (root / "setup.py").is_file()):
                setup = f'python -m pip install -q -e ".[{extra}]"'
            elif (root / "requirements.txt").is_file():
                setup = "python -m pip install -q -r requirements.txt"
            elif pyproject.is_file() and "[build-system]" in text:
                setup = "python -m pip install -q -e ."
        has_tests = (root / "tests").is_dir() or (root / "test").is_dir() or any(root.glob("test_*.py"))
        uses_pytest = (
            "pytest" in text or has_tests or (root / "pytest.ini").exists() or (root / "conftest.py").exists()
        )
        return setup, ("python -m pytest -q" if uses_pytest else None)

    if (root / "go.mod").is_file():
        return "go mod download", "go test ./..."
    if (root / "Cargo.toml").is_file():
        return None, "cargo test --quiet"
    if (root / "pom.xml").is_file():
        return None, "mvn -q -B test"
    if (root / "gradlew").is_file():
        return None, "./gradlew test --console=plain"
    if (root / "Gemfile").is_file():
        return "bundle install --quiet", "bundle exec rspec" if (
            root / "spec"
        ).is_dir() else "bundle exec rake test"
    makefile = _read(root / "Makefile")
    if re.search(r"^test\s*:", makefile, re.M):
        return None, "make test"
    return None, None


def resolve_commands(root: Path, cfg: RepoConfig) -> tuple[str | None, str | None]:
    setup, test = detect_commands(root)
    return (cfg.setup or setup), (cfg.test or test)
