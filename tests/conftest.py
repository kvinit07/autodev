import os
import sys
from pathlib import Path

import pytest

from autodev.config import Settings
from autodev.repo.git import GitRepo

_SENSITIVE_PREFIXES = (
    "AUTODEV_",
    "GITHUB_",
    "GH_TOKEN",
    "OPENAI_",
    "AZURE_OPENAI_",
    "ANTHROPIC_",
    "GEMINI_",
    "GOOGLE_API",
    "GROQ_",
    "OPENROUTER_",
    "JIRA_",
)


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in list(os.environ):
        if key.startswith(_SENSITIVE_PREFIXES):
            monkeypatch.delenv(key, raising=False)
    # sandboxed commands must find the interpreter running the tests as `python`
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.chdir(tmp_path)


def make_repo(root: Path, files: dict[str, str]) -> Path:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    GitRepo.init(root)
    return root


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        provider="custom",
        base_url="http://llm.invalid/v1",
        model="test-model",
        api_key="test-key-123",
        data_dir=tmp_path / ".autodev",
        max_context_tokens=60_000,
        command_timeout_s=120,
        allow_web=False,
    )
