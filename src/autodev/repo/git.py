"""Thin, credential-safe wrapper around the git CLI."""

from __future__ import annotations

import base64
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import urlparse

from autodev.security import redact, register_secrets

# Never committed by the agent, even if the target repo lacks a .gitignore for them.
JUNK_PATTERNS = (
    "__pycache__/",
    "*.py[cod]",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    ".autodev/",
    "*.egg-info/",
    ".coverage",
    "htmlcov/",
    ".tox/",
    ".venv/",
    "node_modules/",
    ".DS_Store",
)

_GITHUB_URL_RE = re.compile(r"github\.com[:/]+([^/\s]+)/([^/\s]+?)(?:\.git)?/?$")


class GitError(RuntimeError):
    pass


def parse_github_repo(url: str | None) -> str | None:
    """``https://github.com/o/r.git`` / ``git@github.com:o/r`` -> ``o/r``."""
    if not url:
        return None
    match = _GITHUB_URL_RE.search(url.strip())
    return f"{match.group(1)}/{match.group(2)}" if match else None


def auth_header_config(token: str, url: str = "https://github.com") -> list[str]:
    """Per-command git config that authenticates HTTPS without persisting the token to disk or URLs."""
    host = urlparse(url).hostname or "github.com"
    basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    register_secrets(token, basic)
    key = f"http.https://{host}/.extraheader"
    return [f"{key}=", f"{key}=AUTHORIZATION: basic {basic}"]


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update({"GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"})
    return env


class GitRepo:
    def __init__(self, path: Path) -> None:
        self.path = Path(path).resolve()

    def git(
        self,
        *args: str,
        check: bool = True,
        config: list[str] | tuple[str, ...] = (),
        timeout: float = 600,
        input_text: str | None = None,
    ) -> str:
        cmd = ["git"]
        for item in ("core.quotepath=false", *config):
            cmd += ["-c", item]
        cmd += list(args)
        try:
            proc = subprocess.run(
                cmd,
                cwd=self.path,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=_git_env(),
                input=input_text,
            )
        except subprocess.TimeoutExpired as exc:
            raise GitError(f"git {args[0]} timed out after {timeout:.0f}s") from exc
        if check and proc.returncode != 0:
            detail = redact((proc.stderr or proc.stdout).strip())[:1500]
            raise GitError(f"git {' '.join(args[:2])} failed ({proc.returncode}): {detail}")
        return proc.stdout

    def ok(self, *args: str) -> bool:
        try:
            self.git(*args)
            return True
        except GitError:
            return False

    # --- construction ------------------------------------------------------------------------
    @classmethod
    def clone(
        cls, url: str, dest: Path, *, token: str | None = None, ref: str | None = None, depth: int | None = 50
    ) -> GitRepo:
        dest.parent.mkdir(parents=True, exist_ok=True)
        args = ["clone", "--no-tags"]
        if depth:
            args += ["--depth", str(depth)]
        if ref:
            args += ["--branch", ref]
        args += [url, str(dest)]
        config = auth_header_config(token, url) if token and url.startswith("http") else []
        GitRepo(dest.parent).git(*args, config=config, timeout=1800)
        return cls(dest)

    @classmethod
    def init(cls, path: Path, *, message: str = "initial commit") -> GitRepo:
        path.mkdir(parents=True, exist_ok=True)
        repo = cls(path)
        repo.git("init", "-q", "-b", "main")
        repo.git("add", "-A")
        repo.git(
            "commit",
            "-q",
            "--no-verify",
            "--allow-empty",
            "-m",
            message,
            config=["user.name=autodev", "user.email=autodev@localhost", "commit.gpgsign=false"],
        )
        return repo

    # --- inspection --------------------------------------------------------------------------
    def is_repo(self) -> bool:
        return self.ok("rev-parse", "--git-dir")

    def head_sha(self) -> str:
        return self.git("rev-parse", "HEAD").strip()

    def current_branch(self) -> str:
        return self.git("rev-parse", "--abbrev-ref", "HEAD").strip()

    def remote_url(self, remote: str = "origin") -> str | None:
        return self.git("remote", "get-url", remote, check=False).strip() or None

    def is_dirty(self) -> bool:
        return bool(self.git("status", "--porcelain").strip())

    def has_persisted_credentials(self) -> bool:
        return bool(
            self.git("config", "--local", "--get-regexp", r"^http\..*\.extraheader$", check=False).strip()
        )

    # --- working tree ------------------------------------------------------------------------
    def ensure_excludes(self, patterns: tuple[str, ...] = JUNK_PATTERNS) -> None:
        git_dir = Path(self.git("rev-parse", "--git-dir").strip())
        if not git_dir.is_absolute():
            git_dir = self.path / git_dir
        exclude = git_dir / "info" / "exclude"
        exclude.parent.mkdir(parents=True, exist_ok=True)
        existing = exclude.read_text(encoding="utf-8") if exclude.exists() else ""
        present = set(existing.splitlines())
        missing = [p for p in patterns if p not in present]
        if missing:
            prefix = existing if existing.endswith("\n") or not existing else existing + "\n"
            exclude.write_text(prefix + "# added by autodev\n" + "\n".join(missing) + "\n", encoding="utf-8")

    def checkout_branch(self, name: str) -> None:
        self.git("checkout", "-q", "-B", name)

    def stage_all(self) -> None:
        self.git("add", "-A")

    def diff(self, base: str, *, stat: bool = False) -> str:
        self.stage_all()
        args = ["diff", "--cached", "--no-color", "--no-ext-diff"]
        if stat:
            args.append("--stat")
        args.append(base)
        return self.git(*args)

    def changed_files(self, base: str) -> list[str]:
        self.stage_all()
        return [
            line for line in self.git("diff", "--cached", "--name-only", base).splitlines() if line.strip()
        ]

    def changed_line_count(self, base: str) -> int:
        self.stage_all()
        total = 0
        for line in self.git("diff", "--cached", "--numstat", base).splitlines():
            added, deleted, *_ = [*line.split("\t"), "0", "0"][:3]
            total += int(added) if added.isdigit() else 0
            total += int(deleted) if deleted.isdigit() else 0
        return total

    def restore_paths(self, base: str, paths: list[str]) -> None:
        """Revert ``paths`` to their state at ``base`` (deleting files that did not exist)."""
        for rel in paths:
            if self.ok("cat-file", "-e", f"{base}:{rel}"):
                self.git("checkout", base, "--", rel)
            else:
                self.git("rm", "-q", "-r", "-f", "--cached", "--ignore-unmatch", "--", rel)
                (self.path / rel).unlink(missing_ok=True)

    def commit_all(self, message: str, *, author_name: str, author_email: str) -> str | None:
        self.stage_all()
        if not self.git("diff", "--cached", "--name-only").strip():
            return None
        self.git(
            "commit",
            "-q",
            "--no-verify",
            "-F",
            "-",
            config=[f"user.name={author_name}", f"user.email={author_email}", "commit.gpgsign=false"],
            input_text=message,
        )
        return self.head_sha()

    def push(
        self, branch: str, *, remote: str = "origin", token: str | None = None, force: bool = True
    ) -> None:
        url = self.remote_url(remote) or ""
        config: list[str] = []
        if token and url.startswith("http") and not self.has_persisted_credentials():
            config = auth_header_config(token, url)
        args = ["push", "-q"]
        if force:
            args.append("--force")
        args += [remote, f"HEAD:refs/heads/{branch}"]
        self.git(*args, config=config, timeout=900)
