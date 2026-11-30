"""Security primitives: secret redaction & scanning, path confinement, command policy, env scrubbing, SSRF guard."""

from __future__ import annotations

import fnmatch
import ipaddress
import os
import re
import socket
from collections.abc import Iterable, Mapping
from pathlib import Path
from urllib.parse import urlparse


class SecurityError(Exception):
    """An action was blocked by a security policy."""


# --------------------------------------------------------------------------------------------------
# Secrets
# --------------------------------------------------------------------------------------------------
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,255}|github_pat_[A-Za-z0-9_]{40,255})\b")),
    ("Anthropic API key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}")),
    ("OpenAI API key", re.compile(r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{32,}")),
    ("AWS access key id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("Slack token", re.compile(r"\bxox[abposr]-[A-Za-z0-9\-]{10,}")),
    ("Groq API key", re.compile(r"\bgsk_[A-Za-z0-9]{40,}\b")),
    ("Atlassian API token", re.compile(r"\bATATT3[A-Za-z0-9_\-=]{50,}")),
    ("Private key", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----")),
]

_known_secrets: set[str] = set()


def register_secrets(*values: str | None) -> None:
    """Remember secret values so they are redacted from logs, traces, tool output and PR text."""
    for value in values:
        if value and len(value) >= 8:
            _known_secrets.add(value)


def redact(text: str) -> str:
    if not text:
        return text
    for secret in sorted(_known_secrets, key=len, reverse=True):
        if secret in text:
            text = text.replace(secret, "***")
    for _, pattern in SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text


def scan_for_secrets(diff: str) -> list[str]:
    """Find credentials in the *added* lines of a unified diff."""
    findings: list[str] = []
    for lineno, line in enumerate(diff.splitlines(), 1):
        if not line.startswith("+") or line.startswith("+++"):
            continue
        added = line[1:]
        findings.extend(
            f"{kind} (diff line {lineno})" for kind, pattern in SECRET_PATTERNS if pattern.search(added)
        )
        if any(secret in added for secret in _known_secrets):
            findings.append(f"configured secret value (diff line {lineno})")
    return findings


# --------------------------------------------------------------------------------------------------
# Filesystem confinement
# --------------------------------------------------------------------------------------------------
DEFAULT_PROTECTED = (".git", ".git/**", ".github/workflows/**", ".autodev/**")


class PathGuard:
    """Confines agent file access to the repository and blocks writes to protected paths."""

    def __init__(self, root: Path, protected: Iterable[str] = ()) -> None:
        self.root = Path(root).resolve()
        self.protected = tuple(dict.fromkeys([*DEFAULT_PROTECTED, *protected]))

    def resolve(self, path: str | os.PathLike[str], *, write: bool = False) -> Path:
        raw = str(path).strip()
        if not raw:
            raise SecurityError("empty path")
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = candidate.resolve()
        if resolved != self.root and not resolved.is_relative_to(self.root):
            raise SecurityError(f"path escapes the repository: {raw}")
        rel = self.relative(resolved)
        if rel == ".git" or rel.startswith(".git/"):
            raise SecurityError("access to .git is not allowed")
        if write and self.is_protected(rel):
            raise SecurityError(f"{rel} is a protected path and cannot be modified")
        return resolved

    def relative(self, resolved: Path) -> str:
        return "." if resolved == self.root else resolved.relative_to(self.root).as_posix()

    def is_protected(self, rel: str) -> bool:
        return any(fnmatch.fnmatchcase(rel, pattern) for pattern in self.protected)


# --------------------------------------------------------------------------------------------------
# Command policy (defence in depth - the real boundary is the sandbox)
# --------------------------------------------------------------------------------------------------
_DENY_RULES: list[tuple[str, str]] = [
    (r"\bgit\s+(?:-c\s+\S+\s+)*push\b", "autodev pushes branches itself; do not run git push"),
    (
        r"\bgit\s+(?:-c\s+\S+\s+)*(?:remote\s+(?:add|set-url)|credential|config\s+--global)\b",
        "changing git remotes or credentials is not allowed",
    ),
    (r"\.git/(?:config|credentials)|\.git-credentials", "reading git credentials is not allowed"),
    (r"\bsudo\b|\bsu\s+-", "privilege escalation is not allowed"),
    (
        r"\brm\s+(?:-\w+\s+)*-\w*[rR]\w*\s+(?:-\w+\s+)*(?:/|~|\$HOME)/?(?:\s|$|\*)",
        "refusing to delete the filesystem root or home directory",
    ),
    (
        r"\b(?:curl|wget)\b[^|;&]*\|\s*(?:sudo\s+)?(?:ba|z|da)?sh\b",
        "piping downloaded scripts into a shell is not allowed",
    ),
    (
        r"\b(?:shutdown|reboot|halt|poweroff|mkfs(?:\.\w+)?|fdisk)\b",
        "system administration commands are not allowed",
    ),
    (r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:", "fork bombs are not allowed"),
    (r"\bdd\s+[^|;&]*\bof=/dev/", "writing to devices is not allowed"),
]


class CommandPolicy:
    def __init__(self, extra_deny: Iterable[tuple[str, str]] = ()) -> None:
        self.rules = [(re.compile(p), reason) for p, reason in [*_DENY_RULES, *extra_deny]]

    def check(self, command: str) -> None:
        if not command.strip():
            raise SecurityError("empty command")
        if len(command) > 10_000:
            raise SecurityError("command is too long")
        for pattern, reason in self.rules:
            if pattern.search(command):
                raise SecurityError(reason)


# --------------------------------------------------------------------------------------------------
# Environment scrubbing: commands run by the agent never see credentials
# --------------------------------------------------------------------------------------------------
_SENSITIVE_ENV = re.compile(
    r"TOKEN|SECRET|PASSW|API_?KEY|ACCESS_?KEY|PRIVATE|CREDENTIAL|AUTH|SESSION|COOKIE", re.I
)
_DROP_PREFIXES = ("AUTODEV_", "ACTIONS_", "INPUT_")
_SANDBOX_DEFAULTS = {
    "CI": "true",
    "GIT_TERMINAL_PROMPT": "0",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    "NO_COLOR": "1",
    "PY_COLORS": "0",
    "TERM": "dumb",
}


def scrub_env(env: Mapping[str, str] | None = None, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    source = os.environ if env is None else env
    clean = {
        k: v for k, v in source.items() if not k.startswith(_DROP_PREFIXES) and not _SENSITIVE_ENV.search(k)
    }
    clean.update(_SANDBOX_DEFAULTS)
    clean.update(extra or {})
    return clean


# --------------------------------------------------------------------------------------------------
# SSRF guard for the web tool
# --------------------------------------------------------------------------------------------------
def assert_public_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise SecurityError("only http(s) URLs are allowed")
    host = parsed.hostname
    if not host:
        raise SecurityError("URL has no host")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise SecurityError(f"cannot resolve host {host}: {exc}") from exc
    for info in infos:
        ip: ipaddress.IPv4Address | ipaddress.IPv6Address = ipaddress.ip_address(
            str(info[4][0]).split("%")[0]
        )
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            raise SecurityError(f"refusing to fetch non-public address {ip} ({host})")
