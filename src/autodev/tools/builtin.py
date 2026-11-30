"""The agent's built-in tools: navigation, retrieval, safe editing, sandboxed execution, tests, web, finish."""

from __future__ import annotations

import difflib
import fnmatch
import json
import os
import re
import subprocess
import tomllib
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from autodev.agent.verify import TestReport, run_tests
from autodev.repo.git import GitRepo
from autodev.repo.index import RepoIndex
from autodev.sandbox.base import Sandbox
from autodev.security import CommandPolicy, PathGuard
from autodev.tools.registry import ToolError, ToolRegistry
from autodev.tools.web import fetch_text


@dataclass
class ToolContext:
    root: Path
    git: GitRepo
    base_sha: str
    index: RepoIndex
    sandbox: Sandbox
    guard: PathGuard
    policy: CommandPolicy
    test_command: str | None
    command_timeout: float = 900
    output_limit: int = 12_000
    allow_web: bool = True
    baseline: TestReport | None = None
    changed: set[str] = field(default_factory=set)
    commands: list[str] = field(default_factory=list)
    finished: bool = False
    finish_summary: str = ""
    last_tests: TestReport | None = None
    edits_since_tests: int = 0

    def touched(self, rel: str) -> None:
        self.changed.add(rel)
        self.index.refresh([rel])
        self.edits_since_tests += 1

    def sync_from_git(self) -> None:
        """Pick up files changed by shell commands (formatters, generators, ...)."""
        out = self.git.git("status", "--porcelain", "--untracked-files=all", check=False)
        paths = set()
        for line in out.splitlines():
            if len(line) > 3:
                path = line[3:].split(" -> ")[-1].strip().strip('"')
                paths.add(path)
        fresh = paths - self.changed
        if fresh:
            self.changed |= fresh
            self.index.refresh(fresh)


def syntax_error(path: str, text: str) -> str | None:
    """Return a human-readable syntax error for languages we can check in-process, else None."""
    ext = os.path.splitext(path)[1].lower()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if ext in {".py", ".pyi"}:
                compile(text, path, "exec", dont_inherit=True)
            elif ext == ".json":
                json.loads(text)
            elif ext in {".yml", ".yaml"}:
                list(yaml.safe_load_all(text))
            elif ext == ".toml":
                tomllib.loads(text)
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg} (line {exc.lineno}): {(exc.text or '').strip()}"
    except json.JSONDecodeError as exc:
        return f"JSON error: {exc.msg} (line {exc.lineno}, column {exc.colno})"
    except yaml.YAMLError as exc:
        return f"YAML error: {exc}"
    except (tomllib.TOMLDecodeError, ValueError) as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _numbered(lines: list[str], start: int, end: int) -> str:
    out = []
    for no in range(start, end + 1):
        line = lines[no - 1]
        if len(line) > 300:
            line = line[:300] + " …[line truncated]"
        out.append(f"{no:>5}| {line}")
    return "\n".join(out)


def _indent_of(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _fuzzy_replace(text: str, old: str, new: str) -> str | None:
    """Unique whitespace-insensitive match of ``old`` (per line); re-indents ``new`` to the matched block."""
    old_lines = old.strip("\n").splitlines()
    if not old_lines or not any(line.strip() for line in old_lines):
        return None
    file_lines = text.splitlines(keepends=True)
    wanted = [line.strip() for line in old_lines]
    n = len(wanted)
    hits = [
        i
        for i in range(len(file_lines) - n + 1)
        if all(file_lines[i + j].strip() == wanted[j] for j in range(n))
    ]
    if len(hits) != 1:
        return None
    i = hits[0]
    first_old = next(line for line in old_lines if line.strip())
    first_file = next(file_lines[i + j] for j in range(n) if file_lines[i + j].strip())
    have, want = _indent_of(first_old), _indent_of(first_file)
    new_lines = new.strip("\n").splitlines()
    if want.startswith(have):
        extra = want[len(have) :]
        new_lines = [extra + line if line.strip() else line for line in new_lines]
    elif have.startswith(want):
        cut = len(have) - len(want)
        new_lines = [line[cut:] if line[:cut].strip() == "" else line.lstrip() for line in new_lines]
    region = "".join(file_lines[i : i + n])
    replacement = "\n".join(new_lines)
    if region.endswith("\n") and new_lines:
        replacement += "\n"
    start = sum(len(line) for line in file_lines[:i])
    return text[:start] + replacement + text[start + len(region) :]


def _closest_hint(text: str, old: str) -> str:
    first = next((line.strip() for line in old.splitlines() if line.strip()), "")
    lines = text.splitlines()
    if not first or not lines:
        return ""
    scores = [difflib.SequenceMatcher(None, line.strip(), first).ratio() for line in lines]
    best = max(range(len(lines)), key=scores.__getitem__)
    if scores[best] < 0.5:
        return ""
    lo, hi = max(1, best + 1 - 3), min(len(lines), best + 1 + 6)
    return f"\nClosest match near line {best + 1}:\n{_numbered(lines, lo, hi)}"


def _all_files(ctx: ToolContext) -> list[str]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=ctx.root, capture_output=True, timeout=60, check=True,
        ).stdout  # fmt: skip
        files = [p for p in out.decode("utf-8", "replace").split("\0") if p and (ctx.root / p).is_file()]
    except (subprocess.SubprocessError, OSError):
        files = list(ctx.index.files)
    return sorted(set(files))


def build_registry(ctx: ToolContext) -> ToolRegistry:
    reg = ToolRegistry(max_output_chars=ctx.output_limit)
    max_lines = max(60, min(500, ctx.output_limit // 45))

    @reg.tool(
        "list_files",
        "List repository files under a directory as a compact tree.",
        {
            "path": {"type": "string", "description": "Directory relative to the repo root (default '.')."},
            "max_depth": {"type": "integer", "description": "Directory depth to expand (default 3)."},
        },
    )
    def list_files(path: str = ".", max_depth: int = 3) -> str:
        base = ctx.guard.resolve(path)
        rel = ctx.guard.relative(base)
        prefix = "" if rel == "." else rel.rstrip("/") + "/"
        matched = [f for f in _all_files(ctx) if f.startswith(prefix)]
        if not matched:
            raise ToolError(f"no files under '{path}'")
        shown: list[str] = []
        collapsed: Counter[str] = Counter()
        for f in matched:
            parts = f[len(prefix) :].split("/")
            if len(parts) <= max(1, max_depth):
                shown.append(f[len(prefix) :])
            else:
                collapsed["/".join(parts[:max_depth]) + "/"] += 1
        entries = sorted(shown + [f"{d} ({n} files)" for d, n in collapsed.items()])
        more = f"\n... {len(entries) - 400} more entries" if len(entries) > 400 else ""
        return f"{len(matched)} files under {prefix or './'}\n" + "\n".join(entries[:400]) + more

    @reg.tool(
        "read_file",
        f"Read a file with line numbers (up to {max_lines} lines per call). Line-number prefixes are NOT part of the file.",
        {
            "path": {"type": "string", "description": "File path relative to the repo root."},
            "start_line": {"type": "integer", "description": "1-based first line (default 1)."},
            "end_line": {"type": "integer", "description": "1-based last line (inclusive)."},
        },
        ["path"],
    )
    def read_file(path: str, start_line: int = 1, end_line: int | None = None) -> str:
        full = ctx.guard.resolve(path)
        if not full.is_file():
            raise ToolError(f"file not found: {path}. Use list_files or search_code to locate files.")
        lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        if total == 0:
            return f"{path} is empty"
        start = min(max(1, start_line), total)
        end = min(
            total,
            end_line if end_line and end_line >= start else start + max_lines - 1,
            start + max_lines - 1,
        )
        footer = (
            f"\n... {total - end} more lines (call read_file with start_line={end + 1})"
            if end < total
            else ""
        )
        return f"{ctx.guard.relative(full)} (lines {start}-{end} of {total})\n{_numbered(lines, start, end)}{footer}"

    @reg.tool(
        "search_code",
        "Semantic-ish code search (BM25 over AST-aware chunks). Use natural language or identifiers.",
        {
            "query": {"type": "string", "description": "What you are looking for."},
            "max_results": {"type": "integer", "description": "Number of results (default 8)."},
        },
        ["query"],
    )
    def search_code(query: str, max_results: int = 8) -> str:
        hits = ctx.index.search(query, k=max(1, min(max_results, 20)))
        if not hits:
            return "No matches. Try different keywords or grep."
        blocks = []
        for chunk, score in hits:
            preview = chunk.text.splitlines()[:6]
            snippet = "\n".join(f"{chunk.start + i:>5}| {line[:160]}" for i, line in enumerate(preview))
            label = f" ({chunk.symbol})" if chunk.symbol else ""
            blocks.append(f"{chunk.path}:{chunk.start}-{chunk.end}{label}  score={score:.1f}\n{snippet}")
        return "\n\n".join(blocks)

    @reg.tool(
        "grep",
        "Regex search across repository files. Returns path:line: text.",
        {
            "pattern": {
                "type": "string",
                "description": "Python regular expression (falls back to literal).",
            },
            "glob": {"type": "string", "description": "Optional file glob filter, e.g. '*.py' or 'src/**'."},
            "ignore_case": {"type": "boolean", "description": "Case-insensitive match (default false)."},
            "max_results": {"type": "integer", "description": "Maximum matching lines (default 60)."},
        },
        ["pattern"],
    )
    def grep(pattern: str, glob: str | None = None, ignore_case: bool = False, max_results: int = 60) -> str:
        flags = re.IGNORECASE if ignore_case else 0
        try:
            regex = re.compile(pattern, flags)
        except re.error:
            regex = re.compile(re.escape(pattern), flags)
        results: list[str] = []
        limit = max(1, min(max_results, 300))
        for rel in _all_files(ctx):
            if glob and not (fnmatch.fnmatch(rel, glob) or fnmatch.fnmatch(rel.rsplit("/", 1)[-1], glob)):
                continue
            full = ctx.root / rel
            try:
                if full.stat().st_size > 1_000_000:
                    continue
                data = full.read_bytes()
            except OSError:
                continue
            if b"\0" in data[:4096]:
                continue
            for no, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
                if regex.search(line):
                    results.append(f"{rel}:{no}: {line.strip()[:200]}")
                    if len(results) >= limit:
                        return "\n".join(results) + f"\n... (stopped at {limit} matches)"
        return "\n".join(results) if results else "No matches."

    @reg.tool(
        "find_symbol",
        "Find where a class/function/method is defined (AST index) and which files reference it.",
        {"name": {"type": "string", "description": "Symbol name, optionally qualified like 'Class.method'."}},
        ["name"],
    )
    def find_symbol(name: str) -> str:
        found = ctx.index.find_symbol(name.strip())
        if not found:
            return f"No definition of '{name}' found. Try grep or search_code."
        lines = [
            f"{s.kind} {s.qualname} — {s.path}:{s.line}-{s.end_line}\n    {s.signature}" for s in found[:20]
        ]
        refs = ctx.index.references(found[0].name)
        if refs:
            lines.append("Referenced in: " + ", ".join(f"{p} ({n})" for p, n in refs))
        return "\n".join(lines)

    @reg.tool(
        "edit_file",
        "Replace an exact snippet in a file. old_str must match the file content exactly (copy it from read_file "
        "without line-number prefixes) and be unique unless replace_all is true. Include 2-3 lines of context.",
        {
            "path": {"type": "string"},
            "old_str": {"type": "string", "description": "Exact existing text to replace."},
            "new_str": {"type": "string", "description": "Replacement text."},
            "replace_all": {"type": "boolean", "description": "Replace every occurrence (default false)."},
        },
        ["path", "old_str", "new_str"],
        mutating=True,
    )
    def edit_file(path: str, old_str: str, new_str: str, replace_all: bool = False) -> str:
        full = ctx.guard.resolve(path, write=True)
        if not full.is_file():
            raise ToolError(f"file not found: {path} (use write_file to create new files)")
        if old_str == "":
            raise ToolError("old_str must not be empty; use write_file to create or overwrite a file")
        if old_str == new_str:
            raise ToolError("old_str and new_str are identical")
        text = full.read_text(encoding="utf-8", errors="replace")
        crlf = "\r\n" in text
        if crlf:
            old_str = old_str.replace("\r\n", "\n").replace("\n", "\r\n")
            new_str = new_str.replace("\r\n", "\n").replace("\n", "\r\n")
        count = text.count(old_str)
        note = ""
        if count == 0:
            updated = _fuzzy_replace(text, old_str, new_str)
            if updated is None:
                raise ToolError(
                    f"old_str was not found in {path}.{_closest_hint(text, old_str)}\nRe-read the file and copy the text exactly."
                )
            note = " (matched ignoring whitespace differences)"
        elif count > 1 and not replace_all:
            positions: list[str] = []
            idx = text.find(old_str)
            while idx != -1 and len(positions) < 10:
                positions.append(str(text.count("\n", 0, idx) + 1))
                idx = text.find(old_str, idx + 1)
            raise ToolError(
                f"old_str matches {count} locations (lines {', '.join(positions)}). Add surrounding context to make it "
                "unique, or set replace_all=true."
            )
        else:
            updated = text.replace(old_str, new_str) if replace_all else text.replace(old_str, new_str, 1)
        err = syntax_error(path, updated)
        if err and syntax_error(path, text) is None:
            raise ToolError(
                f"edit rejected — it would introduce a syntax error; the file was NOT modified.\n{err}"
            )
        full.write_text(updated, encoding="utf-8")
        rel = ctx.guard.relative(full)
        ctx.touched(rel)
        lines = updated.splitlines()
        anchor = updated.find(new_str) if new_str else -1
        line_no = updated.count("\n", 0, anchor) + 1 if anchor >= 0 else 1
        span = max(1, new_str.count("\n") + 1)
        lo, hi = max(1, line_no - 3), min(len(lines), line_no + span + 2)
        snippet = _numbered(lines, lo, hi) if lines else "(file is now empty)"
        return f"Edited {rel}{note}. Updated region:\n{snippet}"

    @reg.tool(
        "write_file",
        "Create a new file (or fully overwrite a small file) with the given content.",
        {"path": {"type": "string"}, "content": {"type": "string", "description": "Complete file content."}},
        ["path", "content"],
        mutating=True,
    )
    def write_file(path: str, content: str) -> str:
        full = ctx.guard.resolve(path, write=True)
        if full.is_dir():
            raise ToolError(f"{path} is a directory")
        existed = full.is_file()
        previous = full.read_text(encoding="utf-8", errors="replace") if existed else None
        err = syntax_error(path, content)
        if err and (previous is None or syntax_error(path, previous) is None):
            raise ToolError(f"write rejected — content has a syntax error; nothing was written.\n{err}")
        full.parent.mkdir(parents=True, exist_ok=True)
        if content and not content.endswith("\n"):
            content += "\n"
        full.write_text(content, encoding="utf-8")
        rel = ctx.guard.relative(full)
        ctx.touched(rel)
        return f"{'Overwrote' if existed else 'Created'} {rel} ({content.count(chr(10))} lines)."

    @reg.tool(
        "delete_file",
        "Delete a file from the repository.",
        {"path": {"type": "string"}},
        ["path"],
        mutating=True,
    )
    def delete_file(path: str) -> str:
        full = ctx.guard.resolve(path, write=True)
        if not full.is_file():
            raise ToolError(f"file not found: {path}")
        full.unlink()
        rel = ctx.guard.relative(full)
        ctx.touched(rel)
        return f"Deleted {rel}."

    @reg.tool(
        "run_command",
        "Run a shell command in the sandboxed repository checkout (no secrets; avoid interactive commands). "
        "Use it to run focused tests, linters, type checkers or scripts.",
        {
            "command": {"type": "string"},
            "timeout": {"type": "integer", "description": "Seconds (default: sandbox default)."},
        },
        ["command"],
    )
    def run_command(command: str, timeout: int | None = None) -> str:
        ctx.policy.check(command)
        ctx.commands.append(command)
        limit = min(float(timeout), ctx.command_timeout) if timeout else ctx.command_timeout
        result = ctx.sandbox.run(command, timeout=limit)
        ctx.sync_from_git()
        return result.render(ctx.output_limit)

    @reg.tool(
        "run_tests",
        "Run the project's test suite (or a narrower test command) and get a parsed pass/fail report that "
        "distinguishes new failures from pre-existing ones.",
        {
            "command": {
                "type": "string",
                "description": "Optional override, e.g. 'python -m pytest -q tests/test_x.py'.",
            }
        },
    )
    def run_tests_tool(command: str | None = None) -> str:
        cmd = command or ctx.test_command
        if not cmd:
            raise ToolError("no test command is configured for this repository; pass `command` explicitly")
        ctx.policy.check(cmd)
        report = run_tests(ctx.sandbox, cmd, timeout=ctx.command_timeout, baseline=ctx.baseline)
        ctx.sync_from_git()
        if command is None or command == ctx.test_command:
            ctx.last_tests = report
            ctx.edits_since_tests = 0
        return report.render(max(1_000, ctx.output_limit - 500))

    @reg.tool("git_diff", "Show the cumulative diff of your changes so far (against the starting commit).")
    def git_diff() -> str:
        diff = ctx.git.diff(ctx.base_sha)
        return diff or "No changes yet."

    if ctx.allow_web:

        @reg.tool(
            "fetch_url",
            "Fetch a public web page (docs, changelogs, API references) as plain text.",
            {
                "url": {"type": "string"},
                "render_js": {"type": "boolean", "description": "Render with a headless browser."},
            },
            ["url"],
        )
        def fetch_url(url: str, render_js: bool = False) -> str:
            return fetch_text(url, max_chars=ctx.output_limit, render_js=render_js)

    @reg.tool(
        "finish",
        "Call when the ticket is fully implemented and verified (or you are blocked). Summarise what changed and why.",
        {
            "summary": {
                "type": "string",
                "description": "Concise summary of the changes for the pull request.",
            }
        },
        ["summary"],
    )
    def finish(summary: str) -> str:
        ctx.finished = True
        ctx.finish_summary = summary.strip()
        return "Acknowledged. autodev will now verify and review your changes."

    return reg
