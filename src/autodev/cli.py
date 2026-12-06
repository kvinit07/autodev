"""Command-line interface: ``autodev run | action | index | eval | swebench | serve | doctor | version``."""

from __future__ import annotations

import argparse
import json
import logging
import platform
import shutil
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from autodev import __version__
from autodev.config import PROVIDERS, ConfigError, Settings
from autodev.log import setup_logging
from autodev.security import register_secrets

log = logging.getLogger("autodev")


def _settings(args: argparse.Namespace) -> Settings:
    overrides: dict[str, Any] = {}
    for name in ("provider", "model", "sandbox", "max_steps", "base_url"):
        value = getattr(args, name, None)
        if value is not None:
            overrides[name] = value
    return Settings(**overrides)


def cmd_run(args: argparse.Namespace, settings: Settings) -> int:
    from autodev.factory import build_pipeline, resolve_ticket
    from autodev.pipeline import OK_STATUSES
    from autodev.repo.git import GitRepo, parse_github_repo

    repo_path = Path(args.repo).resolve()
    gh_repo = args.github_repo or parse_github_repo(GitRepo(repo_path).remote_url())
    ticket = resolve_ticket(
        settings, repo=gh_repo, issue=args.issue, jira=args.jira, task=args.task, task_file=args.task_file
    )
    pipeline = build_pipeline(settings, repo=gh_repo, publish=args.publish)
    report = pipeline.run(ticket, repo_path, run_id=args.run_id)
    print(json.dumps(report.model_dump(mode="json"), indent=2) if args.json else report.to_markdown())
    return 0 if report.status in OK_STATUSES else 1


def cmd_action(args: argparse.Namespace, settings: Settings) -> int:
    from autodev.integrations.action import run_action

    return run_action(settings)


def cmd_index(args: argparse.Namespace, settings: Settings) -> int:
    from autodev.repo.index import RepoIndex

    index = RepoIndex.build(Path(args.repo).resolve())
    print(f"# {len(index.files)} files · {index.symbol_count} symbols · {len(index.chunks)} chunks\n")
    if args.query:
        print("## Top matches")
        for chunk, score in index.search(args.query, k=args.k):
            print(f"{score:6.2f}  {chunk.path}:{chunk.start}-{chunk.end}  {chunk.symbol or ''}")
        print()
    print("## Repository map")
    print(index.repo_map(focus_text=args.query or "", max_chars=args.max_chars))
    return 0


def cmd_eval(args: argparse.Namespace, settings: Settings) -> int:
    from autodev.evals.runner import builtin_tasks, load_tasks, run_suite, to_markdown
    from autodev.llm import create_llm

    tasks = load_tasks(Path(args.tasks)) if args.tasks else builtin_tasks()
    if args.task:
        tasks = [t for t in tasks if t.id in set(args.task)]
    if not tasks:
        raise ConfigError("no eval tasks selected")
    summary = run_suite(settings, tasks, lambda: create_llm(settings), out_dir=Path(args.out))
    print(to_markdown(summary))
    return 0 if summary["resolved"] == summary["tasks"] or not args.strict else 1


def cmd_swebench(args: argparse.Namespace, settings: Settings) -> int:
    from autodev.evals.swebench import run_swebench
    from autodev.llm import create_llm

    count = run_swebench(
        settings,
        Path(args.instances),
        Path(args.out),
        lambda: create_llm(settings),
        workdir=Path(args.workdir),
        limit=args.limit,
        instance_ids=args.instance,
        include_tests=args.include_tests,
    )
    print(f"wrote {count} predictions to {args.out}")
    return 0


def cmd_serve(args: argparse.Namespace, settings: Settings) -> int:
    try:
        import uvicorn

        from autodev.server.app import create_app
    except ImportError as exc:
        raise ConfigError("the server extra is not installed: pip install 'autodev[server]'") from exc
    uvicorn.run(create_app(settings), host=args.host, port=args.port, proxy_headers=True, log_level="info")
    return 0


def cmd_doctor(args: argparse.Namespace, settings: Settings) -> int:
    ok = True

    def check(label: str, passed: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and passed
        print(f"{'✅' if passed else '❌'} {label}{f' — {detail}' if detail else ''}")

    def info(label: str, detail: str) -> None:
        print(f"ℹ️  {label} — {detail}")

    check("python", sys.version_info >= (3, 11), platform.python_version())
    check("git", shutil.which("git") is not None, shutil.which("git") or "not found")
    if settings.sandbox == "docker":
        check("docker", shutil.which("docker") is not None, "required by AUTODEV_SANDBOX=docker")
    else:
        info("sandbox", "local (use AUTODEV_SANDBOX=docker on shared hosts)")
    try:
        preset = settings.preset
        key = settings.llm_api_key()
        check(
            "LLM provider", True, f"{settings.provider} · {settings.llm_model()} · {settings.llm_base_url()}"
        )
        check(
            "LLM credentials",
            bool(key) or settings.uses_oauth() or settings.provider in {"ollama", "custom"},
            f"OAuth2 client credentials via {urlparse(str(settings.oauth_token_url)).netloc}"
            if settings.uses_oauth()
            else ", ".join(preset.key_envs) or "none needed",
        )
        info("context budget", f"{settings.context_budget():,} input tokens per request")
    except ConfigError as exc:
        check("LLM provider", False, str(exc))
    info(
        "GitHub token",
        "configured" if settings.github_token_value() else "missing (needed to read issues / open PRs)",
    )
    info("Jira", "configured" if settings.jira_base_url and settings.jira_token_value() else "not configured")
    if args.ping and ok:
        from autodev.llm import create_llm
        from autodev.llm.base import user

        try:
            response = create_llm(settings).chat([user("Reply with the single word: pong")], max_tokens=16)
            check(
                "LLM round-trip",
                True,
                f"{(response.message.content or '').strip()[:40]!r} in {response.latency_s:.1f}s",
            )
        except Exception as exc:
            check("LLM round-trip", False, str(exc)[:300])
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="autodev", description="Autonomous software engineer: tickets in, tested PRs out."
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    def llm_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--provider", choices=sorted(PROVIDERS), help="LLM provider (default: AUTODEV_PROVIDER)"
        )
        p.add_argument("--model", help="model name (default: provider default / AUTODEV_MODEL)")
        p.add_argument("--base-url", dest="base_url", help="override the provider base URL")

    run = sub.add_parser("run", help="implement a ticket in a local repository")
    run.add_argument("--repo", default=".", help="path to the git repository (default: .)")
    run.add_argument("--github-repo", help="owner/name (default: parsed from the origin remote)")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--issue", type=int, help="GitHub issue number")
    source.add_argument("--jira", help="Jira issue key, e.g. PROJ-123")
    source.add_argument("--task", help="free-form task description")
    source.add_argument("--task-file", help="markdown file with the task (first line = title)")
    run.add_argument("--publish", action="store_true", help="push the branch and open a pull request")
    run.add_argument("--run-id", help="explicit run id")
    run.add_argument("--max-steps", type=int, dest="max_steps")
    run.add_argument("--sandbox", choices=["local", "docker"])
    run.add_argument("--json", action="store_true", help="print the full JSON report")
    llm_flags(run)
    run.set_defaults(func=cmd_run)

    action = sub.add_parser("action", help="GitHub Actions entrypoint (reads GITHUB_EVENT_PATH)")
    action.set_defaults(func=cmd_action)

    index = sub.add_parser("index", help="inspect retrieval: repo map and search results")
    index.add_argument("--repo", default=".")
    index.add_argument("--query", default="")
    index.add_argument("-k", type=int, default=10)
    index.add_argument("--max-chars", type=int, default=6000)
    index.set_defaults(func=cmd_index)

    ev = sub.add_parser("eval", help="run the benchmark suite (hidden-test graded)")
    ev.add_argument("--tasks", help="directory of task YAML files (default: built-in suite)")
    ev.add_argument("--task", action="append", help="only run this task id (repeatable)")
    ev.add_argument("--out", default="eval-results", help="output directory for reports")
    ev.add_argument("--strict", action="store_true", help="exit 1 unless every task is resolved")
    llm_flags(ev)
    ev.set_defaults(func=cmd_eval)

    swe = sub.add_parser("swebench", help="generate SWE-bench predictions JSONL")
    swe.add_argument("--instances", required=True, help="SWE-bench instances JSONL")
    swe.add_argument("--out", default="predictions.jsonl")
    swe.add_argument("--workdir", default=".swebench")
    swe.add_argument("--limit", type=int)
    swe.add_argument("--instance", action="append", help="only this instance id (repeatable)")
    swe.add_argument("--include-tests", action="store_true", help="keep test-file changes in the patch")
    llm_flags(swe)
    swe.set_defaults(func=cmd_swebench)

    serve = sub.add_parser("serve", help="run the control plane (webhooks, API, dashboard)")
    serve.add_argument("--host", default="0.0.0.0")  # noqa: S104 - containerised service
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=cmd_serve)

    doctor = sub.add_parser("doctor", help="check configuration and connectivity")
    doctor.add_argument("--ping", action="store_true", help="send a tiny request to the LLM")
    llm_flags(doctor)
    doctor.set_defaults(func=cmd_doctor)

    version = sub.add_parser("version", help="print the version")
    version.set_defaults(func=lambda a, s: print(__version__) or 0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = _settings(args)
        setup_logging("DEBUG" if args.verbose else settings.log_level, settings.log_json)
        register_secrets(*settings.secret_values())
        result: int = args.func(args, settings)
        return result
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
