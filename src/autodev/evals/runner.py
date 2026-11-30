"""Benchmark runner. Each task is a tiny repo + ticket; success is judged by *hidden* tests the agent never sees.

Metrics: resolve rate, tokens, cost, wall-clock, steps — tracked per prompt/model change to catch regressions.
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from autodev.config import Settings
from autodev.llm.base import LLM
from autodev.models import Ticket
from autodev.pipeline import Pipeline
from autodev.repo.git import GitRepo
from autodev.sandbox.base import ExecResult
from autodev.sandbox.local import LocalSandbox

log = logging.getLogger(__name__)


@dataclass
class EvalTask:
    id: str
    title: str
    body: str
    files: dict[str, str]
    hidden_tests: dict[str, str]
    solution: dict[str, str] = field(default_factory=dict)
    test_command: str = "python -m pytest -q"

    @classmethod
    def from_dict(cls, data: dict[str, Any], default_id: str = "task") -> EvalTask:
        return cls(
            id=str(data.get("id") or default_id),
            title=str(data["title"]),
            body=str(data.get("body") or ""),
            files={str(k): str(v) for k, v in (data.get("files") or {}).items()},
            hidden_tests={str(k): str(v) for k, v in (data.get("hidden_tests") or {}).items()},
            solution={str(k): str(v) for k, v in (data.get("solution") or {}).items()},
            test_command=str(data.get("test_command") or "python -m pytest -q"),
        )

    @classmethod
    def load(cls, path: Path) -> EvalTask:
        return cls.from_dict(yaml.safe_load(path.read_text(encoding="utf-8")), path.stem)


@dataclass
class EvalResult:
    task_id: str
    resolved: bool
    status: str
    steps: int = 0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    duration_s: float = 0.0
    error: str | None = None


def builtin_tasks() -> list[EvalTask]:
    root = resources.files("autodev.evals") / "tasks"
    tasks = []
    for entry in sorted(root.iterdir(), key=lambda e: e.name):
        if entry.name.endswith((".yml", ".yaml")):
            tasks.append(
                EvalTask.from_dict(
                    yaml.safe_load(entry.read_text(encoding="utf-8")), entry.name.rsplit(".", 1)[0]
                )
            )
    return tasks


def load_tasks(directory: Path) -> list[EvalTask]:
    return [EvalTask.load(p) for p in sorted(directory.glob("*.y*ml"))]


def write_files(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = (root / rel).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError(f"task file escapes the repo: {rel}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def materialize(task: EvalTask, dest: Path) -> GitRepo:
    write_files(dest, task.files)
    return GitRepo.init(dest, message=f"eval task {task.id}")


def grade(task: EvalTask, repo_path: Path, timeout: float = 300) -> ExecResult:
    write_files(repo_path, task.hidden_tests)
    return LocalSandbox(repo_path, default_timeout=timeout).run(task.test_command)


def run_suite(
    settings: Settings,
    tasks: list[EvalTask],
    llm_factory: Callable[[], LLM],
    *,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    results: list[EvalResult] = []
    for task in tasks:
        tmp = Path(tempfile.mkdtemp(prefix=f"autodev-eval-{task.id}-"))
        started = time.monotonic()
        try:
            repo_path = tmp / task.id
            materialize(task, repo_path)
            task_settings = settings.model_copy(
                update={"data_dir": (out_dir or tmp) / ".autodev", "ask_clarifications": False}
            )
            pipeline = Pipeline(settings=task_settings, llm=llm_factory(), repo_name=f"eval/{task.id}")
            report = pipeline.run(Ticket(key=task.id.upper(), title=task.title, body=task.body), repo_path)
            graded = grade(task, repo_path)
            m = report.metrics
            results.append(
                EvalResult(
                    task.id, graded.ok, report.status.value, m.steps, m.llm_calls, m.prompt_tokens,
                    m.completion_tokens, m.cost_usd, round(time.monotonic() - started, 2), report.error,
                )
            )  # fmt: skip
            log.info(
                "eval %s: %s (%s)", task.id, "RESOLVED" if graded.ok else "unresolved", report.status.value
            )
        except Exception as exc:
            log.exception("eval task %s crashed", task.id)
            results.append(EvalResult(task.id, False, "error", error=str(exc)[:500]))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    summary = summarize(results)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "eval-report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (out_dir / "eval-report.md").write_text(to_markdown(summary), encoding="utf-8")
    return summary


def summarize(results: list[EvalResult]) -> dict[str, Any]:
    n = len(results) or 1
    resolved = sum(r.resolved for r in results)
    return {
        "tasks": len(results),
        "resolved": resolved,
        "resolve_rate": round(resolved / n, 3),
        "avg_tokens": round(sum(r.prompt_tokens + r.completion_tokens for r in results) / n),
        "total_cost_usd": round(sum(r.cost_usd for r in results), 4),
        "avg_duration_s": round(sum(r.duration_s for r in results) / n, 1),
        "avg_steps": round(sum(r.steps for r in results) / n, 1),
        "results": [asdict(r) for r in results],
    }


def to_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# autodev eval — {summary['resolved']}/{summary['tasks']} resolved ({summary['resolve_rate']:.0%})",
        "",
        f"avg tokens {summary['avg_tokens']:,} · avg steps {summary['avg_steps']} · "
        f"avg duration {summary['avg_duration_s']}s · total cost ${summary['total_cost_usd']}",
        "",
        "| task | resolved | status | steps | tokens | duration |",
        "|---|---|---|---|---|---|",
    ]
    for r in summary["results"]:
        lines.append(
            f"| {r['task_id']} | {'✅' if r['resolved'] else '❌'} | {r['status']} | {r['steps']} | "
            f"{r['prompt_tokens'] + r['completion_tokens']:,} | {r['duration_s']}s |"
        )
    return "\n".join(lines) + "\n"
