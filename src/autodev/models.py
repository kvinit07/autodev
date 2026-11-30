"""Domain models shared by the pipeline, integrations and control plane."""

from __future__ import annotations

import time
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from autodev.utils import slugify, truncate_middle


class Ticket(BaseModel):
    key: str
    title: str
    body: str = ""
    source: str = "local"  # github | jira | local
    url: str | None = None
    labels: list[str] = Field(default_factory=list)
    comments: list[str] = Field(default_factory=list)
    number: int | None = None  # GitHub issue number
    repo: str | None = None  # owner/name

    def as_prompt(self, max_chars: int = 8_000) -> str:
        parts = [f"# {self.key}: {self.title}", "", self.body.strip() or "(no description provided)"]
        if self.labels:
            parts.append(f"\nLabels: {', '.join(self.labels)}")
        if self.comments:
            parts.append("\n## Discussion")
            parts.extend(f"- {c.strip()[:1500]}" for c in self.comments[-8:])
        return truncate_middle("\n".join(parts), max_chars, head_ratio=0.7)

    def branch_slug(self) -> str:
        return slugify(f"{self.key}-{self.title}", 50)


class RunStatus(StrEnum):
    queued = "queued"
    dispatched = "dispatched"
    running = "running"
    succeeded = "succeeded"  # PR opened, verification passed
    partial = "partial"  # PR opened as draft, verification failing / budget exhausted
    no_changes = "no_changes"
    needs_info = "needs_info"  # ticket too ambiguous; questions posted
    failed = "failed"


class RunMetrics(BaseModel):
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    tool_calls: int = 0
    steps: int = 0
    fix_iterations: int = 0
    review_rounds: int = 0
    duration_s: float = 0.0


class RunReport(BaseModel):
    run_id: str
    ticket_key: str
    ticket_title: str = ""
    repo: str = ""
    status: RunStatus = RunStatus.running
    branch: str | None = None
    base_sha: str | None = None
    commit_sha: str | None = None
    pr_url: str | None = None
    summary: str = ""
    plan: dict[str, Any] | None = None
    tests: dict[str, Any] | None = None
    baseline: dict[str, Any] | None = None
    review: dict[str, Any] | None = None
    questions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    changed_files: list[str] = Field(default_factory=list)
    diff_stat: str = ""
    error: str | None = None
    model: str = ""
    metrics: RunMetrics = Field(default_factory=RunMetrics)
    started_at: float = Field(default_factory=time.time)
    finished_at: float | None = None

    def to_markdown(self) -> str:
        icon = {
            RunStatus.succeeded: "✅",
            RunStatus.partial: "🟡",
            RunStatus.no_changes: "⚪",
            RunStatus.needs_info: "❓",
            RunStatus.failed: "❌",
        }.get(self.status, "⏳")
        m = self.metrics
        lines = [
            f"## {icon} autodev run `{self.run_id}` — {self.status.value}",
            "",
            f"**Ticket:** {self.ticket_key} — {self.ticket_title}",
        ]
        if self.pr_url:
            lines.append(f"**Pull request:** {self.pr_url}")
        if self.summary:
            lines += ["", "### Summary", self.summary]
        if self.questions:
            lines += ["", "### Questions", *[f"- {q}" for q in self.questions]]
        if self.tests:
            lines += ["", "### Verification", f"`{self.tests.get('command')}` → {self.tests.get('summary')}"]
        if self.changed_files:
            lines += ["", "### Changed files", *[f"- `{f}`" for f in self.changed_files[:50]]]
        if self.warnings:
            lines += ["", "### Warnings", *[f"- {w}" for w in self.warnings]]
        if self.error:
            lines += ["", "### Error", f"```\n{self.error[:2000]}\n```"]
        lines += [
            "",
            "### Metrics",
            "| model | LLM calls | tool calls | prompt tok | completion tok | cost | fix iters | duration |",
            "|---|---|---|---|---|---|---|---|",
            f"| {self.model} | {m.llm_calls} | {m.tool_calls} | {m.prompt_tokens:,} | {m.completion_tokens:,} | "
            f"${m.cost_usd:.4f} | {m.fix_iterations} | {m.duration_s:.0f}s |",
        ]
        return "\n".join(lines)
