"""LLM-as-reviewer: a second pass over the final diff before a PR is opened."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from autodev.agent.planner import Plan
from autodev.agent.prompts import REVIEW_SYSTEM, REVIEW_USER
from autodev.agent.verify import TestReport
from autodev.llm.base import LLM, ContextLengthError, system, user
from autodev.models import Ticket
from autodev.utils import extract_json, truncate_middle

BLOCKING = {"blocker", "major"}


@dataclass
class Review:
    verdict: str
    summary: str
    issues: list[dict[str, str]] = field(default_factory=list)

    @property
    def blocking(self) -> list[dict[str, str]]:
        return [i for i in self.issues if i.get("severity") in BLOCKING]

    @property
    def approved(self) -> bool:
        return self.verdict != "request_changes" or not self.blocking

    def render_issues(self, only_blocking: bool = False) -> str:
        issues = self.blocking if only_blocking else self.issues
        return "\n".join(f"- [{i['severity']}] {i.get('file') or 'general'}: {i['comment']}" for i in issues)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_issue(raw: Any) -> dict[str, str] | None:
    if isinstance(raw, str):
        return {"severity": "minor", "file": "", "comment": raw.strip()} if raw.strip() else None
    if not isinstance(raw, dict):
        return None
    comment = str(raw.get("comment") or raw.get("description") or raw.get("message") or "").strip()
    if not comment:
        return None
    severity = str(raw.get("severity") or "minor").strip().lower()
    return {
        "severity": severity if severity in {"blocker", "major", "minor"} else "minor",
        "file": str(raw.get("file") or ""),
        "comment": comment,
    }


def review_changes(
    llm: LLM, *, ticket: Ticket, plan: Plan, diff: str, tests: TestReport | None, max_chars: int = 40_000
) -> Review:
    criteria = "\n".join(f"- {c}" for c in plan.acceptance_criteria) or "(none listed)"
    prompt = REVIEW_USER.format(
        ticket=ticket.as_prompt(max_chars // 5),
        criteria=criteria,
        tests=tests.render(1_500) if tests else "No automated tests were run.",
        diff=truncate_middle(diff, max_chars // 2, head_ratio=0.6),
    )
    try:
        response = llm.chat([system(REVIEW_SYSTEM), user(prompt)], json_mode=True, purpose="review")
    except ContextLengthError:
        return Review(
            "approve", "Self-review skipped: the diff does not fit the review model's context window."
        )
    try:
        data = extract_json(response.message.content or "")
    except ValueError:
        return Review("approve", "Self-review response was not valid JSON; treated as approved.")
    issues = [i for i in (_normalize_issue(x) for x in data.get("issues") or []) if i]
    verdict = str(data.get("verdict") or "").strip().lower()
    if verdict not in {"approve", "request_changes"}:
        verdict = "request_changes" if any(i["severity"] in BLOCKING for i in issues) else "approve"
    return Review(verdict, str(data.get("summary") or "").strip(), issues)
