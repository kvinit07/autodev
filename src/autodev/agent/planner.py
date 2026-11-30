"""Planning: turn a ticket + retrieved repository context into a structured, verifiable plan."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

from autodev.agent.prompts import PLANNER_SYSTEM, PLANNER_USER
from autodev.llm.base import LLM, ContextLengthError, system, user
from autodev.models import Ticket
from autodev.repo.index import Chunk, RepoIndex
from autodev.utils import as_str_list, extract_json

log = logging.getLogger(__name__)


@dataclass
class Plan:
    summary: str
    acceptance_criteria: list[str] = field(default_factory=list)
    relevant_files: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    tests: list[str] = field(default_factory=list)
    test_command: str | None = None
    risk: str = "medium"
    clarification_needed: bool = False
    questions: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Plan:
        command = data.get("test_command")
        if not isinstance(command, str) or command.strip().lower() in {"", "null", "none", "default"}:
            command = None
        risk = str(data.get("risk") or "medium").strip().lower()
        return cls(
            summary=str(data.get("summary") or "").strip(),
            acceptance_criteria=as_str_list(data.get("acceptance_criteria")),
            relevant_files=as_str_list(data.get("relevant_files"))[:20],
            steps=as_str_list(data.get("steps")),
            tests=as_str_list(data.get("tests")),
            test_command=command.strip() if command else None,
            risk=risk if risk in {"low", "medium", "high"} else "medium",
            clarification_needed=bool(data.get("clarification_needed")),
            questions=as_str_list(data.get("questions")),
        )

    @classmethod
    def fallback(cls, ticket: Ticket) -> Plan:
        return cls(
            summary=ticket.title,
            steps=[
                "Locate the relevant code",
                "Implement the change",
                "Add or update tests",
                "Run the test suite",
            ],
        )

    def render(self) -> str:
        parts = [self.summary or "(no summary)"]
        if self.acceptance_criteria:
            parts += ["", "Acceptance criteria:", *[f"- {c}" for c in self.acceptance_criteria]]
        if self.relevant_files:
            parts += ["", "Relevant files: " + ", ".join(self.relevant_files)]
        if self.steps:
            parts += ["", "Steps:", *[f"{i}. {s}" for i, s in enumerate(self.steps, 1)]]
        if self.tests:
            parts += ["", "Tests:", *[f"- {t}" for t in self.tests]]
        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def render_snippets(hits: list[tuple[Chunk, float]], max_chars: int, max_lines: int = 40) -> str:
    blocks: list[str] = []
    used = 0
    for chunk, _score in hits:
        lines = chunk.text.splitlines()[:max_lines]
        body = "\n".join(f"{chunk.start + i:>5}| {line[:200]}" for i, line in enumerate(lines))
        label = f" ({chunk.symbol})" if chunk.symbol else ""
        block = f"### {chunk.path}:{chunk.start}-{chunk.end}{label}\n{body}"
        if used + len(block) > max_chars:
            if not blocks and max_chars > 200:
                blocks.append(block[:max_chars])
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks) or "(no relevant code retrieved)"


def make_plan(
    llm: LLM,
    ticket: Ticket,
    index: RepoIndex,
    *,
    test_command: str | None,
    extra: str = "",
    budget_chars: int = 24_000,
) -> Plan:
    query = f"{ticket.title}\n{ticket.body}"
    prompt = PLANNER_USER.format(
        ticket=ticket.as_prompt(budget_chars // 3),
        repo_map=index.repo_map(focus_text=query, max_chars=budget_chars // 3),
        snippets=render_snippets(index.search(query, k=6), budget_chars // 3),
        test_command=test_command or "unknown",
        extra=extra,
    )
    messages = [system(PLANNER_SYSTEM), user(prompt)]
    for _attempt in range(2):
        try:
            response = llm.chat(messages, json_mode=True, purpose="plan")
        except ContextLengthError:
            log.warning("planning prompt too large for the model; using a fallback plan")
            return Plan.fallback(ticket)
        try:
            return Plan.from_dict(extract_json(response.message.content or ""))
        except ValueError:
            messages += [
                response.message,
                user("Respond with ONLY a single valid JSON object matching the schema."),
            ]
    log.warning("planner returned unparseable output twice; using a fallback plan")
    return Plan.fallback(ticket)
