"""The tool-calling agent loop (ReAct-style) with step budgets, loop detection and context-overflow recovery."""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from dataclasses import dataclass

from autodev.agent.context import ContextManager
from autodev.agent.prompts import NUDGE
from autodev.llm.base import LLM, ContextLengthError, Message, user
from autodev.tools.builtin import ToolContext
from autodev.tools.registry import ToolRegistry
from autodev.tracing import Tracer
from autodev.utils import estimate_tokens

log = logging.getLogger(__name__)


@dataclass
class LoopResult:
    finished: bool
    summary: str
    steps: int
    stop_reason: str  # finished | max_steps | stalled


class AgentLoop:
    def __init__(
        self,
        llm: LLM,
        registry: ToolRegistry,
        ctx: ToolContext,
        *,
        context: ContextManager,
        tracer: Tracer,
        max_steps: int,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.ctx = ctx
        self.context = context
        self.tracer = tracer
        self.max_steps = max_steps
        self.steps_used = 0
        self.tool_calls = 0

    @property
    def remaining(self) -> int:
        return max(0, self.max_steps - self.steps_used)

    def _progress_note(self) -> str:
        changed = ", ".join(sorted(self.ctx.changed)[:15]) or "none"
        tests = self.ctx.last_tests.summary if self.ctx.last_tests else "not run yet"
        return f"Files changed so far: {changed}. Last test run: {tests}."

    def run(self, messages: list[Message], *, step_budget: int | None = None) -> LoopResult:
        self.ctx.finished = False
        budget = min(step_budget or self.remaining, self.remaining)
        tools = self.registry.schemas()
        reserve = estimate_tokens(json.dumps(tools)) + 64
        recent: deque[tuple[str, str]] = deque(maxlen=8)
        nudges = steps = overflow_retries = 0
        while steps < budget:
            window = self.context.fit(messages, reserve=reserve, note=self._progress_note())
            try:
                response = self.llm.chat(window, tools=tools, purpose="agent")
            except ContextLengthError:
                overflow_retries += 1
                if overflow_retries > 4:
                    raise
                self.context.shrink()
                log.warning("context overflow; shrinking budget to %d tokens", self.context.budget)
                continue
            steps += 1
            self.steps_used += 1
            message = response.message
            messages.append(message)
            if not message.tool_calls:
                nudges += 1
                if nudges > 2:
                    return LoopResult(False, message.content or "", steps, "stalled")
                messages.append(user(NUDGE))
                continue
            nudges = 0
            for call in message.tool_calls:
                started = time.monotonic()
                result = self.registry.call(call.name, call.arguments)
                self.tool_calls += 1
                self.tracer.event(
                    "tool",
                    name=call.name,
                    args=call.arguments[:500],
                    ok=not result.is_error,
                    output_chars=len(result.content),
                    duration_s=round(time.monotonic() - started, 3),
                )
                signature = (call.name, call.arguments)
                recent.append(signature)
                content = result.content
                if recent.count(signature) >= 3:
                    content += (
                        "\n\n[autodev] You have repeated this exact call several times; change your approach."
                    )
                messages.append(Message(role="tool", content=content, tool_call_id=call.id))
            if self.ctx.finished:
                return LoopResult(True, self.ctx.finish_summary, steps, "finished")
        return LoopResult(False, "", steps, "max_steps")
