"""Usage accounting and budget enforcement wrapped around any LLM."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from typing import Any

from autodev.llm.base import LLM, BudgetExceededError, LLMResponse, Message
from autodev.tracing import Tracer


class UsageTracker:
    def __init__(
        self,
        *,
        max_total_tokens: int = 0,
        max_cost_usd: float = 0.0,
        price_input_per_mtok: float = 0.0,
        price_output_per_mtok: float = 0.0,
        deadline: float | None = None,
    ) -> None:
        self.max_total_tokens = max_total_tokens
        self.max_cost_usd = max_cost_usd
        self.price_in = price_input_per_mtok
        self.price_out = price_output_per_mtok
        self.deadline = deadline
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._lock = threading.Lock()

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cost_usd(self) -> float:
        return (self.prompt_tokens * self.price_in + self.completion_tokens * self.price_out) / 1_000_000

    def record(self, prompt_tokens: int, completion_tokens: int) -> None:
        with self._lock:
            self.calls += 1
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens

    def check(self) -> None:
        if self.max_total_tokens and self.total_tokens >= self.max_total_tokens:
            raise BudgetExceededError(
                f"token budget exhausted ({self.total_tokens:,} >= {self.max_total_tokens:,})"
            )
        if self.max_cost_usd and self.cost_usd >= self.max_cost_usd:
            raise BudgetExceededError(
                f"cost budget exhausted (${self.cost_usd:.2f} >= ${self.max_cost_usd:.2f})"
            )
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise BudgetExceededError("run time limit exceeded")


class MeteredLLM:
    """Checks budgets before each call, records usage after it, and traces every request."""

    def __init__(self, inner: LLM, tracker: UsageTracker, tracer: Tracer) -> None:
        self.inner = inner
        self.tracker = tracker
        self.tracer = tracer
        self.model = inner.model

    def chat(
        self,
        messages: Sequence[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
        temperature: float | None = None,
        purpose: str = "",
    ) -> LLMResponse:
        self.tracker.check()
        response = self.inner.chat(
            messages,
            tools=tools,
            json_mode=json_mode,
            max_tokens=max_tokens,
            temperature=temperature,
            purpose=purpose,
        )
        usage = response.usage
        if usage.total == 0:  # some providers omit usage; estimate so budgets still work
            usage.prompt_tokens = sum(m.size() for m in messages) // 4
            usage.completion_tokens = response.message.size() // 4
        self.tracker.record(usage.prompt_tokens, usage.completion_tokens)
        self.tracer.event(
            "llm",
            purpose=purpose,
            model=response.model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            latency_s=response.latency_s,
            finish_reason=response.finish_reason,
            tool_calls=[tc.name for tc in response.message.tool_calls],
        )
        return response
