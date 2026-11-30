"""Deterministic LLM for tests, offline demos and CI smoke runs."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from autodev.llm.base import LLMError, LLMResponse, Message, ToolCall, Usage

ScriptStep = Message | Callable[[list[Message], list[dict[str, Any]] | None], Message]


class ScriptedLLM:
    """Replays a script of assistant messages; callables can inspect the request and build a reply."""

    def __init__(self, script: Iterable[ScriptStep], model: str = "scripted") -> None:
        self._script = list(script)
        self.model = model
        self.requests: list[dict[str, Any]] = []

    @property
    def remaining(self) -> int:
        return len(self._script)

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
        history = list(messages)
        self.requests.append(
            {"messages": history, "tools": tools, "json_mode": json_mode, "purpose": purpose}
        )
        if not self._script:
            raise LLMError("ScriptedLLM script exhausted")
        step = self._script.pop(0)
        message = step(history, tools) if callable(step) else step
        prompt_tokens = sum(m.size() for m in history) // 4 + 1
        return LLMResponse(
            message=message,
            usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=message.size() // 4 + 1),
            finish_reason="tool_calls" if message.tool_calls else "stop",
            model=self.model,
        )


def reply(text: str) -> Message:
    return Message(role="assistant", content=text)


def reply_json(obj: dict[str, Any]) -> Message:
    return Message(role="assistant", content=json.dumps(obj))


def tool_call(name: str, **arguments: Any) -> Message:
    return tool_calls((name, arguments))


def tool_calls(*calls: tuple[str, dict[str, Any]]) -> Message:
    return Message(
        role="assistant",
        tool_calls=[
            ToolCall(id=f"call_{uuid.uuid4().hex[:10]}", name=n, arguments=json.dumps(a)) for n, a in calls
        ],
    )
