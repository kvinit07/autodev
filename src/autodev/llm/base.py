"""Provider-agnostic chat/tool-calling primitives."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol


class LLMError(RuntimeError):
    """The model provider failed in a way retries could not fix."""


class RateLimitError(LLMError):
    """The provider's quota is exhausted for longer than we are willing to wait."""


class ContextLengthError(LLMError):
    """The request exceeded the model's input window."""


class BudgetExceededError(RuntimeError):
    """A token, cost or wall-clock budget for the run was exhausted."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string as produced by the model


@dataclass
class Message:
    role: str  # system | user | assistant | tool
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None

    def to_api(self) -> dict[str, Any]:
        if self.role == "tool":
            return {"role": "tool", "tool_call_id": self.tool_call_id, "content": self.content or ""}
        data: dict[str, Any] = {"role": self.role}
        if self.tool_calls:
            data["content"] = self.content or None
            data["tool_calls"] = [
                {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments}}
                for tc in self.tool_calls
            ]
        else:
            data["content"] = self.content or ""
        return data

    def size(self) -> int:
        return len(self.content or "") + sum(len(tc.arguments) + len(tc.name) + 16 for tc in self.tool_calls)


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class LLMResponse:
    message: Message
    usage: Usage
    finish_reason: str | None
    model: str
    latency_s: float = 0.0


class LLM(Protocol):
    model: str

    def chat(
        self,
        messages: Sequence[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
        temperature: float | None = None,
        purpose: str = "",
    ) -> LLMResponse: ...


def system(text: str) -> Message:
    return Message(role="system", content=text)


def user(text: str) -> Message:
    return Message(role="user", content=text)
