"""Context-window management: progressively compacts the conversation to fit the model's input budget
while keeping the system prompt, the task, the most recent steps and every tool_call/tool_result pairing intact."""

from __future__ import annotations

import json
from dataclasses import replace

from autodev.llm.base import Message, ToolCall
from autodev.utils import estimate_tokens, truncate_middle


def _shrink_args(arguments: str) -> str:
    if len(arguments) <= 400:
        return arguments
    try:
        data = json.loads(arguments)
    except json.JSONDecodeError:
        return json.dumps({"note": "arguments elided to save context"})
    if not isinstance(data, dict):
        return json.dumps({"note": "arguments elided to save context"})
    for key, value in data.items():
        if isinstance(value, str) and len(value) > 200:
            data[key] = value[:120] + f"...[{len(value) - 120} chars elided]"
    return json.dumps(data)


def _group(messages: list[Message]) -> list[list[Message]]:
    groups: list[list[Message]] = []
    for msg in messages:
        if msg.role == "tool" and groups:
            groups[-1].append(msg)
        else:
            groups.append([msg])
    return groups


class ContextManager:
    def __init__(self, budget_tokens: int, keep_recent_tools: int = 6) -> None:
        self.budget = budget_tokens
        self.keep_recent = keep_recent_tools

    def shrink(self, factor: float = 0.7) -> None:
        self.budget = max(1_500, int(self.budget * factor))

    @staticmethod
    def estimate(messages: list[Message]) -> int:
        return sum(
            estimate_tokens(m.content or "")
            + sum(estimate_tokens(tc.arguments) + 10 for tc in m.tool_calls)
            + 4
            for m in messages
        )

    def fit(self, messages: list[Message], reserve: int = 0, note: str = "") -> list[Message]:
        limit = max(1_000, self.budget - reserve)
        msgs = list(messages)
        if self.estimate(msgs) <= limit:
            return msgs

        # 1) Elide the bodies of older tool results.
        tool_idx = [i for i, m in enumerate(msgs) if m.role == "tool"]
        for i in tool_idx[: max(0, len(tool_idx) - self.keep_recent)]:
            content = msgs[i].content or ""
            if len(content) > 400:
                elided = (
                    content[:300]
                    + f"\n[... {len(content) - 300} chars elided to save context; re-run the tool if needed]"
                )
                msgs[i] = replace(msgs[i], content=elided)
                if self.estimate(msgs) <= limit:
                    return msgs

        # 2) Shrink large arguments (e.g. write_file content) and prose in older assistant turns.
        assistant_idx = [i for i, m in enumerate(msgs) if m.role == "assistant"]
        for i in assistant_idx[: max(0, len(assistant_idx) - 2)]:
            m = msgs[i]
            content = m.content or ""
            if len(content) > 600:
                content = content[:500] + " [...]"
            calls = [ToolCall(tc.id, tc.name, _shrink_args(tc.arguments)) for tc in m.tool_calls]
            msgs[i] = replace(m, content=content or None, tool_calls=calls)
        if self.estimate(msgs) <= limit:
            return msgs

        # 3) Drop the oldest whole exchanges, never splitting a tool call from its result.
        head_end = next((i for i, m in enumerate(msgs) if m.role == "assistant"), len(msgs))
        head, groups = msgs[:head_end], _group(msgs[head_end:])
        dropped = 0
        while len(groups) > 1 and self.estimate(head + [m for g in groups for m in g]) > limit:
            groups.pop(0)
            dropped += 1
        if dropped and head:
            notice = (
                f"[Context note: {dropped} earlier step(s) were removed to fit the context window. {note}]"
            )
            head[-1] = replace(head[-1], content=f"{head[-1].content or ''}\n\n{notice.strip()}")
        msgs = head + [m for g in groups for m in g]

        # 4) Last resort: trim the task message itself (repo map and snippets live there).
        for i in range(len(head) - 1, -1, -1):
            over = self.estimate(msgs) - limit
            if over <= 0:
                break
            if msgs[i].role == "user":
                content = msgs[i].content or ""
                target = max(1_500, len(content) - int(over * 3.5) - 200)
                msgs[i] = replace(msgs[i], content=truncate_middle(content, target, head_ratio=0.6))
        return msgs
