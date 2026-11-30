"""Small, dependency-free helpers shared across the code base."""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def truncate_middle(text: str, max_chars: int, *, head_ratio: float = 0.35) -> str:
    """Trim ``text`` to ``max_chars`` keeping the head and (mostly) the tail, where errors usually are."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    keep = max(0, max_chars - 64)
    head = int(keep * head_ratio)
    tail = keep - head
    omitted = len(text) - head - tail
    tail_text = text[len(text) - tail :] if tail else ""
    return f"{text[:head]}\n... [{omitted} chars truncated] ...\n{tail_text}"


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (~3.5 chars/token for code-heavy text); avoids a tokenizer dependency."""
    return int(len(text) / 3.5) + 1


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].rstrip("-") or "task"


def new_run_id(prefix: str = "run") -> str:
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"


def extract_json(text: str) -> dict[str, Any]:
    """Return the first JSON object in an LLM reply, tolerating code fences and surrounding prose."""
    text = (text or "").strip()
    if not text:
        raise ValueError("empty response")
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        try:
            value = json.loads(fence.group(1))
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
    start = text.find("{")
    while start != -1:
        depth, in_string, escaped = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(value, dict):
                        return value
                    break
        start = text.find("{", start + 1)
    raise ValueError("no JSON object found in response")


def as_str_list(value: Any) -> list[str]:
    """Coerce loosely-typed LLM output (str | list | None) into a list of non-empty strings."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list | tuple):
        out = []
        for item in value:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
            elif isinstance(item, dict):
                out.append(json.dumps(item, ensure_ascii=False))
            elif item is not None:
                out.append(str(item))
        return out
    return [str(value)]
