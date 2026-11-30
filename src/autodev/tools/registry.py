"""Tool registry: JSON-schema tool definitions, lenient argument parsing, uniform error handling."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from autodev.security import SecurityError, redact
from autodev.utils import extract_json, truncate_middle

log = logging.getLogger(__name__)


class ToolError(Exception):
    """A recoverable error whose message is shown to the agent."""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., str]
    mutating: bool = False

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


@dataclass
class ToolResult:
    content: str
    is_error: bool = False


_COERCE: dict[str, Callable[[Any], Any]] = {
    "integer": lambda v: int(v) if isinstance(v, str | float) and not isinstance(v, bool) else v,
    "number": lambda v: float(v) if isinstance(v, str) else v,
    "boolean": lambda v: v.strip().lower() in {"true", "1", "yes"} if isinstance(v, str) else v,
}
_TYPES: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


def parse_arguments(raw: str | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    text = (raw or "").strip()
    if not text:
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = extract_json(text)
    if not isinstance(value, dict):
        raise ValueError("arguments must be a JSON object")
    return value


def coerce_arguments(schema: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
    props: dict[str, Any] = schema.get("properties", {})
    missing = [name for name in schema.get("required", []) if args.get(name) is None]
    if missing:
        raise ValueError(f"missing required argument(s): {', '.join(missing)}")
    clean: dict[str, Any] = {}
    for name, value in args.items():
        spec = props.get(name)
        if spec is None or value is None:
            continue  # tolerate hallucinated extra arguments
        kind = spec.get("type")
        if kind in _COERCE:
            try:
                value = _COERCE[kind](value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"argument '{name}' must be of type {kind}") from exc
        expected = _TYPES.get(kind or "")
        if expected and (
            not isinstance(value, expected) or (kind in {"integer", "number"} and isinstance(value, bool))
        ):
            raise ValueError(f"argument '{name}' must be of type {kind}")
        clean[name] = value
    return clean


class ToolRegistry:
    def __init__(self, max_output_chars: int = 12_000) -> None:
        self.max_output_chars = max_output_chars
        self._tools: dict[str, Tool] = {}

    def add(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def tool(
        self,
        name: str,
        description: str,
        properties: dict[str, Any] | None = None,
        required: list[str] | None = None,
        *,
        mutating: bool = False,
    ) -> Callable[[Callable[..., str]], Callable[..., str]]:
        def decorator(fn: Callable[..., str]) -> Callable[..., str]:
            params = {"type": "object", "properties": properties or {}, "required": required or []}
            self.add(Tool(name, description, params, fn, mutating))
            return fn

        return decorator

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]

    def call(self, name: str, raw_arguments: str | dict[str, Any] | None) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                f"Error: unknown tool '{name}'. Available tools: {', '.join(self._tools)}", True
            )
        try:
            args = coerce_arguments(tool.parameters, parse_arguments(raw_arguments))
        except ValueError as exc:
            return ToolResult(f"Error: invalid arguments for {name}: {exc}", True)
        try:
            output = tool.handler(**args)
        except ToolError as exc:
            return ToolResult(f"Error: {exc}", True)
        except SecurityError as exc:
            return ToolResult(f"Blocked by policy: {exc}", True)
        except Exception as exc:  # a tool bug must never kill the run
            log.exception("tool %s crashed", name)
            return ToolResult(f"Error: {type(exc).__name__}: {exc}", True)
        return ToolResult(truncate_middle(redact(output), self.max_output_chars))
