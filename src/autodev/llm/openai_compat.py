"""HTTP client for any OpenAI-compatible Chat Completions endpoint.

Works with OpenAI, Azure OpenAI, GitHub Models, Google Gemini, Anthropic, Groq, OpenRouter, Ollama, vLLM...
Handles retries with jittered backoff (honouring Retry-After), fails fast on long quota waits,
self-adapts to provider quirks (``max_completion_tokens``, unsupported ``temperature``/``response_format``)
and refreshes OAuth bearer tokens when a gateway rejects an expired one.
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
import uuid
from collections.abc import Callable, Sequence
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from autodev.llm.auth import TokenProvider
from autodev.llm.base import (
    ContextLengthError,
    LLMError,
    LLMResponse,
    Message,
    RateLimitError,
    ToolCall,
    Usage,
)

log = logging.getLogger(__name__)

RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529})
_CONTEXT_MARKERS = (
    "context_length_exceeded",
    "maximum context length",
    "context window",
    "tokens_limit_reached",
    "too many tokens",
    "request too large",
    "prompt is too long",
    "input is too long",
    "reduce the length",
    "max size:",
)
_DURATION_RE = re.compile(r"(?:(\d+)h)?(?:(\d+)m(?!s))?(?:(\d+(?:\.\d+)?)s)?(?:(\d+)ms)?")


class OpenAICompatLLM:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_s: float = 180.0,
        max_retries: int = 6,
        max_wait_s: float = 90.0,
        max_output_tokens: int = 4096,
        temperature: float | None = 0.0,
        extra_headers: dict[str, str] | None = None,
        api_key_header: str = "Authorization",
        token_provider: TokenProvider | None = None,
        query_params: dict[str, str] | None = None,
        use_max_completion_tokens: bool = False,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        headers = {"Content-Type": "application/json", "User-Agent": "autodev/0.1"}
        if api_key:
            if api_key_header.lower() == "authorization":
                headers["Authorization"] = f"Bearer {api_key}"
            else:  # e.g. Azure's `api-key` header
                headers[api_key_header] = api_key
        headers.update(extra_headers or {})
        self.model = model
        self._client = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            headers=headers,
            params=query_params,
            timeout=httpx.Timeout(timeout_s, connect=20.0),
            transport=transport,
        )
        self._token_provider = token_provider
        self._max_retries = max_retries
        self._max_wait_s = max_wait_s
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature
        self._sleep = sleep
        self._use_max_completion_tokens = use_max_completion_tokens
        self._dropped: set[str] = set()

    def close(self) -> None:
        self._client.close()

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
        payload = self._payload(messages, tools, json_mode, max_tokens, temperature)
        attempt = 0
        adaptations = 0
        token_refreshed = False
        while True:
            started = time.monotonic()
            try:
                response = self._client.post("chat/completions", json=payload, headers=self._auth_headers())
            except httpx.TransportError as exc:
                if attempt >= self._max_retries:
                    raise LLMError(f"LLM request failed after {attempt + 1} attempts: {exc}") from exc
                attempt += 1
                self._sleep(self._backoff(attempt))
                continue

            if response.status_code == 401 and self._token_provider is not None and not token_refreshed:
                token_refreshed = True  # the token may have expired or been revoked: fetch a new one once
                self._token_provider.invalidate()
                continue

            if response.status_code == 200:
                try:
                    data = response.json()
                except ValueError as exc:
                    raise LLMError("LLM returned a non-JSON response") from exc
                if not data.get("choices") and data.get("error"):
                    raise LLMError(f"LLM error: {str(data['error'])[:500]}")
                return self._parse(data, time.monotonic() - started)

            body = response.text[:4000]
            if response.status_code in (400, 422) and adaptations < 4 and self._adapt(payload, body):
                adaptations += 1
                continue
            if response.status_code in (400, 413) and any(m in body.lower() for m in _CONTEXT_MARKERS):
                raise ContextLengthError(body[:500])
            if response.status_code in RETRYABLE_STATUS and attempt < self._max_retries:
                wait = self._retry_after(response)
                if wait is None:
                    wait = self._backoff(attempt + 1)
                if wait > self._max_wait_s:
                    if response.status_code == 429:
                        raise RateLimitError(
                            f"quota exhausted; provider asks to retry in {wait:.0f}s: {body[:300]}"
                        )
                    wait = self._max_wait_s
                attempt += 1
                log.warning(
                    "LLM HTTP %s; retrying in %.1fs (attempt %d/%d)",
                    response.status_code,
                    wait,
                    attempt,
                    self._max_retries,
                )
                self._sleep(wait)
                continue
            if response.status_code == 429:
                raise RateLimitError(body[:500])
            raise LLMError(f"LLM HTTP {response.status_code}: {body[:800]}")

    # ------------------------------------------------------------------------------------------
    def _auth_headers(self) -> dict[str, str] | None:
        if self._token_provider is None:
            return None
        return {"Authorization": f"Bearer {self._token_provider.token()}"}

    def _payload(
        self,
        messages: Sequence[Message],
        tools: list[dict[str, Any]] | None,
        json_mode: bool,
        max_tokens: int | None,
        temperature: float | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.model, "messages": [m.to_api() for m in messages]}
        limit_key = "max_completion_tokens" if self._use_max_completion_tokens else "max_tokens"
        payload[limit_key] = max_tokens or self._max_output_tokens
        temp = self._temperature if temperature is None else temperature
        if temp is not None and "temperature" not in self._dropped:
            payload["temperature"] = temp
        if tools:
            payload["tools"] = tools
            if "tool_choice" not in self._dropped:
                payload["tool_choice"] = "auto"
        if json_mode and "response_format" not in self._dropped:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _adapt(self, payload: dict[str, Any], body: str) -> bool:
        """Rewrite the request after a 400 caused by a parameter the provider/model does not accept."""
        text = body.lower()
        if "max_tokens" in payload and "max_tokens" in text:
            if "max_completion_tokens" in text or "unsupported" in text or "not supported" in text:
                payload["max_completion_tokens"] = payload.pop("max_tokens")
                self._use_max_completion_tokens = True
                return True
            if (
                any(w in text for w in ("less than", "too large", "maximum", "at most"))
                and payload["max_tokens"] > 1024
            ):
                payload["max_tokens"] = max(1024, payload["max_tokens"] // 2)
                self._max_output_tokens = payload["max_tokens"]
                return True
        if (
            "max_completion_tokens" in payload
            and "max_completion_tokens" in text
            and any(w in text for w in ("unrecognized", "unknown", "not supported", "extra", "unsupported"))
        ):
            payload["max_tokens"] = payload.pop("max_completion_tokens")
            self._use_max_completion_tokens = False
            return True
        for param in ("temperature", "response_format", "tool_choice"):
            if param in payload and param in text:
                payload.pop(param)
                self._dropped.add(param)
                return True
        if "response_format" in payload and "json_object" in text:
            payload.pop("response_format")
            self._dropped.add("response_format")
            return True
        return False

    def _backoff(self, attempt: int) -> float:
        base: float = min(self._max_wait_s, float(2**attempt))
        return base * (0.5 + random.random() / 2)

    @staticmethod
    def _retry_after(response: httpx.Response) -> float | None:
        for header in (
            "retry-after-ms",
            "retry-after",
            "x-ratelimit-reset-requests",
            "x-ratelimit-reset-tokens",
        ):
            value = (response.headers.get(header) or "").strip()
            if not value:
                continue
            try:
                seconds = float(value)
                return seconds / 1000.0 if header == "retry-after-ms" else seconds
            except ValueError:
                pass
            if header == "retry-after":
                try:
                    return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
                except (TypeError, ValueError):
                    pass
            match = _DURATION_RE.fullmatch(value)
            if match and any(match.groups()):
                h, m, s, ms = match.groups()
                return int(h or 0) * 3600 + int(m or 0) * 60 + float(s or 0) + int(ms or 0) / 1000
        return None

    def _parse(self, data: dict[str, Any], latency: float) -> LLMResponse:
        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"LLM response has no choices: {str(data)[:300]}")
        choice = choices[0]
        raw = choice.get("message") or {}
        content = raw.get("content")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        calls: list[ToolCall] = []
        for tc in raw.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = fn.get("name")
            if not name:
                continue
            args = fn.get("arguments")
            if not isinstance(args, str):
                args = json.dumps(args or {})
            calls.append(
                ToolCall(id=tc.get("id") or f"call_{uuid.uuid4().hex[:12]}", name=name, arguments=args)
            )
        usage_raw = data.get("usage") or {}
        usage = Usage(
            prompt_tokens=int(usage_raw.get("prompt_tokens") or usage_raw.get("input_tokens") or 0),
            completion_tokens=int(usage_raw.get("completion_tokens") or usage_raw.get("output_tokens") or 0),
        )
        return LLMResponse(
            message=Message(role="assistant", content=content, tool_calls=calls),
            usage=usage,
            finish_reason=choice.get("finish_reason"),
            model=data.get("model") or self.model,
            latency_s=round(latency, 3),
        )
