import json

import httpx
import pytest

from autodev.llm.base import ContextLengthError, LLMError, Message, RateLimitError
from autodev.llm.openai_compat import OpenAICompatLLM


def make(handler, **kwargs):
    sleeps: list[float] = []
    llm = OpenAICompatLLM(
        base_url="https://llm.test/v1",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
        **kwargs,
    )
    return llm, sleeps


def ok(message: dict, usage: dict | None = None) -> httpx.Response:
    body = {"choices": [{"message": message, "finish_reason": "stop"}], "model": "m"}
    body["usage"] = usage or {"prompt_tokens": 10, "completion_tokens": 5}
    return httpx.Response(200, json=body)


def test_parses_tool_calls_and_usage():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content), url=str(request.url), auth=request.headers["authorization"])
        return ok(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                    },
                    {"type": "function", "function": {"name": "finish", "arguments": {"summary": "x"}}},
                ],
            }
        )

    llm, _ = make(handler)
    response = llm.chat(
        [Message("user", "hi")], tools=[{"type": "function", "function": {"name": "read_file"}}]
    )
    assert seen["url"] == "https://llm.test/v1/chat/completions"
    assert seen["auth"] == "Bearer k"
    assert seen["tool_choice"] == "auto" and seen["max_tokens"] == 4096 and seen["temperature"] == 0.0
    calls = response.message.tool_calls
    assert [c.name for c in calls] == ["read_file", "finish"]
    assert calls[1].id.startswith("call_")
    assert json.loads(calls[1].arguments) == {"summary": "x"}
    assert response.usage.total == 15


def test_retries_429_honouring_retry_after():
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) < 3:
            return httpx.Response(429, headers={"retry-after": "2"}, json={"error": "slow down"})
        return ok({"role": "assistant", "content": "done"})

    llm, sleeps = make(handler)
    assert llm.chat([Message("user", "hi")]).message.content == "done"
    assert sleeps == [2.0, 2.0]


def test_long_quota_wait_fails_fast():
    llm, sleeps = make(lambda r: httpx.Response(429, headers={"retry-after": "86400"}, text="daily limit"))
    with pytest.raises(RateLimitError):
        llm.chat([Message("user", "hi")])
    assert sleeps == []


def test_adapts_to_model_parameter_quirks_and_remembers():
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "max_tokens" in body:
            msg = "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead."
            return httpx.Response(400, json={"error": {"message": msg}})
        if "temperature" in body:
            return httpx.Response(
                400, json={"error": {"message": "Unsupported value: 'temperature' does not support 0."}}
            )
        return ok({"role": "assistant", "content": "ok"})

    llm, _ = make(handler)
    assert llm.chat([Message("user", "hi")]).message.content == "ok"
    assert "max_completion_tokens" in bodies[-1] and "temperature" not in bodies[-1]
    llm.chat([Message("user", "again")])
    assert len(bodies) == 4  # second call is sent already adapted


def test_context_overflow_raises_specific_error():
    error = {
        "error": {"code": "tokens_limit_reached", "message": "Request body too large. Max size: 8000 tokens."}
    }
    llm, _ = make(lambda r: httpx.Response(413, json=error))
    with pytest.raises(ContextLengthError):
        llm.chat([Message("user", "x" * 100)])


def test_non_retryable_errors_surface_immediately():
    llm, sleeps = make(lambda r: httpx.Response(401, text="bad credentials"))
    with pytest.raises(LLMError, match="401"):
        llm.chat([Message("user", "hi")])
    assert sleeps == []


def test_assistant_tool_call_messages_serialise_to_openai_format():
    from autodev.llm.base import ToolCall

    msg = Message("assistant", tool_calls=[ToolCall("c1", "grep", '{"pattern": "x"}')])
    assert msg.to_api() == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "grep", "arguments": '{"pattern": "x"}'}}
        ],
    }
    assert Message("tool", "out", tool_call_id="c1").to_api() == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": "out",
    }
