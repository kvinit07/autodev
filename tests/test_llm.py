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


def test_azure_oauth_gateway_request_shape_token_cache_and_refresh_on_401(tmp_path):
    from urllib.parse import parse_qsl

    from autodev.config import Settings
    from autodev.llm import create_llm

    dotenv = tmp_path / "dotenv"  # gateway settings usually live in a dotenv file, not the process env
    dotenv.write_text(
        'AZURE_OPENAI_ENDPOINT=" https://gw.test/ai/1.0/ "\n'
        "OPENAI_API_VERSION=2025-01-01-preview\n"
        """AUTODEV_EXTRA_HEADERS='{"projectId": "proj-123456"}'\n"""
    )
    settings = Settings(
        _env_file=dotenv,
        provider="azure",
        model="gpt-x_2026",
        oauth_token_url="https://login.test/oauth2/token",
        oauth_client_id="client-1",
        oauth_client_secret="s3cret-value",
        oauth_scope="https://gw.test/.default",
    )
    token_forms: list[dict] = []
    chats: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "login.test":
            token_forms.append(dict(parse_qsl(request.content.decode())))
            return httpx.Response(200, json={"access_token": f"tok-{len(token_forms)}", "expires_in": 3599})
        chats.append(request)
        if len(chats) == 2:  # the gateway rejects the cached token (expired / revoked)
            return httpx.Response(401, json={"error": "invalid token"})
        return ok({"role": "assistant", "content": "pong"})

    llm = create_llm(settings, transport=httpx.MockTransport(handler))
    assert llm.chat([Message("user", "hi")]).message.content == "pong"
    assert llm.chat([Message("user", "again")]).message.content == "pong"

    assert token_forms[0] == {
        "grant_type": "client_credentials",
        "client_id": "client-1",
        "client_secret": "s3cret-value",
        "scope": "https://gw.test/.default",
    }
    assert len(token_forms) == 2  # cached for the second call, refreshed once after the 401
    assert [c.headers["authorization"] for c in chats] == ["Bearer tok-1", "Bearer tok-1", "Bearer tok-2"]
    assert str(chats[0].url) == (
        "https://gw.test/ai/1.0/openai/deployments/gpt-x_2026/chat/completions?api-version=2025-01-01-preview"
    )
    assert chats[0].headers["projectid"] == "proj-123456" and "api-key" not in chats[0].headers
    body = json.loads(chats[0].content)
    assert "max_completion_tokens" in body and "max_tokens" not in body
    assert "s3cret-value" in settings.secret_values()


def test_persistent_401_fails_after_a_single_token_refresh():
    class Tokens:
        invalidated = 0

        def token(self) -> str:
            return f"t{self.invalidated}"

        def invalidate(self) -> None:
            self.invalidated += 1

    tokens = Tokens()
    llm, _ = make(lambda r: httpx.Response(401, text="invalid token"), token_provider=tokens)
    with pytest.raises(LLMError, match="401"):
        llm.chat([Message("user", "hi")])
    assert tokens.invalidated == 1


def test_oauth_token_refreshes_before_expiry_and_retries_transient_errors():
    from autodev.llm.auth import OAuthClientCredentials

    now = [0.0]
    statuses = iter([503, 200, 200])
    issued: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        status = next(statuses)
        if status != 200:
            return httpx.Response(status, text="unavailable")
        issued.append(1)
        return httpx.Response(200, json={"access_token": f"tok-{len(issued)}", "expires_in": 3600})

    sleeps: list[float] = []
    provider = OAuthClientCredentials(
        "https://login.test/token",
        "id",
        "secret",
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
        clock=lambda: now[0],
    )
    assert provider.token() == "tok-1" and len(sleeps) == 1
    now[0] = 3000.0  # still more than the refresh margin away from expiry
    assert provider.token() == "tok-1"
    now[0] = 3400.0  # inside the margin: refreshed proactively, before the gateway rejects it
    assert provider.token() == "tok-2"


def test_azure_api_key_is_sent_in_the_api_key_header():
    from autodev.config import Settings
    from autodev.llm import create_llm

    settings = Settings(
        _env_file=None, provider="azure", base_url="https://res.test", model="dep", api_key="azure-key-1"
    )
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return ok({"role": "assistant", "content": "ok"})

    create_llm(settings, transport=httpx.MockTransport(handler)).chat([Message("user", "hi")])
    assert seen[0].headers["api-key"] == "azure-key-1" and "authorization" not in seen[0].headers
    assert seen[0].url.path == "/openai/deployments/dep/chat/completions"
    assert seen[0].url.params["api-version"] == "2024-10-21"
