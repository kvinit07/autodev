"""LLM providers. ``create_llm`` builds a client for the configured provider."""

from __future__ import annotations

from urllib.parse import quote

import httpx

from autodev.config import ConfigError, Settings, secret_value
from autodev.llm.auth import OAuthClientCredentials
from autodev.llm.base import (
    LLM,
    BudgetExceededError,
    ContextLengthError,
    LLMError,
    LLMResponse,
    Message,
    RateLimitError,
    ToolCall,
    Usage,
)
from autodev.llm.openai_compat import OpenAICompatLLM

__all__ = [
    "LLM",
    "BudgetExceededError",
    "ContextLengthError",
    "LLMError",
    "LLMResponse",
    "Message",
    "OAuthClientCredentials",
    "OpenAICompatLLM",
    "RateLimitError",
    "ToolCall",
    "Usage",
    "create_llm",
    "oauth_token_provider",
]

_KEYLESS = {"ollama", "custom"}


def oauth_token_provider(
    settings: Settings, *, transport: httpx.BaseTransport | None = None
) -> OAuthClientCredentials | None:
    if not settings.uses_oauth():
        return None
    client_id = (settings.oauth_client_id or "").strip()
    client_secret = secret_value(settings.oauth_client_secret)
    if not (client_id and client_secret):
        raise ConfigError(
            "AUTODEV_OAUTH_TOKEN_URL requires AUTODEV_OAUTH_CLIENT_ID and AUTODEV_OAUTH_CLIENT_SECRET"
        )
    return OAuthClientCredentials(
        str(settings.oauth_token_url).strip(),
        client_id,
        client_secret,
        scope=(settings.oauth_scope or "").strip() or None,
        transport=transport,
    )


def create_llm(
    settings: Settings, *, review: bool = False, transport: httpx.BaseTransport | None = None
) -> OpenAICompatLLM:
    preset = settings.preset
    api_key = settings.llm_api_key()
    token_provider = oauth_token_provider(settings, transport=transport)
    if not (api_key or token_provider) and settings.provider not in _KEYLESS:
        hint = " or ".join([*preset.key_envs[:2], "AUTODEV_API_KEY"])
        raise ConfigError(
            f"No API key for provider {settings.provider!r}: set {hint} "
            "(or AUTODEV_OAUTH_TOKEN_URL/CLIENT_ID/CLIENT_SECRET for OAuth2 client credentials)"
        )
    headers: dict[str, str] = {}
    if settings.provider == "github":
        headers["X-GitHub-Api-Version"] = "2022-11-28"
    elif settings.provider == "openrouter":
        headers.update({"HTTP-Referer": "https://github.com/kvinit07/autodev", "X-Title": "autodev"})
    headers.update(settings.extra_headers)
    model = settings.llm_model(review=review)
    base_url = settings.llm_base_url()
    azure = settings.provider == "azure"
    if azure:
        base_url = f"{base_url}/openai/deployments/{quote(model, safe='')}"
    return OpenAICompatLLM(
        base_url=base_url,
        model=model,
        api_key=None if token_provider else api_key,
        api_key_header="api-key" if azure else "Authorization",
        token_provider=token_provider,
        query_params={"api-version": settings.azure_api_version.strip()} if azure else None,
        # Azure's newer (reasoning) deployments reject `max_tokens`; every current api-version accepts this
        use_max_completion_tokens=azure,
        timeout_s=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
        max_wait_s=settings.llm_max_wait_s,
        max_output_tokens=settings.max_output_tokens,
        temperature=settings.temperature,
        extra_headers=headers,
        transport=transport,
    )
