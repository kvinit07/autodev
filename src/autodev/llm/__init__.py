"""LLM providers. ``create_llm`` builds a client for the configured provider."""

from __future__ import annotations

from autodev.config import ConfigError, Settings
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
    "OpenAICompatLLM",
    "RateLimitError",
    "ToolCall",
    "Usage",
    "create_llm",
]

_KEYLESS = {"ollama", "custom"}


def create_llm(settings: Settings, *, review: bool = False) -> OpenAICompatLLM:
    preset = settings.preset
    api_key = settings.llm_api_key()
    if not api_key and settings.provider not in _KEYLESS:
        hint = " or ".join([*preset.key_envs[:2], "AUTODEV_API_KEY"])
        raise ConfigError(f"No API key for provider {settings.provider!r}: set {hint}")
    headers: dict[str, str] = {}
    if settings.provider == "github":
        headers["X-GitHub-Api-Version"] = "2022-11-28"
    elif settings.provider == "openrouter":
        headers.update({"HTTP-Referer": "https://github.com/kvinit07/autodev", "X-Title": "autodev"})
    return OpenAICompatLLM(
        base_url=settings.llm_base_url(),
        model=settings.llm_model(review=review),
        api_key=api_key,
        timeout_s=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
        max_wait_s=settings.llm_max_wait_s,
        max_output_tokens=settings.max_output_tokens,
        temperature=settings.temperature,
        extra_headers=headers,
    )
