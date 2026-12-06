"""Environment-driven configuration (12-factor). Every field maps to an ``AUTODEV_*`` environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(ValueError):
    """The configuration is incomplete or inconsistent."""


@dataclass(frozen=True)
class ProviderPreset:
    base_url: str
    key_envs: tuple[str, ...]
    default_model: str
    # Default *input* token budget per request. GitHub Models' free tier caps requests at ~8k tokens.
    context_tokens: int


# Every provider speaks the OpenAI Chat Completions protocol (natively or via a compatibility endpoint).
# Model names are only defaults - override them with AUTODEV_MODEL (for Azure: the deployment name).
PROVIDERS: dict[str, ProviderPreset] = {
    "github": ProviderPreset(
        "https://models.github.ai/inference",
        ("GITHUB_MODELS_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"),
        "openai/gpt-4.1",
        7_000,
    ),
    "gemini": ProviderPreset(
        "https://generativelanguage.googleapis.com/v1beta/openai",
        ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "gemini-2.5-flash",
        200_000,
    ),
    "openai": ProviderPreset("https://api.openai.com/v1", ("OPENAI_API_KEY",), "gpt-4.1", 120_000),
    "azure": ProviderPreset("", ("AZURE_OPENAI_API_KEY",), "", 120_000),
    "anthropic": ProviderPreset(
        "https://api.anthropic.com/v1", ("ANTHROPIC_API_KEY",), "claude-sonnet-4-5", 150_000
    ),
    "groq": ProviderPreset(
        "https://api.groq.com/openai/v1", ("GROQ_API_KEY",), "openai/gpt-oss-120b", 24_000
    ),
    "cerebras": ProviderPreset("https://api.cerebras.ai/v1", ("CEREBRAS_API_KEY",), "gpt-oss-120b", 32_000),
    "openrouter": ProviderPreset(
        "https://openrouter.ai/api/v1", ("OPENROUTER_API_KEY",), "openai/gpt-4.1", 100_000
    ),
    "ollama": ProviderPreset("http://localhost:11434/v1", (), "qwen2.5-coder:14b", 16_000),
    "custom": ProviderPreset("", (), "", 32_000),
}


def secret_value(value: SecretStr | None) -> str | None:
    if value is None:
        return None
    raw = value.get_secret_value().strip()
    return raw or None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AUTODEV_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
        populate_by_name=True,
    )

    # --- LLM -------------------------------------------------------------------------------------
    provider: str = "github"
    model: str | None = None
    review_model: str | None = None
    base_url: str | None = None
    api_key: SecretStr | None = None
    temperature: float | None = 0.0
    max_output_tokens: int = 4096
    max_context_tokens: int | None = None
    llm_timeout_s: float = 180.0
    llm_max_retries: int = 6
    llm_max_wait_s: float = 90.0
    price_input_per_mtok: float = 0.0
    price_output_per_mtok: float = 0.0
    # Azure OpenAI (provider "azure"): requests go to {endpoint}/openai/deployments/{model}?api-version=...
    azure_endpoint: str | None = Field(
        default=None, validation_alias=AliasChoices("AUTODEV_AZURE_ENDPOINT", "AZURE_OPENAI_ENDPOINT")
    )
    azure_api_version: str = Field(
        default="2024-10-21",
        validation_alias=AliasChoices(
            "AUTODEV_AZURE_API_VERSION", "AZURE_OPENAI_API_VERSION", "OPENAI_API_VERSION"
        ),
    )
    # OAuth2 client credentials for gateways that issue short-lived bearer tokens (takes precedence over
    # API keys). Works with any provider, e.g. Azure OpenAI behind an API-management gateway.
    oauth_token_url: str | None = None
    oauth_client_id: str | None = None
    oauth_client_secret: SecretStr | None = None
    oauth_scope: str | None = None
    # Extra HTTP headers for every LLM request (JSON object), e.g. gateway project/subscription headers.
    extra_headers: dict[str, str] = {}

    # --- Agent budgets & behaviour ---------------------------------------------------------------
    max_steps: int = 40
    max_fix_iterations: int = 3
    max_review_rounds: int = 1
    max_total_tokens: int = 3_000_000
    max_cost_usd: float = 5.0
    run_timeout_s: int = 3600
    command_timeout_s: int = 900
    tool_output_chars: int | None = None
    baseline_tests: bool = True
    ask_clarifications: bool = True
    self_review: bool = True
    allow_web: bool = True
    memory: bool = True

    # --- Sandbox ---------------------------------------------------------------------------------
    sandbox: Literal["local", "docker"] = "local"
    docker_image: str = "python:3.12-slim"
    docker_memory: str = "4g"
    docker_cpus: str = "2"
    docker_network: Literal["none", "setup", "full"] = "setup"

    # --- GitHub ----------------------------------------------------------------------------------
    github_token: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("AUTODEV_GITHUB_TOKEN", "GITHUB_TOKEN", "GH_TOKEN")
    )
    github_api_url: str = Field(
        default="https://api.github.com",
        validation_alias=AliasChoices("AUTODEV_GITHUB_API_URL", "GITHUB_API_URL"),
    )
    github_webhook_secret: SecretStr | None = None
    trigger_label: str = "autodev"
    trigger_command: str = "/autodev"
    allowed_associations: list[str] = ["OWNER", "MEMBER", "COLLABORATOR"]
    draft_on_failure: bool = True
    branch_prefix: str = "autodev/"
    base_branch: str | None = None
    commit_author_name: str = "autodev[bot]"
    commit_author_email: str = "autodev-bot@users.noreply.github.com"

    # --- Jira ------------------------------------------------------------------------------------
    jira_base_url: str | None = None
    jira_email: str | None = None
    jira_api_token: SecretStr | None = None
    jira_webhook_secret: SecretStr | None = None
    jira_repo_map: dict[str, str] = {}
    jira_review_transition: str | None = None

    # --- Control plane ---------------------------------------------------------------------------
    database_url: str = "sqlite:///.autodev/autodev.db"
    api_token: SecretStr | None = None
    dispatch_mode: Literal["github_actions", "inline"] = "github_actions"
    dispatch_workflow: str = "autodev.yml"
    dispatch_ref: str | None = None
    inline_workers: int = 1
    server_url: str | None = None

    # --- Misc ------------------------------------------------------------------------------------
    data_dir: Path = Path(".autodev")
    log_level: str = "INFO"
    log_json: bool = False

    @property
    def preset(self) -> ProviderPreset:
        preset = PROVIDERS.get(self.provider)
        if preset is None:
            raise ConfigError(
                f"Unknown provider {self.provider!r}. Choose one of: {', '.join(sorted(PROVIDERS))}"
            )
        return preset

    def llm_base_url(self) -> str:
        azure = self.provider == "azure"
        url = (self.base_url or (self.azure_endpoint if azure else None) or self.preset.base_url).strip()
        if not url:
            names = "AUTODEV_BASE_URL or AZURE_OPENAI_ENDPOINT" if azure else "AUTODEV_BASE_URL"
            raise ConfigError(f"{names} is required when AUTODEV_PROVIDER={self.provider}")
        return url.rstrip("/")

    def llm_model(self, *, review: bool = False) -> str:
        model = (self.review_model if review else None) or self.model or self.preset.default_model
        if not model:
            what = "the deployment name" if self.provider == "azure" else "the model name"
            raise ConfigError(f"AUTODEV_MODEL ({what}) is required when AUTODEV_PROVIDER={self.provider}")
        return model.strip()

    def llm_api_key(self) -> str | None:
        if key := secret_value(self.api_key):
            return key
        for env in self.preset.key_envs:
            if value := os.environ.get(env, "").strip():
                return value
        if self.provider == "github":
            return self.github_token_value()
        return None

    def github_token_value(self) -> str | None:
        return secret_value(self.github_token)

    def jira_token_value(self) -> str | None:
        return secret_value(self.jira_api_token)

    def uses_oauth(self) -> bool:
        return bool(self.oauth_token_url and self.oauth_token_url.strip())

    def context_budget(self) -> int:
        return self.max_context_tokens or self.preset.context_tokens

    def tool_output_limit(self) -> int:
        if self.tool_output_chars:
            return self.tool_output_chars
        return max(1_500, min(16_000, self.context_budget() // 2))

    def secret_values(self) -> list[str]:
        try:
            llm_key = self.llm_api_key()
        except ConfigError:
            llm_key = None
        values = [
            llm_key,
            self.github_token_value(),
            self.jira_token_value(),
            secret_value(self.github_webhook_secret),
            secret_value(self.jira_webhook_secret),
            secret_value(self.api_token),
            secret_value(self.oauth_client_secret),
            *self.extra_headers.values(),  # gateway headers often carry subscription keys
        ]
        return [v for v in values if v]
