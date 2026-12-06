"""OAuth2 client-credentials tokens for LLM gateways that require short-lived bearer tokens."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Protocol

import httpx

from autodev.llm.base import LLMError
from autodev.security import register_secrets

log = logging.getLogger(__name__)

_RETRYABLE = frozenset({408, 425, 429, 500, 502, 503, 504})


class TokenProvider(Protocol):
    def token(self) -> str: ...

    def invalidate(self) -> None: ...


class OAuthClientCredentials:
    """Fetches an access token, caches it and refreshes it before it expires (or after a 401)."""

    def __init__(
        self,
        token_url: str,
        client_id: str,
        client_secret: str,
        *,
        scope: str | None = None,
        timeout_s: float = 30.0,
        refresh_margin_s: float = 300.0,
        max_retries: int = 3,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._url = token_url
        self._form = {
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
        }
        if scope:
            self._form["scope"] = scope
        self._timeout = httpx.Timeout(timeout_s, connect=10.0)
        self._margin = refresh_margin_s
        self._max_retries = max_retries
        self._transport = transport
        self._sleep = sleep
        self._clock = clock
        self._lock = threading.Lock()
        self._token: str | None = None
        self._refresh_at = 0.0

    def token(self) -> str:
        with self._lock:
            if self._token is None or self._clock() >= self._refresh_at:
                token, lifetime = self._fetch()
                self._token = token
                # refresh early, but never more often than every half lifetime for short-lived tokens
                self._refresh_at = self._clock() + max(lifetime - self._margin, lifetime / 2)
            return self._token

    def invalidate(self) -> None:
        with self._lock:
            self._token = None

    def _fetch(self) -> tuple[str, float]:
        attempt = 0
        with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
            while True:
                try:
                    response = client.post(self._url, data=self._form, headers={"Accept": "application/json"})
                except httpx.TransportError as exc:
                    if attempt >= self._max_retries:
                        raise LLMError(f"OAuth token request failed: {exc}") from exc
                else:
                    if response.status_code == 200:
                        return self._parse(response)
                    if response.status_code not in _RETRYABLE or attempt >= self._max_retries:
                        raise LLMError(
                            f"OAuth token request failed: HTTP {response.status_code}: {response.text[:300]}"
                        )
                attempt += 1
                self._sleep(min(8.0, float(2**attempt)))

    @staticmethod
    def _parse(response: httpx.Response) -> tuple[str, float]:
        try:
            data = response.json()
            token = str(data["access_token"]).strip()
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMError("OAuth token response does not contain an access_token") from exc
        if not token:
            raise LLMError("OAuth token response contains an empty access_token")
        register_secrets(token)
        try:
            lifetime = float(data.get("expires_in") or 3600)
        except (TypeError, ValueError):
            lifetime = 3600.0
        log.debug("fetched an OAuth access token (expires in %.0fs)", lifetime)
        return token, max(lifetime, 1.0)
