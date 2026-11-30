"""Minimal, SSRF-safe web reader so the agent can consult documentation ("browser use").

Static pages are fetched with httpx; JavaScript-heavy pages can be rendered with Playwright when the
optional ``autodev[browser]`` extra is installed.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from html.parser import HTMLParser
from urllib.parse import urljoin

import httpx

from autodev.security import assert_public_url
from autodev.tools.registry import ToolError
from autodev.utils import truncate_middle

MAX_BYTES = 2_000_000


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "head", "nav", "footer", "iframe"}
    BLOCK = {
        "p",
        "div",
        "br",
        "li",
        "tr",
        "pre",
        "section",
        "article",
        "table",
        "ul",
        "ol",
        "h1",
        "h2",
        "h3",
        "h4",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP:
            self._skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n- " if tag == "li" else "\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)

    def text(self) -> str:
        raw = "".join(self.parts)
        raw = re.sub(r"[ \t\r\f\v]+", " ", raw)
        return re.sub(r"\n\s*\n+", "\n\n", raw).strip()


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return parser.text()


def _render_with_playwright(url: str, timeout: float) -> str | None:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return None
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            page = browser.new_page()
            page.goto(url, timeout=timeout * 1000, wait_until="networkidle")
            return str(page.inner_text("body"))
        finally:
            browser.close()


def fetch_text(
    url: str,
    *,
    max_chars: int = 12_000,
    timeout: float = 20.0,
    render_js: bool = False,
    transport: httpx.BaseTransport | None = None,
    url_check: Callable[[str], None] = assert_public_url,
) -> str:
    current = url
    with httpx.Client(
        timeout=timeout,
        follow_redirects=False,
        transport=transport,
        headers={"User-Agent": "autodev-docs-reader/0.1"},
    ) as client:
        for _ in range(6):
            url_check(current)
            if render_js:
                rendered = _render_with_playwright(current, timeout)
                if rendered is not None:
                    return truncate_middle(f"URL: {current}\n\n{rendered.strip()}", max_chars, head_ratio=0.8)
            with client.stream("GET", current) as resp:
                if resp.is_redirect and "location" in resp.headers:
                    current = urljoin(current, resp.headers["location"])
                    continue
                if resp.status_code >= 400:
                    raise ToolError(f"HTTP {resp.status_code} fetching {current}")
                ctype = resp.headers.get("content-type", "").lower()
                if ctype and not any(t in ctype for t in ("text/", "json", "xml", "javascript")):
                    raise ToolError(f"unsupported content type: {ctype}")
                body = bytearray()
                for chunk in resp.iter_bytes():
                    body += chunk
                    if len(body) > MAX_BYTES:
                        break
                text = bytes(body).decode(resp.encoding or "utf-8", errors="replace")
            if "html" in ctype or text.lstrip()[:15].lower().startswith(("<!doctype", "<html")):
                text = html_to_text(text)
            return truncate_middle(f"URL: {current}\n\n{text.strip()}", max_chars, head_ratio=0.8)
    raise ToolError("too many redirects")
