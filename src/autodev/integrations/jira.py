"""Jira Cloud (REST v3, ADF) and Jira Server/Data Center (REST v2, PAT) client."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from typing import Any

import httpx

from autodev.models import Ticket
from autodev.security import register_secrets

log = logging.getLogger(__name__)

COMMENT_PREFIX = "🤖 autodev:"
_URL_RE = re.compile(r"https?://[^\s)>\]]+")


class JiraError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def adf_to_text(node: Any) -> str:
    """Flatten an Atlassian Document Format tree into readable markdown-ish text."""
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        return "".join(adf_to_text(n) for n in node)
    if not isinstance(node, dict):
        return ""
    kind = node.get("type")
    attrs = node.get("attrs") or {}
    if kind == "text":
        return str(node.get("text", ""))
    if kind == "hardBreak":
        return "\n"
    if kind in {"mention", "emoji", "status"}:
        return str(attrs.get("text") or attrs.get("shortName") or "")
    if kind in {"inlineCard", "blockCard"}:
        return str(attrs.get("url", ""))
    inner = adf_to_text(node.get("content") or [])
    if kind == "paragraph":
        return inner + "\n\n"
    if kind == "heading":
        return "#" * int(attrs.get("level", 1)) + " " + inner + "\n\n"
    if kind == "codeBlock":
        return f"```{attrs.get('language', '')}\n{inner}\n```\n\n"
    if kind == "listItem":
        return "- " + inner.strip().replace("\n\n", "\n") + "\n"
    if kind in {"bulletList", "orderedList"}:
        return inner + "\n"
    if kind == "blockquote":
        return "> " + inner.strip() + "\n\n"
    if kind == "rule":
        return "---\n\n"
    if kind == "tableRow":
        return "| " + " | ".join(adf_to_text(c).strip() for c in node.get("content") or []) + " |\n"
    if kind == "table":
        return inner + "\n"
    return inner


def text_to_adf(text: str) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    for para in re.split(r"\n{2,}", text.strip()):
        nodes: list[dict[str, Any]] = []
        for i, line in enumerate(para.split("\n")):
            if i:
                nodes.append({"type": "hardBreak"})
            pos = 0
            for match in _URL_RE.finditer(line):
                if match.start() > pos:
                    nodes.append({"type": "text", "text": line[pos : match.start()]})
                url = match.group(0)
                nodes.append(
                    {"type": "text", "text": url, "marks": [{"type": "link", "attrs": {"href": url}}]}
                )
                pos = match.end()
            if pos < len(line):
                nodes.append({"type": "text", "text": line[pos:]})
        content.append({"type": "paragraph", "content": nodes})
    return {"type": "doc", "version": 1, "content": content}


class JiraClient:
    def __init__(
        self,
        base_url: str,
        *,
        token: str,
        email: str | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        register_secrets(token)
        self.base_url = base_url.rstrip("/")
        self.cloud = bool(email)
        self.api = "3" if self.cloud else "2"
        self._sleep = sleep
        headers = {"Accept": "application/json", "Content-Type": "application/json", "User-Agent": "autodev"}
        auth = None
        if email:
            auth = httpx.BasicAuth(email, token)
        else:
            headers["Authorization"] = f"Bearer {token}"
        self._http = httpx.Client(
            base_url=self.base_url, headers=headers, auth=auth, timeout=30.0, transport=transport
        )

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        for attempt in range(4):
            try:
                resp = self._http.request(method, path, **kwargs)
            except httpx.TransportError as exc:
                if attempt == 3:
                    raise JiraError(0, f"{method} {path} failed: {exc}") from exc
                self._sleep(2**attempt)
                continue
            if resp.status_code < 300:
                return resp.json() if resp.content else None
            if attempt < 3 and resp.status_code in (429, 500, 502, 503, 504):
                self._sleep(min(60.0, float(resp.headers.get("retry-after") or 2 ** (attempt + 1))))
                continue
            raise JiraError(
                resp.status_code, f"{method} {path} -> HTTP {resp.status_code}: {resp.text[:500]}"
            )
        raise JiraError(0, f"{method} {path} failed after retries")

    def get_issue(self, key: str) -> dict[str, Any]:
        result: dict[str, Any] = self._request(
            "GET",
            f"/rest/api/{self.api}/issue/{key}",
            params={"fields": "summary,description,labels,comment,issuetype,priority,project"},
        )
        return result

    def add_comment(self, key: str, text: str) -> None:
        body: Any = text_to_adf(text) if self.cloud else text
        self._request("POST", f"/rest/api/{self.api}/issue/{key}/comment", json={"body": body})

    def transition(self, key: str, name: str) -> bool:
        data = self._request("GET", f"/rest/api/{self.api}/issue/{key}/transitions")
        for transition in (data or {}).get("transitions", []):
            if str(transition.get("name", "")).lower() == name.lower():
                self._request(
                    "POST",
                    f"/rest/api/{self.api}/issue/{key}/transitions",
                    json={"transition": {"id": transition["id"]}},
                )
                return True
        log.warning("Jira transition %r not available for %s", name, key)
        return False


def ticket_from_jira(issue: dict[str, Any], base_url: str) -> Ticket:
    fields = issue.get("fields") or {}
    description = fields.get("description")
    body = adf_to_text(description) if isinstance(description, dict | list) else str(description or "")
    comments = []
    for comment in (fields.get("comment") or {}).get("comments", []):
        raw = comment.get("body")
        text = adf_to_text(raw) if isinstance(raw, dict | list) else str(raw or "")
        if text.strip() and not text.strip().startswith(COMMENT_PREFIX):
            author = (comment.get("author") or {}).get("displayName", "unknown")
            comments.append(f"{author}: {text.strip()}")
    key = issue["key"]
    return Ticket(
        key=key,
        title=fields.get("summary") or key,
        body=re.sub(r"\n{3,}", "\n\n", body).strip(),
        source="jira",
        url=f"{base_url.rstrip('/')}/browse/{key}",
        labels=list(fields.get("labels") or []),
        comments=comments[-15:],
    )


def fetch_jira_ticket(client: JiraClient, key: str) -> Ticket:
    return ticket_from_jira(client.get_issue(key), client.base_url)


class JiraNotifier:
    def __init__(self, client: JiraClient, review_transition: str | None = None) -> None:
        self.client = client
        self.review_transition = review_transition

    def notify(self, ticket: Ticket, message: str) -> None:
        if ticket.source != "jira":
            return
        self.client.add_comment(ticket.key, f"{COMMENT_PREFIX} {message}")
        if self.review_transition and message.startswith("✅"):
            self.client.transition(ticket.key, self.review_transition)
