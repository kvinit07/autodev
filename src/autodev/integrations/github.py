"""GitHub REST client, issue -> ticket mapping, PR publisher and issue notifier."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from typing import Any

import httpx

from autodev.models import Ticket
from autodev.repo.git import GitRepo
from autodev.security import register_secrets

log = logging.getLogger(__name__)

MARKER = "<!-- autodev -->"


class GitHubError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class GitHubClient:
    def __init__(
        self,
        token: str,
        api_url: str = "https://api.github.com",
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        register_secrets(token)
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=api_url.rstrip("/"),
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "autodev",
            },
            timeout=30.0,
            transport=transport,
        )

    def request(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        params: dict[str, Any] | None = None,
        ok: tuple[int, ...] = (200, 201, 204),
    ) -> Any:
        for attempt in range(4):
            try:
                resp = self._http.request(method, path, json=json, params=params)
            except httpx.TransportError as exc:
                if attempt == 3:
                    raise GitHubError(0, f"{method} {path} failed: {exc}") from exc
                self._sleep(2**attempt)
                continue
            if resp.status_code in ok:
                return resp.json() if resp.content else None
            limited = resp.status_code in (403, 429) and (
                "retry-after" in resp.headers or resp.headers.get("x-ratelimit-remaining") == "0"
            )
            if attempt < 3 and (resp.status_code in (500, 502, 503, 504) or limited):
                wait = float(resp.headers.get("retry-after") or 0)
                reset = resp.headers.get("x-ratelimit-reset")
                if not wait and reset and reset.isdigit():
                    wait = max(1.0, int(reset) - time.time())
                self._sleep(min(60.0, wait or 2 ** (attempt + 1)))
                continue
            raise GitHubError(
                resp.status_code, f"{method} {path} -> HTTP {resp.status_code}: {resp.text[:500]}"
            )
        raise GitHubError(0, f"{method} {path} failed after retries")

    # --- issues ------------------------------------------------------------------------------
    def get_issue(self, repo: str, number: int) -> dict[str, Any]:
        result: dict[str, Any] = self.request("GET", f"/repos/{repo}/issues/{number}")
        return result

    def list_issue_comments(self, repo: str, number: int) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self.request(
            "GET", f"/repos/{repo}/issues/{number}/comments", params={"per_page": 100}
        )
        return result

    def comment(self, repo: str, number: int, body: str) -> dict[str, Any]:
        result: dict[str, Any] = self.request(
            "POST", f"/repos/{repo}/issues/{number}/comments", json={"body": f"{body}\n\n{MARKER}"}
        )
        return result

    def add_labels(self, repo: str, number: int, labels: list[str]) -> None:
        self.request("POST", f"/repos/{repo}/issues/{number}/labels", json={"labels": labels})

    # --- repos & pulls -----------------------------------------------------------------------
    def get_repo(self, repo: str) -> dict[str, Any]:
        result: dict[str, Any] = self.request("GET", f"/repos/{repo}")
        return result

    def find_open_pr(self, repo: str, head: str) -> dict[str, Any] | None:
        prs = self.request("GET", f"/repos/{repo}/pulls", params={"head": head, "state": "open"})
        return prs[0] if prs else None

    def create_pr(
        self, repo: str, *, title: str, head: str, base: str, body: str, draft: bool
    ) -> dict[str, Any]:
        payload = {
            "title": title,
            "head": head,
            "base": base,
            "body": body,
            "draft": draft,
            "maintainer_can_modify": True,
        }
        try:
            result: dict[str, Any] = self.request("POST", f"/repos/{repo}/pulls", json=payload)
            return result
        except GitHubError as exc:
            if draft and exc.status == 422 and "draft" in str(exc).lower():
                log.info("draft PRs unsupported for %s; opening a regular PR", repo)
                payload["draft"] = False
                result = self.request("POST", f"/repos/{repo}/pulls", json=payload)
                return result
            raise

    def update_pr(self, repo: str, number: int, **fields: Any) -> dict[str, Any]:
        result: dict[str, Any] = self.request("PATCH", f"/repos/{repo}/pulls/{number}", json=fields)
        return result

    def dispatch_workflow(self, repo: str, workflow: str, ref: str, inputs: dict[str, str]) -> None:
        self.request(
            "POST",
            f"/repos/{repo}/actions/workflows/{workflow}/dispatches",
            json={"ref": ref, "inputs": inputs},
            ok=(204,),
        )


def _is_bot_comment(comment: dict[str, Any]) -> bool:
    user = comment.get("user") or {}
    return user.get("type") == "Bot" or MARKER in (comment.get("body") or "")


def ticket_from_issue(repo: str, issue: dict[str, Any], comments: list[dict[str, Any]]) -> Ticket:
    body = re.sub(r"<!--.*?-->", "", issue.get("body") or "", flags=re.S).strip()
    return Ticket(
        key=f"#{issue['number']}",
        title=issue.get("title") or f"Issue #{issue['number']}",
        body=body,
        source="github",
        url=issue.get("html_url"),
        labels=[lbl["name"] for lbl in issue.get("labels", []) if isinstance(lbl, dict) and "name" in lbl],
        comments=[
            f"@{(c.get('user') or {}).get('login', 'unknown')}: {(c.get('body') or '').strip()}"
            for c in comments
            if not _is_bot_comment(c) and (c.get("body") or "").strip()
        ][-15:],
        number=issue["number"],
        repo=repo,
    )


def fetch_issue_ticket(client: GitHubClient, repo: str, number: int) -> Ticket:
    issue = client.get_issue(repo, number)
    if issue.get("pull_request"):
        raise GitHubError(400, f"#{number} is a pull request, not an issue")
    return ticket_from_issue(repo, issue, client.list_issue_comments(repo, number))


class PublishError(RuntimeError):
    pass


class GitHubPublisher:
    def __init__(
        self,
        client: GitHubClient,
        repo: str,
        *,
        token: str,
        base_branch: str | None = None,
        branch_prefix: str = "autodev/",
        labels: tuple[str, ...] = ("autodev",),
    ) -> None:
        self.client = client
        self.repo = repo
        self.token = token
        self.base_branch = base_branch
        self.branch_prefix = branch_prefix
        self.labels = labels

    def publish(self, *, git: GitRepo, branch: str, title: str, body: str, draft: bool) -> str | None:
        if not branch.startswith(self.branch_prefix):
            raise PublishError(
                f"refusing to push {branch!r}: autodev only pushes '{self.branch_prefix}*' branches"
            )
        base = self.base_branch or self.client.get_repo(self.repo).get("default_branch") or "main"
        if branch == base:
            raise PublishError("refusing to push to the base branch")
        git.push(branch, token=self.token, force=True)
        owner = self.repo.split("/")[0]
        existing = self.client.find_open_pr(self.repo, f"{owner}:{branch}")
        if existing:
            self.client.update_pr(self.repo, existing["number"], title=title, body=body)
            url: str = existing["html_url"]
            return url
        pr = self.client.create_pr(self.repo, title=title, head=branch, base=base, body=body, draft=draft)
        if self.labels:
            try:
                self.client.add_labels(self.repo, pr["number"], list(self.labels))
            except GitHubError as exc:
                log.debug("could not label PR: %s", exc)
        url = pr["html_url"]
        return url


class GitHubIssueNotifier:
    def __init__(self, client: GitHubClient, repo: str) -> None:
        self.client = client
        self.repo = repo

    def notify(self, ticket: Ticket, message: str) -> None:
        if ticket.source == "github" and ticket.number:
            self.client.comment(ticket.repo or self.repo, ticket.number, message)
