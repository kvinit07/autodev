"""Composition root: builds tickets, LLMs, publishers and notifiers from settings."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from autodev.config import ConfigError, Settings
from autodev.integrations.github import GitHubClient, GitHubIssueNotifier, GitHubPublisher, fetch_issue_ticket
from autodev.integrations.jira import JiraClient, JiraNotifier, fetch_jira_ticket
from autodev.llm import create_llm
from autodev.llm.base import LLM
from autodev.models import Ticket
from autodev.pipeline import Notifier, Pipeline
from autodev.security import register_secrets

log = logging.getLogger(__name__)


class CompositeNotifier:
    def __init__(self, notifiers: list[Notifier]) -> None:
        self.notifiers = notifiers

    def notify(self, ticket: Ticket, message: str) -> None:
        for notifier in self.notifiers:
            try:
                notifier.notify(ticket, message)
            except Exception as exc:
                log.warning("%s failed: %s", type(notifier).__name__, exc)


def github_client(settings: Settings) -> GitHubClient:
    token = settings.github_token_value()
    if not token:
        raise ConfigError("a GitHub token is required (GITHUB_TOKEN or AUTODEV_GITHUB_TOKEN)")
    return GitHubClient(token, settings.github_api_url)


def jira_client(settings: Settings) -> JiraClient | None:
    token = settings.jira_token_value()
    if not (settings.jira_base_url and token):
        return None
    return JiraClient(settings.jira_base_url, token=token, email=settings.jira_email)


def resolve_ticket(
    settings: Settings,
    *,
    repo: str | None = None,
    issue: int | None = None,
    jira: str | None = None,
    task: str | None = None,
    task_file: str | None = None,
    github: GitHubClient | None = None,
) -> Ticket:
    if issue is not None:
        if not repo:
            raise ConfigError("a GitHub repository (owner/name) is required to fetch an issue")
        return fetch_issue_ticket(github or github_client(settings), repo, issue)
    if jira:
        client = jira_client(settings)
        if client is None:
            raise ConfigError("Jira is not configured: set AUTODEV_JIRA_BASE_URL and AUTODEV_JIRA_API_TOKEN")
        return fetch_jira_ticket(client, jira.strip().upper())
    text = Path(task_file).read_text(encoding="utf-8") if task_file else task
    if not text or not text.strip():
        raise ConfigError("provide an issue, a Jira key, a task description or a task file")
    title, _, body = text.strip().partition("\n")
    title = title.lstrip("# ").strip()[:120] or "Task"
    key = "TASK-" + hashlib.sha1(text.encode(), usedforsecurity=False).hexdigest()[:6].upper()
    return Ticket(key=key, title=title, body=body.strip() or title, source="local", repo=repo)


def build_notifier(settings: Settings, github: GitHubClient | None, repo: str | None) -> CompositeNotifier:
    notifiers: list[Notifier] = []
    if github is not None and repo:
        notifiers.append(GitHubIssueNotifier(github, repo))
    jira = jira_client(settings)
    if jira is not None:
        notifiers.append(JiraNotifier(jira, settings.jira_review_transition))
    return CompositeNotifier(notifiers)


def build_pipeline(
    settings: Settings,
    *,
    repo: str | None,
    publish: bool,
    github: GitHubClient | None = None,
    notifier: Notifier | None = None,
    llm: LLM | None = None,
) -> Pipeline:
    register_secrets(*settings.secret_values())
    llm = llm or create_llm(settings)
    review_llm = create_llm(settings, review=True) if settings.review_model else None
    publisher = None
    if publish:
        token = settings.github_token_value()
        if not (token and repo):
            raise ConfigError("publishing requires a GitHub token and a GitHub repository (owner/name)")
        github = github or GitHubClient(token, settings.github_api_url)
        publisher = GitHubPublisher(
            github, repo, token=token, base_branch=settings.base_branch, branch_prefix=settings.branch_prefix
        )
        notifier = notifier or build_notifier(settings, github, repo)
    return Pipeline(
        settings=settings,
        llm=llm,
        review_llm=review_llm,
        publisher=publisher,
        notifier=notifier,
        repo_name=repo or "",
    )
