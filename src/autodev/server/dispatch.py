"""Job dispatchers.

* ``GitHubActionsDispatcher`` (default, $0): triggers the target repository's autodev workflow, so all heavy,
  untrusted work runs on ephemeral GitHub-hosted runners.
* ``InlineDispatcher``: runs jobs in-process on a bounded thread pool (self-hosting; pair with the Docker sandbox).
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from autodev.config import ConfigError, Settings
from autodev.factory import build_pipeline, github_client, resolve_ticket
from autodev.integrations.github import GitHubClient
from autodev.models import RunReport, RunStatus
from autodev.repo.git import GitRepo
from autodev.security import redact
from autodev.server.store import RunStore

log = logging.getLogger(__name__)


@dataclass
class Job:
    run_id: str
    repo: str
    source: str  # github | jira | api
    issue: int | None = None
    jira: str | None = None
    task: str | None = None
    instructions: str = ""

    @property
    def ticket_key(self) -> str:
        if self.issue:
            return f"#{self.issue}"
        return self.jira or (self.task or "task")[:60]


class Dispatcher(Protocol):
    def dispatch(self, job: Job) -> None: ...


class GitHubActionsDispatcher:
    def __init__(
        self, client: GitHubClient, store: RunStore, *, workflow: str, ref: str | None = None
    ) -> None:
        self.client = client
        self.store = store
        self.workflow = workflow
        self.ref = ref

    def dispatch(self, job: Job) -> None:
        inputs = {"run_id": job.run_id}
        if job.issue:
            inputs["issue"] = str(job.issue)
        if job.jira:
            inputs["jira"] = job.jira
        if job.task:
            inputs["task"] = job.task[:4000]
        ref = self.ref or self.client.get_repo(job.repo).get("default_branch") or "main"
        self.client.dispatch_workflow(job.repo, self.workflow, ref, inputs)
        self.store.update(job.run_id, status=RunStatus.dispatched.value)
        log.info("dispatched %s to %s (%s@%s)", job.run_id, job.repo, self.workflow, ref)


class UnconfiguredDispatcher:
    def __init__(self, reason: str) -> None:
        self.reason = reason

    def dispatch(self, job: Job) -> None:
        raise ConfigError(self.reason)


class InlineDispatcher:
    def __init__(
        self,
        settings: Settings,
        store: RunStore,
        *,
        max_workers: int = 1,
        runner: Callable[[Job], RunReport] | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.runner = runner or self._run
        self.pool = ThreadPoolExecutor(max_workers=max(1, max_workers), thread_name_prefix="autodev-run")

    def dispatch(self, job: Job) -> None:
        self.pool.submit(self._safe_run, job)

    def _safe_run(self, job: Job) -> None:
        self.store.update(job.run_id, status=RunStatus.running.value)
        try:
            report = self.runner(job)
            self.store.update(
                job.run_id,
                status=report.status.value,
                pr_url=report.pr_url,
                summary=report.summary[:4000],
                error=report.error,
                metrics=report.metrics.model_dump(),
            )
        except Exception as exc:
            log.exception("inline run %s failed", job.run_id)
            self.store.update(job.run_id, status=RunStatus.failed.value, error=redact(str(exc))[:2000])

    def _run(self, job: Job) -> RunReport:
        client = github_client(self.settings)
        token = self.settings.github_token_value()
        with tempfile.TemporaryDirectory(prefix="autodev-") as tmp:
            dest = Path(tmp) / "repo"
            GitRepo.clone(f"https://github.com/{job.repo}.git", dest, token=token)
            ticket = resolve_ticket(
                self.settings, repo=job.repo, issue=job.issue, jira=job.jira, task=job.task, github=client
            )
            if job.instructions:
                ticket.comments.append(f"Additional instructions: {job.instructions}")
            pipeline = build_pipeline(self.settings, repo=job.repo, publish=True, github=client)
            return pipeline.run(ticket, dest, run_id=job.run_id)

    def shutdown(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


def make_dispatcher(settings: Settings, store: RunStore) -> Dispatcher:
    if settings.dispatch_mode == "inline":
        return InlineDispatcher(settings, store, max_workers=settings.inline_workers)
    if not settings.github_token_value():
        return UnconfiguredDispatcher("AUTODEV_GITHUB_TOKEN is required to dispatch GitHub Actions workflows")
    return GitHubActionsDispatcher(
        github_client(settings), store, workflow=settings.dispatch_workflow, ref=settings.dispatch_ref
    )
