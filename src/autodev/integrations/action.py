"""GitHub Actions entrypoint (`autodev action`): turns workflow events into pipeline runs."""

from __future__ import annotations

import json
import logging
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from autodev.config import ConfigError, Settings, secret_value
from autodev.factory import build_notifier, build_pipeline, github_client, resolve_ticket
from autodev.models import RunReport, RunStatus
from autodev.pipeline import OK_STATUSES

log = logging.getLogger(__name__)


@dataclass
class Trigger:
    issue: int | None = None
    jira: str | None = None
    task: str | None = None
    instructions: str = ""
    actor: str = ""
    run_id: str | None = None


def parse_event(event_name: str, event: dict[str, Any], settings: Settings) -> tuple[Trigger | None, str]:
    """Decide whether (and on what) to run. Returns (trigger, reason-if-skipped)."""
    if event_name == "issues":
        label = (event.get("label") or {}).get("name")
        if event.get("action") != "labeled" or label != settings.trigger_label:
            return None, f"issue event is not the '{settings.trigger_label}' label being added"
        issue = event.get("issue") or {}
        return Trigger(issue=issue.get("number"), actor=(event.get("sender") or {}).get("login", "")), ""
    if event_name == "issue_comment":
        comment = event.get("comment") or {}
        body = (comment.get("body") or "").strip()
        if event.get("action") != "created" or not body.startswith(settings.trigger_command):
            return None, f"comment does not start with {settings.trigger_command}"
        if (comment.get("user") or {}).get("type") == "Bot":
            return None, "ignoring bot comments"
        association = comment.get("author_association", "NONE")
        if association not in settings.allowed_associations:
            return None, f"commenter association {association} is not allowed to trigger runs"
        issue = event.get("issue") or {}
        if "pull_request" in issue:
            return None, "commands on pull requests are not supported"
        return Trigger(
            issue=issue.get("number"),
            instructions=body[len(settings.trigger_command) :].strip(),
            actor=(comment.get("user") or {}).get("login", ""),
        ), ""
    if event_name in {"workflow_dispatch", "repository_dispatch"}:
        inputs = event.get("inputs") or event.get("client_payload") or {}
        issue = str(inputs.get("issue") or "").strip().lstrip("#")
        trigger = Trigger(
            issue=int(issue) if issue.isdigit() else None,
            jira=str(inputs.get("jira") or "").strip() or None,
            task=str(inputs.get("task") or "").strip() or None,
            run_id=str(inputs.get("run_id") or "").strip() or None,
            actor=(event.get("sender") or {}).get("login", ""),
        )
        if not (trigger.issue or trigger.jira or trigger.task):
            return None, "workflow inputs contain no issue, jira key or task"
        return trigger, ""
    return None, f"unsupported event '{event_name}'"


def _write_github_file(env_var: str, content: str) -> None:
    path = os.environ.get(env_var)
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(content)


def set_output(name: str, value: str) -> None:
    delimiter = f"EOF_{uuid.uuid4().hex}"
    _write_github_file("GITHUB_OUTPUT", f"{name}<<{delimiter}\n{value}\n{delimiter}\n")


def report_to_server(settings: Settings, report: RunReport) -> None:
    token = secret_value(settings.api_token)
    if not (settings.server_url and token):
        return
    try:
        httpx.post(
            f"{settings.server_url.rstrip('/')}/api/runs/{report.run_id}/report",
            json=report.model_dump(mode="json"),
            headers={"Authorization": f"Bearer {token}"},
            timeout=20,
        ).raise_for_status()
    except httpx.HTTPError as exc:
        log.warning("could not report run to the control plane: %s", exc)


def run_action(settings: Settings) -> int:
    event_name = os.environ.get("GITHUB_EVENT_NAME", "")
    event_path = os.environ.get("GITHUB_EVENT_PATH", "")
    event = (
        json.loads(Path(event_path).read_text(encoding="utf-8"))
        if event_path and Path(event_path).is_file()
        else {}
    )
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    if not repo:
        raise ConfigError("GITHUB_REPOSITORY is not set; `autodev action` must run inside GitHub Actions")
    workspace = Path(os.environ.get("GITHUB_WORKSPACE", ".")).resolve()

    trigger, reason = parse_event(event_name, event, settings)
    if trigger is None:
        log.info("nothing to do: %s", reason)
        set_output("status", "skipped")
        return 0

    client = github_client(settings)
    ticket = resolve_ticket(
        settings, repo=repo, issue=trigger.issue, jira=trigger.jira, task=trigger.task, github=client
    )
    if trigger.instructions:
        ticket.comments.append(f"Additional instructions from @{trigger.actor}: {trigger.instructions}")
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    run_url = f"{server}/{repo}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"
    notifier = build_notifier(settings, client, repo)
    notifier.notify(ticket, f"🤖 autodev is working on this — follow along in the [workflow run]({run_url}).")

    pipeline = build_pipeline(settings, repo=repo, publish=True, github=client, notifier=notifier)
    report = pipeline.run(ticket, workspace, run_id=trigger.run_id)

    _write_github_file("GITHUB_STEP_SUMMARY", report.to_markdown() + "\n")
    set_output("status", report.status.value)
    set_output("pr-url", report.pr_url or "")
    set_output("run-id", report.run_id)
    report_to_server(settings, report)
    return 0 if report.status in OK_STATUSES else 1


__all__ = ["RunStatus", "Trigger", "parse_event", "run_action"]
