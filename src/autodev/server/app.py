"""FastAPI control plane: HMAC-verified GitHub/Jira webhooks, a token-protected REST API and a dashboard.

Run with:  uvicorn --factory autodev.server.app:create_app
"""

from __future__ import annotations

import hashlib
import hmac
import html
import json
import logging
import time
from typing import Any

from fastapi import Body, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from autodev import __version__
from autodev.config import Settings, secret_value
from autodev.integrations.action import parse_event
from autodev.security import redact, register_secrets
from autodev.server.dispatch import Dispatcher, Job, make_dispatcher
from autodev.server.store import RunStore
from autodev.utils import new_run_id

log = logging.getLogger(__name__)


def verify_signature(secret: str, body: bytes, header: str | None) -> bool:
    if not header or not header.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header.strip())


def github_event_to_job(event: str, payload: dict[str, Any], settings: Settings) -> tuple[Job | None, str]:
    repo = (payload.get("repository") or {}).get("full_name")
    if not repo:
        return None, "payload has no repository"
    trigger, reason = parse_event(event, payload, settings)
    if trigger is None or not trigger.issue:
        return None, reason or "no issue in event"
    return Job(new_run_id(), repo, "github", issue=trigger.issue, instructions=trigger.instructions), ""


def jira_event_to_job(payload: dict[str, Any], settings: Settings) -> tuple[Job | None, str]:
    issue = payload.get("issue") or {}
    key = issue.get("key")
    if not key:
        return None, "payload has no issue"
    fields = issue.get("fields") or {}
    labels: list[str] = list(fields.get("labels") or [])
    label = settings.trigger_label
    if label not in labels:
        return None, f"issue does not carry the '{label}' label"
    event = payload.get("webhookEvent", "")
    if event == "jira:issue_updated":
        items = (payload.get("changelog") or {}).get("items") or []
        newly_added = any(
            item.get("field") == "labels"
            and label in str(item.get("toString") or "").split()
            and label not in str(item.get("fromString") or "").split()
            for item in items
        )
        if not newly_added:
            return None, "the trigger label was not added in this update"
    elif event != "jira:issue_created":
        return None, f"ignored Jira event '{event}'"
    project = (fields.get("project") or {}).get("key") or key.split("-")[0]
    repo = settings.jira_repo_map.get(project) or next(
        (lbl[5:] for lbl in labels if lbl.startswith("repo:")), None
    )
    if not repo:
        return None, f"no GitHub repository mapped for Jira project {project} (AUTODEV_JIRA_REPO_MAP)"
    return Job(new_run_id(), repo, "jira", jira=key), ""


class RunRequest(BaseModel):
    repo: str = Field(pattern=r"^[\w.-]+/[\w.-]+$")
    issue: int | None = None
    jira: str | None = None
    task: str | None = Field(default=None, max_length=20_000)


_STATUS_COLORS = {
    "succeeded": "#1a7f37", "partial": "#9a6700", "failed": "#cf222e", "needs_info": "#8250df",
    "no_changes": "#57606a", "running": "#0969da", "dispatched": "#0969da", "queued": "#57606a",
}  # fmt: skip


def render_dashboard(rows: list[dict[str, Any]]) -> str:
    def cell(value: Any) -> str:
        return html.escape(str(value if value is not None else ""))

    body = []
    for r in rows:
        status = str(r.get("status") or "")
        color = _STATUS_COLORS.get(status, "#57606a")
        pr = r.get("pr_url") or ""
        pr_link = f'<a href="{cell(pr)}">PR</a>' if str(pr).startswith("https://") else ""
        metrics = r.get("metrics") or {}
        tokens = int(metrics.get("prompt_tokens", 0)) + int(metrics.get("completion_tokens", 0))
        created = time.strftime("%Y-%m-%d %H:%M", time.gmtime(r.get("created_at") or 0))
        body.append(
            f"<tr><td><code>{cell(r['id'])}</code></td><td>{cell(r.get('repo'))}</td><td>{cell(r.get('ticket_key'))}</td>"
            f'<td><span class="badge" style="background:{color}">{cell(status)}</span></td><td>{pr_link}</td>'
            f"<td>{tokens:,}</td><td>{cell(metrics.get('duration_s', ''))}</td><td>{created}</td>"
            f"<td>{cell((r.get('error') or '')[:120])}</td></tr>"
        )
    rows_html = "\n".join(body) or '<tr><td colspan="9">No runs yet.</td></tr>'
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>autodev</title>
<meta http-equiv="refresh" content="20"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{{font-family:system-ui,sans-serif;margin:2rem;color:#1f2328}}table{{border-collapse:collapse;width:100%}}
th,td{{text-align:left;padding:.45rem .6rem;border-bottom:1px solid #d0d7de;font-size:.9rem}}
.badge{{color:#fff;border-radius:1rem;padding:.1rem .6rem;font-size:.8rem}}</style></head>
<body><h1>autodev <small style="font-weight:400;color:#57606a">v{__version__}</small></h1>
<table><thead><tr><th>Run</th><th>Repo</th><th>Ticket</th><th>Status</th><th>PR</th><th>Tokens</th>
<th>Duration (s)</th><th>Created (UTC)</th><th>Error</th></tr></thead><tbody>{rows_html}</tbody></table></body></html>"""


def create_app(
    settings: Settings | None = None, *, store: RunStore | None = None, dispatcher: Dispatcher | None = None
) -> FastAPI:
    settings = settings or Settings()
    register_secrets(*settings.secret_values())
    store = store or RunStore(settings.database_url)
    dispatcher = dispatcher or make_dispatcher(settings, store)
    app = FastAPI(title="autodev control plane", version=__version__)
    app.state.settings, app.state.store, app.state.dispatcher = settings, store, dispatcher

    def require_token(authorization: str | None) -> None:
        token = secret_value(settings.api_token)
        if not token:
            raise HTTPException(503, "AUTODEV_API_TOKEN is not configured")
        supplied = (authorization or "").removeprefix("Bearer ").strip()
        if not supplied or not hmac.compare_digest(supplied, token):
            raise HTTPException(401, "invalid or missing bearer token")

    def accept(job: Job) -> dict[str, str]:
        store.create(job.run_id, ticket_key=job.ticket_key, repo=job.repo, source=job.source)
        try:
            dispatcher.dispatch(job)
        except Exception as exc:
            error = redact(f"{type(exc).__name__}: {exc}")
            store.update(job.run_id, status="failed", error=error[:2000])
            log.warning("dispatch of %s failed: %s", job.run_id, error)
            raise HTTPException(502, f"dispatch failed: {error[:300]}") from exc
        return {"status": "accepted", "run_id": job.run_id}

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return render_dashboard(store.list(100))

    @app.get("/api/runs")
    def list_runs(limit: int = Query(50, ge=1, le=500)) -> list[dict[str, Any]]:
        return store.list(limit)

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        run = store.get(run_id)
        if run is None:
            raise HTTPException(404, "run not found")
        return run

    @app.post("/api/runs", status_code=202)
    def create_run(req: RunRequest, authorization: str | None = Header(default=None)) -> dict[str, str]:
        require_token(authorization)
        if not (req.issue or req.jira or req.task):
            raise HTTPException(422, "provide one of: issue, jira, task")
        return accept(Job(new_run_id(), req.repo, "api", issue=req.issue, jira=req.jira, task=req.task))

    @app.post("/api/runs/{run_id}/report")
    def report_run(
        run_id: str, payload: dict[str, Any] = Body(...), authorization: str | None = Header(default=None)
    ) -> dict[str, str]:
        require_token(authorization)
        store.upsert(
            run_id,
            ticket_key=payload.get("ticket_key", ""),
            repo=payload.get("repo", ""),
            source="action",
            status=payload.get("status"),
            pr_url=payload.get("pr_url"),
            summary=str(payload.get("summary") or "")[:4000],
            error=payload.get("error"),
            metrics=payload.get("metrics") or {},
        )
        return {"status": "ok"}

    @app.post("/webhooks/github")
    async def github_webhook(request: Request) -> dict[str, str]:
        secret = secret_value(settings.github_webhook_secret)
        if not secret:
            raise HTTPException(503, "AUTODEV_GITHUB_WEBHOOK_SECRET is not configured")
        body = await request.body()
        if not verify_signature(secret, body, request.headers.get("X-Hub-Signature-256")):
            raise HTTPException(401, "invalid signature")
        event = request.headers.get("X-GitHub-Event", "")
        if event == "ping":
            return {"status": "pong"}
        delivery = request.headers.get("X-GitHub-Delivery")
        if delivery is not None:
            duplicate: bool = await run_in_threadpool(store.seen_delivery, str(delivery))
            if duplicate:
                return {"status": "duplicate"}
        try:
            payload = json.loads(body or b"{}")
        except json.JSONDecodeError as exc:
            raise HTTPException(400, "invalid JSON") from exc
        job, reason = github_event_to_job(event, payload, settings)
        if job is None:
            return {"status": "ignored", "reason": reason}
        return await run_in_threadpool(accept, job)

    @app.post("/webhooks/jira")
    async def jira_webhook(request: Request, token: str | None = None) -> dict[str, str]:
        secret = secret_value(settings.jira_webhook_secret)
        if not secret:
            raise HTTPException(503, "AUTODEV_JIRA_WEBHOOK_SECRET is not configured")
        body = await request.body()
        signature = request.headers.get("X-Hub-Signature")
        valid = (
            verify_signature(secret, body, signature)
            if signature
            else bool(token) and hmac.compare_digest(token or "", secret)
        )
        if not valid:
            raise HTTPException(401, "invalid signature or token")
        try:
            payload = json.loads(body or b"{}")
        except json.JSONDecodeError as exc:
            raise HTTPException(400, "invalid JSON") from exc
        job, reason = jira_event_to_job(payload, settings)
        if job is None:
            return {"status": "ignored", "reason": reason}
        return await run_in_threadpool(accept, job)

    return app
