import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient

from autodev.config import Settings
from autodev.server.app import create_app


class RecordingDispatcher:
    def __init__(self, fail: bool = False) -> None:
        self.jobs: list = []
        self.fail = fail

    def dispatch(self, job) -> None:
        if self.fail:
            raise RuntimeError("GitHub API unavailable")
        self.jobs.append(job)


def make_client(tmp_path, fail: bool = False):
    settings = Settings(
        _env_file=None,
        github_webhook_secret="whsec-123",
        jira_webhook_secret="jirasec-123",
        api_token="api-token-123",
        database_url=f"sqlite:///{tmp_path}/runs.db",
        jira_repo_map={"PROJ": "acme/app"},
    )
    dispatcher = RecordingDispatcher(fail)
    return TestClient(create_app(settings, dispatcher=dispatcher)), dispatcher


def sign(body: bytes, secret: str = "whsec-123") -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def github(client, event: str, payload: dict, delivery: str = "d-1", signature: str | None = None):
    body = json.dumps(payload).encode()
    headers = {
        "X-GitHub-Event": event,
        "X-GitHub-Delivery": delivery,
        "X-Hub-Signature-256": signature or sign(body),
    }
    return client.post("/webhooks/github", content=body, headers=headers)


LABELED = {
    "action": "labeled",
    "label": {"name": "autodev"},
    "issue": {"number": 5},
    "repository": {"full_name": "acme/app"},
    "sender": {"login": "ann"},
}


def test_health_and_dashboard(tmp_path):
    client, _ = make_client(tmp_path)
    assert client.get("/healthz").json()["status"] == "ok"
    assert "No runs yet" in client.get("/").text


def test_github_webhook_signature_is_enforced(tmp_path):
    client, dispatcher = make_client(tmp_path)
    assert github(client, "issues", LABELED, signature="sha256=deadbeef").status_code == 401
    assert dispatcher.jobs == []


def test_labeled_issue_dispatches_once_per_delivery(tmp_path):
    client, dispatcher = make_client(tmp_path)
    first = github(client, "issues", LABELED)
    assert first.status_code == 200 and first.json()["status"] == "accepted"
    assert github(client, "issues", LABELED).json()["status"] == "duplicate"
    assert (
        len(dispatcher.jobs) == 1 and dispatcher.jobs[0].issue == 5 and dispatcher.jobs[0].repo == "acme/app"
    )
    run = client.get(f"/api/runs/{first.json()['run_id']}").json()
    assert run["ticket_key"] == "#5" and run["status"] == "queued"
    assert "acme/app" in client.get("/").text


def test_untrusted_commenters_are_ignored(tmp_path):
    client, dispatcher = make_client(tmp_path)
    payload = {
        "action": "created",
        "comment": {"body": "/autodev", "author_association": "NONE"},
        "issue": {"number": 2},
        "repository": {"full_name": "acme/app"},
    }
    response = github(client, "issue_comment", payload, delivery="d-2")
    assert response.json()["status"] == "ignored" and dispatcher.jobs == []
    assert github(client, "ping", {"zen": "hi"}, delivery="d-3").json() == {"status": "pong"}


def test_jira_webhook(tmp_path):
    client, dispatcher = make_client(tmp_path)
    created = {
        "webhookEvent": "jira:issue_created",
        "issue": {"key": "PROJ-3", "fields": {"labels": ["autodev"], "project": {"key": "PROJ"}}},
    }
    assert client.post("/webhooks/jira?token=wrong", json=created).status_code == 401
    ok = client.post("/webhooks/jira?token=jirasec-123", json=created)
    assert (
        ok.json()["status"] == "accepted"
        and dispatcher.jobs[0].jira == "PROJ-3"
        and dispatcher.jobs[0].repo == "acme/app"
    )

    updated = {
        "webhookEvent": "jira:issue_updated",
        "issue": {"key": "PROJ-4", "fields": {"labels": ["autodev", "ui"], "project": {"key": "PROJ"}}},
        "changelog": {"items": [{"field": "summary", "fromString": "a", "toString": "b"}]},
    }
    assert client.post("/webhooks/jira?token=jirasec-123", json=updated).json()["status"] == "ignored"
    updated["changelog"]["items"].append({"field": "labels", "fromString": "ui", "toString": "autodev ui"})
    body = json.dumps(updated).encode()
    signed = client.post(
        "/webhooks/jira", content=body, headers={"X-Hub-Signature": sign(body, "jirasec-123")}
    )
    assert signed.json()["status"] == "accepted" and dispatcher.jobs[-1].jira == "PROJ-4"

    unmapped = {
        "webhookEvent": "jira:issue_created",
        "issue": {"key": "OPS-1", "fields": {"labels": ["autodev"], "project": {"key": "OPS"}}},
    }
    assert (
        "no GitHub repository"
        in client.post("/webhooks/jira?token=jirasec-123", json=unmapped).json()["reason"]
    )


def test_api_requires_token_and_accepts_reports(tmp_path):
    client, _ = make_client(tmp_path)
    assert client.post("/api/runs", json={"repo": "acme/app", "issue": 1}).status_code == 401
    auth = {"Authorization": "Bearer api-token-123"}
    assert client.post("/api/runs", json={"repo": "acme/app"}, headers=auth).status_code == 422
    assert client.post("/api/runs", json={"repo": "not a repo", "issue": 1}, headers=auth).status_code == 422
    created = client.post(
        "/api/runs", json={"repo": "acme/app", "task": "Add a /version endpoint"}, headers=auth
    )
    assert created.status_code == 202
    run_id = created.json()["run_id"]
    report = {
        "status": "succeeded",
        "pr_url": "https://github.com/acme/app/pull/4",
        "summary": "done",
        "metrics": {"prompt_tokens": 10},
    }
    assert client.post(f"/api/runs/{run_id}/report", json=report, headers=auth).status_code == 200
    run = client.get(f"/api/runs/{run_id}").json()
    assert (
        run["status"] == "succeeded"
        and run["pr_url"].endswith("/4")
        and run["metrics"]["prompt_tokens"] == 10
    )
    assert client.get("/api/runs/unknown").status_code == 404


@pytest.mark.parametrize("fail", [True])
def test_dispatch_failures_mark_the_run_failed(tmp_path, fail):
    client, _ = make_client(tmp_path, fail=fail)
    response = github(client, "issues", LABELED, delivery="d-9")
    assert response.status_code == 502
    runs = client.get("/api/runs").json()
    assert runs[0]["status"] == "failed" and "GitHub API unavailable" in runs[0]["error"]
