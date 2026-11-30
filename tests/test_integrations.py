import json
import subprocess

import httpx
import pytest

from autodev.config import Settings
from autodev.factory import resolve_ticket
from autodev.integrations.action import parse_event
from autodev.integrations.github import GitHubClient, GitHubPublisher, PublishError, ticket_from_issue
from autodev.integrations.jira import JiraClient, adf_to_text, text_to_adf, ticket_from_jira
from autodev.repo.git import GitRepo, parse_github_repo
from tests.conftest import make_repo

ADF = {
    "type": "doc",
    "version": 1,
    "content": [
        {"type": "heading", "attrs": {"level": 2}, "content": [{"type": "text", "text": "Bug"}]},
        {
            "type": "paragraph",
            "content": [
                {"type": "text", "text": "Login fails"},
                {"type": "hardBreak"},
                {"type": "text", "text": "on Safari"},
            ],
        },
        {
            "type": "bulletList",
            "content": [
                {
                    "type": "listItem",
                    "content": [{"type": "paragraph", "content": [{"type": "text", "text": "step one"}]}],
                }
            ],
        },
        {
            "type": "codeBlock",
            "attrs": {"language": "python"},
            "content": [{"type": "text", "text": "login()"}],
        },
    ],
}


def test_adf_round_trips_to_text():
    text = adf_to_text(ADF)
    assert (
        "## Bug" in text
        and "Login fails\non Safari" in text
        and "- step one" in text
        and "```python\nlogin()\n```" in text
    )
    doc = text_to_adf("Opened https://github.com/o/r/pull/1\n\nThanks")
    link = doc["content"][0]["content"][1]
    assert link["marks"][0]["attrs"]["href"] == "https://github.com/o/r/pull/1"
    assert adf_to_text(doc).strip() == "Opened https://github.com/o/r/pull/1\n\nThanks"


def test_jira_ticket_mapping_and_cloud_comment():
    issue = {
        "key": "PROJ-7",
        "fields": {
            "summary": "Fix login",
            "description": ADF,
            "labels": ["autodev"],
            "comment": {"comments": [
                {"author": {"displayName": "Ann"}, "body": "Repro on iOS too"},
                {"author": {"displayName": "Bot"}, "body": "🤖 autodev: working on it"},
            ]},
        },
    }  # fmt: skip
    ticket = ticket_from_jira(issue, "https://acme.atlassian.net")
    assert ticket.key == "PROJ-7" and ticket.url == "https://acme.atlassian.net/browse/PROJ-7"
    assert ticket.comments == ["Ann: Repro on iOS too"]

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(201, json={})

    client = JiraClient(
        "https://acme.atlassian.net",
        token="jira-token-123",
        email="me@acme.com",
        transport=httpx.MockTransport(handler),
    )
    client.add_comment("PROJ-7", "Done: https://x.y/1")
    assert seen[0].url.path == "/rest/api/3/issue/PROJ-7/comment"
    assert seen[0].headers["authorization"].startswith("Basic ")
    assert json.loads(seen[0].content)["body"]["type"] == "doc"


def test_github_issue_mapping_strips_noise():
    issue = {
        "number": 12,
        "title": "Crash",
        "body": "Steps<!-- template -->",
        "html_url": "u",
        "labels": [{"name": "bug"}],
    }
    comments = [
        {"user": {"login": "dev", "type": "User"}, "body": "Happens on save"},
        {"user": {"login": "bot", "type": "Bot"}, "body": "beep"},
        {"user": {"login": "x", "type": "User"}, "body": "🤖 working <!-- autodev -->"},
    ]
    ticket = ticket_from_issue("o/r", issue, comments)
    assert ticket.key == "#12" and ticket.body == "Steps" and ticket.labels == ["bug"]
    assert ticket.comments == ["@dev: Happens on save"]


def test_create_pr_falls_back_when_drafts_are_unsupported():
    posted: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        posted.append(body)
        if body["draft"]:
            return httpx.Response(
                422, json={"message": "Draft pull requests are not supported in this repository."}
            )
        return httpx.Response(201, json={"number": 3, "html_url": "https://github.com/o/r/pull/3"})

    client = GitHubClient("ghs_testtoken", transport=httpx.MockTransport(handler), sleep=lambda s: None)
    pr = client.create_pr("o/r", title="t", head="autodev/x", base="main", body="b", draft=True)
    assert pr["number"] == 3 and [p["draft"] for p in posted] == [True, False]


def test_publisher_pushes_branch_and_opens_pr(tmp_path):
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True)
    repo = make_repo(tmp_path / "repo", {"a.txt": "a\n"})
    git = GitRepo(repo)
    git.git("remote", "add", "origin", str(bare))
    git.checkout_branch("autodev/fix-1")
    (repo / "a.txt").write_text("b\n")
    git.commit_all("change", author_name="bot", author_email="bot@x")

    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path == "/repos/o/r":
            return httpx.Response(200, json={"default_branch": "main"})
        if request.method == "GET":
            return httpx.Response(200, json=[])
        if request.url.path.endswith("/labels"):
            return httpx.Response(200, json=[])
        return httpx.Response(201, json={"number": 9, "html_url": "https://github.com/o/r/pull/9"})

    client = GitHubClient("ghs_testtoken", transport=httpx.MockTransport(handler), sleep=lambda s: None)
    publisher = GitHubPublisher(client, "o/r", token="ghs_testtoken")
    url = publisher.publish(git=git, branch="autodev/fix-1", title="t", body="b", draft=False)
    assert url == "https://github.com/o/r/pull/9"
    pushed = subprocess.run(
        ["git", "--git-dir", str(bare), "rev-parse", "refs/heads/autodev/fix-1"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert pushed.stdout.strip() == git.head_sha()
    assert ("POST", "/repos/o/r/pulls") in requests
    with pytest.raises(PublishError):
        publisher.publish(git=git, branch="main", title="t", body="b", draft=False)


@pytest.mark.parametrize(
    ("event_name", "event", "expected"),
    [
        ("issues", {"action": "labeled", "label": {"name": "autodev"}, "issue": {"number": 4}}, 4),
        ("issues", {"action": "labeled", "label": {"name": "bug"}, "issue": {"number": 4}}, None),
        ("issues", {"action": "opened", "issue": {"number": 4}}, None),
        (
            "issue_comment",
            {
                "action": "created",
                "comment": {"body": "/autodev", "author_association": "NONE"},
                "issue": {"number": 5},
            },
            None,
        ),
        (
            "issue_comment",
            {
                "action": "created",
                "comment": {"body": "/autodev", "author_association": "MEMBER"},
                "issue": {"number": 5, "pull_request": {}},
            },
            None,
        ),
        (
            "issue_comment",
            {
                "action": "created",
                "comment": {"body": "please /autodev", "author_association": "OWNER"},
                "issue": {"number": 5},
            },
            None,
        ),
        ("workflow_dispatch", {"inputs": {"issue": "#12"}}, 12),
        ("workflow_dispatch", {"inputs": {}}, None),
        ("push", {}, None),
    ],
)
def test_parse_event(event_name, event, expected):
    trigger, reason = parse_event(event_name, event, Settings(_env_file=None))
    assert (trigger.issue if trigger else None) == expected
    assert bool(reason) == (trigger is None)


def test_comment_command_carries_instructions_and_jira_dispatch():
    settings = Settings(_env_file=None)
    event = {
        "action": "created",
        "comment": {
            "body": "/autodev use the v2 API",
            "author_association": "COLLABORATOR",
            "user": {"login": "ann"},
        },
        "issue": {"number": 8},
    }
    trigger, _ = parse_event("issue_comment", event, settings)
    assert (
        trigger and trigger.issue == 8 and trigger.instructions == "use the v2 API" and trigger.actor == "ann"
    )
    trigger, _ = parse_event("workflow_dispatch", {"inputs": {"jira": "PROJ-9", "run_id": "run-1"}}, settings)
    assert trigger and trigger.jira == "PROJ-9" and trigger.run_id == "run-1"


def test_local_task_ticket_and_repo_url_parsing(settings):
    ticket = resolve_ticket(settings, task="# Add caching\nCache the results of fetch_user for 5 minutes.")
    assert ticket.title == "Add caching" and ticket.key.startswith("TASK-") and "5 minutes" in ticket.body
    assert parse_github_repo("git@github.com:acme/widgets.git") == "acme/widgets"
    assert parse_github_repo("https://x-access-token:abc@github.com/acme/widgets") == "acme/widgets"
    assert parse_github_repo("https://gitlab.com/acme/widgets.git") is None
