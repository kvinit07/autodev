import json
from pathlib import Path

from autodev.llm.base import Message
from autodev.llm.scripted import ScriptedLLM, reply, reply_json, tool_call, tool_calls
from autodev.models import RunStatus, Ticket
from autodev.pipeline import Pipeline
from autodev.repo.git import GitRepo
from tests.conftest import make_repo

FILES = {
    "pyproject.toml": '[tool.pytest.ini_options]\npythonpath = ["."]\n',
    "calc.py": 'def add(a, b):\n    """Add two numbers."""\n    return a - b\n',
    "tests/test_calc.py": "from calc import add\n\n\ndef test_add_zero():\n    assert add(0, 0) == 0\n",
    ".github/workflows/ci.yml": "name: ci\n",
}
TICKET = Ticket(
    key="CALC-1", title="add() returns the difference", body="`add(2, 3)` returns -1; it must return 5."
)
PLAN = {
    "summary": "Fix add() to return the sum.",
    "acceptance_criteria": ["add(2, 3) == 5", "regression test added"],
    "relevant_files": ["calc.py", "tests/test_calc.py"],
    "steps": ["Add a failing test", "Fix add()"],
    "tests": ["test_add_positive"],
    "test_command": None,
    "risk": "low",
    "clarification_needed": False,
    "questions": [],
}
ADD_TEST = {
    "path": "tests/test_calc.py",
    "old_str": "def test_add_zero():\n    assert add(0, 0) == 0\n",
    "new_str": "def test_add_zero():\n    assert add(0, 0) == 0\n\n\ndef test_add_positive():\n    assert add(2, 3) == 5\n",
}


class FakePublisher:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def publish(self, *, git, branch, title, body, draft):
        self.calls.append(
            {"branch": branch, "title": title, "body": body, "draft": draft, "head": git.head_sha()}
        )
        return "https://github.com/acme/calc/pull/1"


class FakeNotifier:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def notify(self, ticket, message):
        self.messages.append(message)


def pipeline(settings, script, **kwargs):
    llm = ScriptedLLM(script)
    publisher, notifier = FakePublisher(), FakeNotifier()
    return Pipeline(
        settings=settings, llm=llm, publisher=publisher, notifier=notifier, repo_name="acme/calc", **kwargs
    ), llm


def expect_fix_prompt(messages: list[Message], tools) -> Message:
    prompt = messages[-1]
    assert prompt.role == "user" and "Verification failed" in (prompt.content or "")
    assert "test_add_positive" in (prompt.content or "")
    return tool_call("edit_file", path="calc.py", old_str="return a * b", new_str="return a + b")


def test_full_run_plan_implement_fix_review_publish(tmp_path, settings):
    repo = make_repo(tmp_path / "repo", FILES)
    script = [
        reply_json(PLAN),
        tool_call("search_code", query="add numbers"),
        tool_call("read_file", path="calc.py"),
        tool_calls(
            ("edit_file", ADD_TEST),
            ("edit_file", {"path": "calc.py", "old_str": "return a - b", "new_str": "return a * b"}),
        ),
        tool_call("finish", summary="Fixed add"),
        expect_fix_prompt,
        tool_call("finish", summary="add() now returns the sum; added a regression test."),
        reply_json(
            {
                "verdict": "approve",
                "summary": "LGTM",
                "issues": [{"severity": "minor", "file": "calc.py", "comment": "add type hints"}],
            }
        ),
    ]
    pipe, llm = pipeline(settings, script)
    report = pipe.run(TICKET, repo)

    assert report.status == RunStatus.succeeded, report.error
    assert llm.remaining == 0
    assert report.pr_url == "https://github.com/acme/calc/pull/1"
    assert report.metrics.fix_iterations == 1 and report.metrics.review_rounds == 1
    assert report.metrics.llm_calls == 8 and report.metrics.tool_calls == 7
    assert sorted(report.changed_files) == ["calc.py", "tests/test_calc.py"]
    assert report.tests and report.tests["passed"] and report.baseline

    git = GitRepo(repo)
    assert git.current_branch() == "autodev/calc-1-add-returns-the-difference"
    assert not git.is_dirty()
    assert "return a + b" in (repo / "calc.py").read_text()
    assert "Refs: CALC-1" in git.git("log", "-1", "--format=%B")

    published = pipe.publisher.calls[0]
    assert published["draft"] is False and published["title"] == "[CALC-1] add() returns the difference"
    assert "Self-review: **approve**" in published["body"] and "add type hints" in published["body"]
    assert published["head"] == report.commit_sha
    assert pipe.notifier.messages[-1].startswith("✅")

    purposes = [r["purpose"] for r in llm.requests]
    assert purposes == ["plan", *["agent"] * 6, "review"]
    run_dir = settings.data_dir / "runs" / report.run_id
    assert {p.name for p in run_dir.iterdir()} >= {
        "trace.jsonl",
        "report.json",
        "transcript.json",
        "changes.patch",
    }
    kinds = {json.loads(line)["kind"] for line in (run_dir / "trace.jsonl").read_text().splitlines()}
    assert {"run.start", "llm", "tool", "verify", "review", "run.end"} <= kinds
    memory = [json.loads(line) for line in (settings.data_dir / "memory.jsonl").read_text().splitlines()]
    assert memory[-1]["ticket_key"] == "CALC-1" and "fix iteration" in memory[-1]["lesson"]


def test_ambiguous_ticket_asks_for_clarification(tmp_path, settings):
    repo = make_repo(tmp_path / "repo", FILES)
    plan = {**PLAN, "clarification_needed": True, "questions": ["Should add() accept strings?"]}
    pipe, _ = pipeline(settings, [reply_json(plan)])
    report = pipe.run(TICKET, repo)
    assert report.status == RunStatus.needs_info
    assert report.questions == ["Should add() accept strings?"]
    assert pipe.publisher.calls == [] and pipe.notifier.messages[0].startswith("❓")
    assert GitRepo(repo).git("log", "--oneline").count("\n") == 1


def test_no_changes_is_reported(tmp_path, settings):
    repo = make_repo(tmp_path / "repo", FILES)
    pipe, _ = pipeline(
        settings, [reply_json(PLAN), tool_call("finish", summary="Nothing to do: already correct.")]
    )
    report = pipe.run(TICKET, repo)
    assert report.status == RunStatus.no_changes and pipe.publisher.calls == []
    assert report.summary == "Nothing to do: already correct."


def test_step_budget_exhaustion_publishes_a_draft(tmp_path, settings):
    repo = make_repo(tmp_path / "repo", FILES)
    settings = settings.model_copy(update={"max_steps": 1, "self_review": False})
    script = [
        reply_json(PLAN),
        tool_calls(
            ("edit_file", ADD_TEST),
            ("edit_file", {"path": "calc.py", "old_str": "return a - b", "new_str": "return a * b"}),
        ),
    ]
    pipe, _ = pipeline(settings, script)
    report = pipe.run(TICKET, repo)
    assert report.status == RunStatus.partial
    assert pipe.publisher.calls[0]["draft"] is True
    assert "Failing output" in pipe.publisher.calls[0]["body"]
    assert pipe.notifier.messages[-1].startswith("🟡")


def test_guardrails_revert_protected_paths_and_block_secrets(tmp_path, settings):
    repo = make_repo(tmp_path / "repo", FILES)
    settings = settings.model_copy(update={"self_review": False})
    script = [
        reply_json(PLAN),
        tool_calls(
            ("run_command", {"command": "echo 'on: push' >> .github/workflows/ci.yml"}),
            ("edit_file", {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"}),
        ),
        tool_call("finish", summary="fixed"),
    ]
    pipe, _ = pipeline(settings, script)
    report = pipe.run(TICKET, repo)
    assert report.status == RunStatus.succeeded
    assert report.changed_files == ["calc.py"]
    assert any("protected" in w for w in report.warnings)
    assert (repo / ".github/workflows/ci.yml").read_text() == "name: ci\n"

    leaky = make_repo(tmp_path / "leaky", FILES)
    secret = "ghp_" + "Z" * 36
    script = [
        reply_json(PLAN),
        tool_call("write_file", path="settings.py", content=f"TOKEN = '{secret}'\n"),
        tool_call("finish", summary="added settings"),
    ]
    pipe, _ = pipeline(settings, script)
    report = pipe.run(TICKET, leaky)
    assert report.status == RunStatus.failed and "secrets" in (report.error or "")
    assert pipe.publisher.calls == [] and pipe.notifier.messages[-1].startswith("❌")


def test_dirty_working_tree_is_refused(tmp_path, settings):
    repo = make_repo(tmp_path / "repo", FILES)
    (repo / "calc.py").write_text("# local edit\n")
    pipe, llm = pipeline(settings, [reply("unused")])
    report = pipe.run(TICKET, repo)
    assert report.status == RunStatus.failed and "uncommitted" in (report.error or "")
    assert llm.requests == []


def test_memory_hints_reach_the_planner(tmp_path, settings):
    repo = make_repo(tmp_path / "repo", FILES)
    settings.data_dir.mkdir(parents=True)
    (settings.data_dir / "memory.jsonl").write_text(
        json.dumps({"ticket_key": "CALC-0", "title": "add() returned the difference instead of the sum", "status": "succeeded",
                    "files": ["calc.py"], "summary": "fixed add sum", "lesson": "run tests/test_calc.py"}) + "\n"
    )  # fmt: skip

    def plan_step(messages, tools):
        assert "Lessons from similar past tasks" in (messages[-1].content or "")
        return reply_json({**PLAN, "clarification_needed": True, "questions": ["stop here"]})

    pipe, _ = pipeline(settings, [plan_step])
    assert pipe.run(TICKET, Path(repo)).status == RunStatus.needs_info
