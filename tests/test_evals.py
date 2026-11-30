import pytest

from autodev.evals.runner import builtin_tasks, grade, materialize, run_suite, write_files
from autodev.llm.scripted import ScriptedLLM, reply_json, tool_call
from autodev.sandbox.local import LocalSandbox


@pytest.mark.parametrize("task", builtin_tasks(), ids=lambda t: t.id)
def test_builtin_tasks_are_well_formed(task, tmp_path):
    repo = tmp_path / task.id
    materialize(task, repo)
    assert LocalSandbox(repo).run(task.test_command).ok, "visible tests must pass on the original code"
    assert not grade(task, repo).ok, "hidden tests must fail before the fix"
    write_files(repo, task.solution)
    assert grade(task, repo).ok, "the reference solution must pass the hidden tests"


def test_run_suite_scores_a_scripted_agent(tmp_path, settings):
    task = next(t for t in builtin_tasks() if t.id == "slugify")

    def agent() -> ScriptedLLM:
        return ScriptedLLM(
            [
                reply_json({"summary": "Add slugify", "steps": ["implement"], "clarification_needed": False}),
                tool_call("write_file", path="textutils.py", content=task.solution["textutils.py"]),
                tool_call("finish", summary="Added slugify()"),
                reply_json({"verdict": "approve", "summary": "ok", "issues": []}),
            ]
        )

    summary = run_suite(settings, [task], agent, out_dir=tmp_path / "out")
    assert summary["resolved"] == 1 and summary["resolve_rate"] == 1.0
    assert summary["results"][0]["status"] == "succeeded"
    assert "1/1 resolved" in (tmp_path / "out" / "eval-report.md").read_text()
