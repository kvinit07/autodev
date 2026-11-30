import json

from autodev.agent.context import ContextManager
from autodev.agent.verify import evaluate, parse_output
from autodev.llm.base import Message, ToolCall, system, user
from autodev.sandbox.base import ExecResult

PYTEST_FAILURE = """\
...F.F
=================================== FAILURES ===================================
___________________________________ test_add ___________________________________

    def test_add():
>       assert add(2, 3) == 5
E       assert -1 == 5

tests/test_calc.py:5: AssertionError
=========================== short test summary info ============================
FAILED tests/test_calc.py::test_add - assert -1 == 5
FAILED tests/test_calc.py::test_mul
========================= 2 failed, 3 passed in 0.12s =========================
"""


def run(output: str, code: int = 1, **kw) -> ExecResult:
    return ExecResult("python -m pytest -q", code, output, 0.1, **kw)


def test_parse_pytest_output():
    failed, summary = parse_output(PYTEST_FAILURE)
    assert failed == ["tests/test_calc.py::test_add", "tests/test_calc.py::test_mul"]
    assert summary == "2 failed, 3 passed in 0.12s"
    report = evaluate(run(PYTEST_FAILURE))
    assert not report.passed and report.excerpt.startswith("=====") and "assert -1 == 5" in report.excerpt


def test_baseline_separates_new_failures_from_pre_existing_ones():
    baseline = evaluate(run("FAILED tests/a.py::test_old\n== 1 failed, 1 passed in 0.1s =="))
    same = evaluate(run("FAILED tests/a.py::test_old\n== 1 failed, 2 passed in 0.1s =="), baseline)
    assert same.passed and "pre-existing" in same.note
    regressed = evaluate(
        run("FAILED tests/a.py::test_old\nFAILED tests/b.py::test_new\n== 2 failed in 0.1s =="), baseline
    )
    assert not regressed.passed and regressed.new_failures == ["tests/b.py::test_new"]


def test_other_runners_and_edge_cases():
    go_failed, _ = parse_output("--- FAIL: TestParse (0.00s)\nFAIL\tgithub.com/x/y\t0.01s\n")
    assert go_failed == ["TestParse"]
    jest_failed, jest_summary = parse_output(
        "  ● Cart › computes total\n\nTests:       1 failed, 4 passed, 5 total\n"
    )
    assert jest_failed == ["Cart › computes total"] and jest_summary == "1 failed, 4 passed, 5 total"
    assert evaluate(run("no tests ran in 0.01s", code=5)).passed
    assert not evaluate(run("", code=-9, timed_out=True)).passed
    assert evaluate(run("== 3 passed in 0.1s ==", code=0)).summary == "3 passed in 0.1s"


def conversation(steps: int) -> list[Message]:
    msgs = [system("S" * 400), user("T" * 4000)]
    for i in range(steps):
        call = ToolCall(f"c{i}", "write_file", json.dumps({"path": f"f{i}.py", "content": "y" * 2000}))
        msgs.append(Message("assistant", tool_calls=[call]))
        msgs.append(Message("tool", content="x" * 3000, tool_call_id=f"c{i}"))
    return msgs


def test_context_compaction_fits_budget_and_preserves_tool_pairs():
    msgs = conversation(30)
    original = [m.to_api() for m in msgs]
    manager = ContextManager(budget_tokens=6_000)
    fitted = manager.fit(msgs, reserve=500, note="Files changed so far: f1.py.")
    assert manager.estimate(fitted) <= 5_500
    assert [m.role for m in fitted[:2]] == ["system", "user"]
    assert "earlier step(s) were removed" in (fitted[1].content or "")
    issued: set[str] = set()
    for m in fitted:
        if m.role == "assistant":
            issued |= {tc.id for tc in m.tool_calls}
        if m.role == "tool":
            assert m.tool_call_id in issued
    assert fitted[-1].content == "x" * 3000  # most recent result untouched
    assert [m.to_api() for m in msgs] == original  # the canonical history is never mutated


def test_context_untouched_when_within_budget():
    msgs = conversation(2)
    assert ContextManager(budget_tokens=100_000).fit(msgs) == msgs
