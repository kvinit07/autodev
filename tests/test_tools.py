import json

import httpx
import pytest

from autodev.repo.git import GitRepo
from autodev.repo.index import RepoIndex
from autodev.sandbox.local import LocalSandbox
from autodev.security import CommandPolicy, PathGuard, SecurityError
from autodev.tools.builtin import ToolContext, build_registry
from autodev.tools.web import fetch_text, html_to_text
from tests.conftest import make_repo

FILES = {
    "pyproject.toml": '[tool.pytest.ini_options]\npythonpath = ["."]\n',
    "pkg/__init__.py": "",
    "pkg/calc.py": "def add(a, b):\n    return a - b\n\n\ndef mul(a, b):\n    return a * b\n",
    "tests/test_calc.py": "from pkg.calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
    "config.json": '{"a": 1}\n',
    ".github/workflows/ci.yml": "name: ci\n",
}


@pytest.fixture
def env(tmp_path):
    root = make_repo(tmp_path / "repo", FILES)
    git = GitRepo(root)
    ctx = ToolContext(
        root=root,
        git=git,
        base_sha=git.head_sha(),
        index=RepoIndex.build(root),
        sandbox=LocalSandbox(root, default_timeout=60),
        guard=PathGuard(root),
        policy=CommandPolicy(),
        test_command="python -m pytest -q",
        command_timeout=60,
        output_limit=8_000,
        allow_web=False,
    )
    return ctx, build_registry(ctx)


def call(registry, tool, **args):
    return registry.call(tool, json.dumps(args))


def test_read_file_shows_numbered_ranges(env):
    _, reg = env
    result = call(reg, "read_file", path="pkg/calc.py", start_line=2, end_line=2)
    assert not result.is_error
    assert "    2|     return a - b" in result.content
    assert "lines 2-2 of 6" in result.content


def test_edit_file_exact_ambiguous_and_missing(env):
    ctx, reg = env
    calc = ctx.root / "pkg/calc.py"
    assert not call(
        reg, "edit_file", path="pkg/calc.py", old_str="return a - b", new_str="return a + b"
    ).is_error
    assert "return a + b" in calc.read_text() and "pkg/calc.py" in ctx.changed
    ambiguous = call(reg, "edit_file", path="pkg/calc.py", old_str="(a, b)", new_str="(x, y)")
    assert ambiguous.is_error and "matches 2 locations" in ambiguous.content
    missing = call(reg, "edit_file", path="pkg/calc.py", old_str="return a ** b", new_str="return 0")
    assert missing.is_error and "not found" in missing.content and "Closest match" in missing.content


def test_edit_file_tolerates_uniform_indentation_drift(env):
    ctx, reg = env
    result = call(
        reg, "edit_file", path="pkg/calc.py",
        old_str="    def add(a, b):\n        return a - b", new_str="    def add(a, b):\n        return a + b",
    )  # fmt: skip
    assert not result.is_error and "ignoring whitespace" in result.content
    assert (ctx.root / "pkg/calc.py").read_text().startswith("def add(a, b):\n    return a + b\n")


def test_edits_that_break_syntax_are_rejected(env):
    ctx, reg = env
    before = (ctx.root / "pkg/calc.py").read_text()
    result = call(reg, "edit_file", path="pkg/calc.py", old_str="return a - b", new_str="return a -")
    assert result.is_error and "syntax error" in result.content
    assert (ctx.root / "pkg/calc.py").read_text() == before
    bad_json = call(reg, "write_file", path="config.json", content="{bad")
    assert bad_json.is_error and (ctx.root / "config.json").read_text() == '{"a": 1}\n'


def test_write_file_and_path_policies(env):
    ctx, reg = env
    assert not call(reg, "write_file", path="pkg/new.py", content="X = 1").is_error
    assert (ctx.root / "pkg/new.py").read_text() == "X = 1\n"
    protected = call(reg, "write_file", path=".github/workflows/ci.yml", content="hacked")
    assert protected.is_error and "Blocked by policy" in protected.content
    assert "escapes" in call(reg, "read_file", path="../outside.txt").content
    assert call(reg, "read_file", path=".git/config").is_error


def test_run_command_is_policed_and_sandboxed(env):
    _, reg = env
    assert "Blocked by policy" in call(reg, "run_command", command="git push origin main").content
    result = call(reg, "run_command", command="echo hello && exit 3")
    assert "exit code 3" in result.content and "hello" in result.content


def test_run_tests_reports_failures_then_success(env):
    ctx, reg = env
    failing = call(reg, "run_tests")
    assert "Tests FAILED" in failing.content and "test_add" in failing.content
    call(reg, "edit_file", path="pkg/calc.py", old_str="return a - b", new_str="return a + b")
    assert "Tests PASSED" in call(reg, "run_tests").content
    assert ctx.last_tests is not None and ctx.last_tests.passed and ctx.edits_since_tests == 0


def test_navigation_tools(env):
    _, reg = env
    assert "pkg/calc.py" in call(reg, "search_code", query="add numbers").content
    assert "pkg/calc.py:2:" in call(reg, "grep", pattern=r"return a \-", glob="*.py").content
    assert "function add" in call(reg, "find_symbol", name="add").content
    listing = call(reg, "list_files").content
    assert "pkg/calc.py" in listing and ".github/workflows/ci.yml" in listing


def test_git_diff_and_finish(env):
    ctx, reg = env
    call(reg, "edit_file", path="pkg/calc.py", old_str="return a - b", new_str="return a + b")
    assert "+    return a + b" in call(reg, "git_diff").content
    call(reg, "finish", summary="  Fixed add.  ")
    assert ctx.finished and ctx.finish_summary == "Fixed add."


def test_registry_is_lenient_but_validates(env):
    _, reg = env
    assert "unknown tool" in reg.call("nope", "{}").content
    assert "missing required" in reg.call("read_file", "{}").content
    coerced = reg.call("read_file", '{"path": "pkg/calc.py", "start_line": "5", "bogus": 1}')
    assert not coerced.is_error and "lines 5-6" in coerced.content
    fenced = reg.call("read_file", '```json\n{"path": "pkg/calc.py"}\n```')
    assert not fenced.is_error


def test_web_fetch_follows_redirects_and_extracts_text():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/old":
            return httpx.Response(301, headers={"location": "/docs"})
        page = "<html><head><title>x</title><script>evil()</script></head><body><h1>API</h1><p>Use <b>foo()</b></p></body></html>"
        return httpx.Response(200, html=page)

    checked: list[str] = []
    text = fetch_text(
        "https://docs.example.com/old", transport=httpx.MockTransport(handler), url_check=checked.append
    )
    assert "Use foo()" in text and "evil" not in text and "https://docs.example.com/docs" in text
    assert checked == ["https://docs.example.com/old", "https://docs.example.com/docs"]
    assert html_to_text("<ul><li>a</li><li>b</li></ul>") == "- a\n\n- b"


def test_web_fetch_blocks_private_addresses():
    with pytest.raises(SecurityError):
        fetch_text("http://127.0.0.1:8000/admin")
