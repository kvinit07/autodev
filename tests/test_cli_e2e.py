"""Black-box test: the real CLI and HTTP LLM client against a local OpenAI-compatible server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from autodev.cli import main
from autodev.repo.git import GitRepo
from tests.conftest import make_repo


def completion(content: str | None = None, calls: list[tuple[str, dict]] | None = None) -> dict:
    message: dict = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [
            {"id": f"call_{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
            for i, (n, a) in enumerate(calls)
        ]
    return {
        "choices": [{"message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    }


class FakeOpenAI:
    def __init__(self, script: list[dict]) -> None:
        self.script = list(script)
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), **body})
                payload = json.dumps(
                    outer.script.pop(0) if outer.script else {"error": "script exhausted"}
                ).encode()
                self.send_response(200 if outer.script is not None else 500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"


@pytest.fixture
def fake_llm():
    servers: list[FakeOpenAI] = []

    def start(script: list[dict]) -> FakeOpenAI:
        servers.append(FakeOpenAI(script))
        return servers[-1]

    yield start
    for server in servers:
        server.server.shutdown()


def test_cli_run_end_to_end_over_http(tmp_path, monkeypatch, capsys, fake_llm):
    repo = make_repo(
        tmp_path / "repo",
        {
            "pyproject.toml": '[tool.pytest.ini_options]\npythonpath = ["."]\n',
            "calc.py": "def add(a, b):\n    return a - b\n",
            "tests/test_calc.py": "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        },
    )
    server = fake_llm(
        [
            completion(
                json.dumps({"summary": "fix add", "steps": ["edit calc.py"], "clarification_needed": False})
            ),
            completion(calls=[("read_file", {"path": "calc.py"}), ("grep", {"pattern": "def add"})]),
            completion(
                calls=[
                    ("edit_file", {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"})
                ]
            ),
            completion(calls=[("run_tests", {})]),
            completion(calls=[("finish", {"summary": "add() returns the sum"})]),
            completion(json.dumps({"verdict": "approve", "summary": "correct fix", "issues": []})),
        ]
    )
    monkeypatch.setenv("AUTODEV_PROVIDER", "custom")
    monkeypatch.setenv("AUTODEV_BASE_URL", server.url)
    monkeypatch.setenv("AUTODEV_MODEL", "fake-model")
    monkeypatch.setenv("AUTODEV_API_KEY", "sk-local-test")
    monkeypatch.setenv("AUTODEV_DATA_DIR", str(tmp_path / ".autodev"))
    monkeypatch.setenv("AUTODEV_ALLOW_WEB", "false")

    code = main(["run", "--repo", str(repo), "--task", "Fix add\nadd(2, 3) must return 5", "--json"])

    report = json.loads(capsys.readouterr().out)
    assert code == 0, report
    assert report["status"] == "succeeded" and report["tests"]["passed"] is True
    assert report["metrics"]["llm_calls"] == 6 and report["metrics"]["prompt_tokens"] == 600
    assert GitRepo(repo).current_branch().startswith("autodev/task-")
    assert "return a + b" in (repo / "calc.py").read_text()

    first, agent = server.requests[0], server.requests[1]
    assert first["path"] == "/v1/chat/completions" and first["auth"] == "Bearer sk-local-test"
    assert first["model"] == "fake-model" and first["response_format"] == {"type": "json_object"}
    tool_names = {t["function"]["name"] for t in agent["tools"]}
    assert {"read_file", "edit_file", "run_tests", "finish", "search_code"} <= tool_names
    assert "fetch_url" not in tool_names
    tool_results = [m for m in server.requests[2]["messages"] if m["role"] == "tool"]
    assert len(tool_results) == 2 and "calc.py:1: def add(a, b):" in tool_results[1]["content"]


def test_doctor_pings_the_provider(monkeypatch, capsys, fake_llm):
    server = fake_llm([completion("pong")])
    monkeypatch.setenv("AUTODEV_PROVIDER", "custom")
    monkeypatch.setenv("AUTODEV_BASE_URL", server.url)
    monkeypatch.setenv("AUTODEV_MODEL", "fake-model")
    assert main(["doctor", "--ping"]) == 0
    assert "'pong'" in capsys.readouterr().out


def test_cli_reports_configuration_errors(monkeypatch, capsys, tmp_path):
    repo = make_repo(tmp_path / "repo", {"a.py": "x = 1\n"})
    monkeypatch.setenv("AUTODEV_PROVIDER", "openai")
    assert main(["run", "--repo", str(repo), "--task", "do something"]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err
