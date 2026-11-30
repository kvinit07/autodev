"""Test execution & failure parsing (pytest, unittest, jest/vitest, go, cargo) with baseline diffing.

Running the suite *before* the change lets us tell pre-existing failures from regressions, so the agent
is never sent chasing failures it did not cause.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from autodev.sandbox.base import ExecResult, Sandbox
from autodev.utils import truncate_middle

_FAILED_PATTERNS = [
    re.compile(r"^(?:FAILED|ERROR)\s+(\S+?)(?:\s+-\s+.*)?$", re.M),  # pytest -rA / short summary
    re.compile(r"^(?:FAIL|ERROR): (\S+ \([^)]+\))", re.M),  # unittest
    re.compile(r"^\s*--- FAIL: (\S+)", re.M),  # go
    re.compile(r"^test (\S+) \.\.\. FAILED$", re.M),  # cargo
    re.compile(r"^\s*●\s+(.+?)\s*$", re.M),  # jest
    re.compile(r"^\s*(?:×|✗|FAIL)\s+(\S+\.(?:test|spec)\.[jt]sx?.*?)\s*$", re.M),  # vitest / jest file lines
]
_SUMMARY_PATTERNS = [
    re.compile(r"^=+\s*((?:\d+ \w+(?:, )?)+.*?)\s*=+\s*$", re.M),  # pytest
    re.compile(r"^=+\s*(no tests ran.*?)\s*=+\s*$", re.M),
    re.compile(r"^Tests:\s+(.*)$", re.M),  # jest
    re.compile(r"^\s*Tests\s+(.*\d+ (?:passed|failed).*)$", re.M),  # vitest
    re.compile(r"^test result: (.*)$", re.M),  # cargo
    re.compile(r"^(Ran \d+ tests? in [\d.]+s)", re.M),  # unittest
]


@dataclass
class TestReport:
    command: str
    exit_code: int
    passed: bool
    summary: str
    failed_tests: list[str] = field(default_factory=list)
    new_failures: list[str] = field(default_factory=list)
    excerpt: str = ""
    duration_s: float = 0.0
    timed_out: bool = False
    note: str = ""

    __test__ = False  # not a pytest test class

    def render(self, max_chars: int = 6_000) -> str:
        status = "PASSED" if self.passed else "FAILED"
        lines = [
            f"Tests {status}: `{self.command}` -> {self.summary} (exit {self.exit_code}, {self.duration_s:.1f}s)"
        ]
        if self.note:
            lines.append(f"Note: {self.note}")
        if self.new_failures:
            lines.append(
                "New failures (not failing before your change): " + ", ".join(self.new_failures[:25])
            )
        elif self.failed_tests:
            lines.append("Failing: " + ", ".join(self.failed_tests[:25]))
        if not self.passed and self.excerpt:
            lines += ["", truncate_middle(self.excerpt, max_chars)]
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["excerpt"] = truncate_middle(self.excerpt, 4_000)
        return data


def parse_output(output: str) -> tuple[list[str], str]:
    failed: list[str] = []
    for pattern in _FAILED_PATTERNS:
        failed.extend(m.group(1).strip() for m in pattern.finditer(output))
    summary = ""
    for pattern in _SUMMARY_PATTERNS:
        matches = pattern.findall(output)
        if matches:
            summary = matches[-1].strip()
            break
    return list(dict.fromkeys(failed)), summary


def _excerpt(output: str) -> str:
    for marker in (
        r"^=+ (?:FAILURES|ERRORS) =+$",
        r"^\s*●\s",
        r"^--- FAIL",
        r"^failures:$",
        r"^(?:FAIL|ERROR): ",
    ):
        match = re.search(marker, output, re.M)
        if match:
            return output[match.start() :]
    return output[-8_000:]


def evaluate(result: ExecResult, baseline: TestReport | None = None) -> TestReport:
    output = result.output
    failed, summary = parse_output(output)
    baseline_failed = set(baseline.failed_tests) if baseline else set()
    new_failures = [f for f in failed if f not in baseline_failed] if baseline else []
    note = ""
    if result.timed_out:
        passed = False
        summary = summary or "timed out"
    elif result.exit_code == 0:
        passed = True
    elif result.exit_code == 5 and "no tests ran" in output:
        passed, note = True, "no tests were collected"
    elif failed and baseline is not None and baseline_failed and not new_failures:
        passed, note = (
            True,
            f"only pre-existing failures remain ({len(failed)} also failed before the change)",
        )
    else:
        passed = False
    if not summary:
        summary = "ok" if passed else f"exit code {result.exit_code}"
    return TestReport(
        command=result.command,
        exit_code=result.exit_code,
        passed=passed,
        summary=summary,
        failed_tests=failed,
        new_failures=new_failures,
        excerpt="" if passed else _excerpt(output),
        duration_s=result.duration_s,
        timed_out=result.timed_out,
        note=note,
    )


def run_tests(
    sandbox: Sandbox, command: str, *, timeout: float, baseline: TestReport | None = None
) -> TestReport:
    return evaluate(sandbox.run(command, timeout=timeout), baseline)
