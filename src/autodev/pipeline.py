"""The autodev pipeline (a linear state machine):

    prepare -> index -> setup/baseline -> plan -> implement -> verify/fix* -> review* -> guardrails -> commit/PR

Each phase is traced; budgets (steps, tokens, cost, wall-clock) are enforced throughout. When a budget runs
out mid-way, any useful work is still committed and published as a *draft* PR for a human to finish.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from autodev.agent.context import ContextManager
from autodev.agent.loop import AgentLoop
from autodev.agent.memory import EpisodicMemory
from autodev.agent.planner import Plan, make_plan, render_snippets
from autodev.agent.prompts import CODER_SYSTEM, FIX_TEMPLATE, REVIEW_FEEDBACK_TEMPLATE, TASK_TEMPLATE
from autodev.agent.reviewer import Review, review_changes
from autodev.agent.verify import TestReport, run_tests
from autodev.config import Settings
from autodev.llm.base import LLM, BudgetExceededError, LLMError, Message, system, user
from autodev.llm.metered import MeteredLLM, UsageTracker
from autodev.models import RunReport, RunStatus, Ticket
from autodev.repo.config import RepoConfig, load_repo_config, resolve_commands
from autodev.repo.git import GitRepo
from autodev.repo.index import RepoIndex
from autodev.sandbox import Sandbox, create_sandbox
from autodev.security import CommandPolicy, PathGuard, redact, scan_for_secrets
from autodev.tools.builtin import ToolContext, build_registry
from autodev.tracing import Tracer
from autodev.utils import new_run_id, truncate_middle

log = logging.getLogger(__name__)

OK_STATUSES = {RunStatus.succeeded, RunStatus.partial, RunStatus.no_changes, RunStatus.needs_info}


class PipelineError(RuntimeError):
    pass


class Publisher(Protocol):
    def publish(self, *, git: GitRepo, branch: str, title: str, body: str, draft: bool) -> str | None: ...


class Notifier(Protocol):
    def notify(self, ticket: Ticket, message: str) -> None: ...


SandboxFactory = Callable[[Settings, Path, str | None], Sandbox]


def _default_sandbox(settings: Settings, workdir: Path, image: str | None) -> Sandbox:
    return create_sandbox(settings, workdir, image=image)


@dataclass
class Pipeline:
    settings: Settings
    llm: LLM
    review_llm: LLM | None = None
    publisher: Publisher | None = None
    notifier: Notifier | None = None
    sandbox_factory: SandboxFactory = _default_sandbox
    repo_name: str = ""

    def run(self, ticket: Ticket, repo_path: Path, *, run_id: str | None = None) -> RunReport:
        s = self.settings
        run_id = run_id or new_run_id()
        data_dir = s.data_dir if s.data_dir.is_absolute() else Path.cwd() / s.data_dir
        tracer = Tracer(data_dir / "runs" / run_id, run_id)
        tracker = UsageTracker(
            max_total_tokens=s.max_total_tokens,
            max_cost_usd=s.max_cost_usd,
            price_input_per_mtok=s.price_input_per_mtok,
            price_output_per_mtok=s.price_output_per_mtok,
            deadline=time.monotonic() + s.run_timeout_s,
        )
        report = RunReport(
            run_id=run_id,
            ticket_key=ticket.key,
            ticket_title=ticket.title,
            repo=self.repo_name or ticket.repo or Path(repo_path).name,
            model=self.llm.model,
        )
        memory = EpisodicMemory(data_dir / "memory.jsonl") if s.memory else None
        started = time.monotonic()
        tracer.event(
            "run.start", ticket=ticket.key, repo=report.repo, provider=s.provider, model=self.llm.model
        )
        log.info("run %s: %s (%s) on %s", run_id, ticket.key, ticket.title, report.repo)
        run = _Run(self, ticket, Path(repo_path).resolve(), report, tracer, tracker, memory)
        try:
            run.execute()
        except Exception as exc:
            log.exception("run %s failed", run_id)
            report.status = RunStatus.failed
            report.error = redact(f"{type(exc).__name__}: {exc}")
            tracer.event("run.error", error=report.error)
            self._notify(ticket, f"❌ autodev could not complete this ticket: {report.error[:500]}")
        finally:
            report.finished_at = time.time()
            m = report.metrics
            m.llm_calls, m.prompt_tokens, m.completion_tokens = (
                tracker.calls,
                tracker.prompt_tokens,
                tracker.completion_tokens,
            )
            m.cost_usd = round(tracker.cost_usd, 6)
            m.duration_s = round(time.monotonic() - started, 2)
            tracer.event("run.end", status=report.status.value, **m.model_dump())
            tracer.write_json("report.json", report.model_dump(mode="json"))
            if memory is not None and report.status != RunStatus.needs_info:
                try:
                    memory.add(run.memory_record())
                except OSError as exc:
                    log.warning("could not update memory: %s", exc)
            tracer.close()
        log.info("run %s finished: %s %s", run_id, report.status.value, report.pr_url or "")
        return report

    def _notify(self, ticket: Ticket, message: str) -> None:
        if self.notifier is None:
            return
        try:
            self.notifier.notify(ticket, message)
        except Exception as exc:  # notifications must never break a run
            log.warning("notification failed: %s", exc)


class _Run:
    """State for a single pipeline execution."""

    def __init__(
        self,
        pipeline: Pipeline,
        ticket: Ticket,
        repo_path: Path,
        report: RunReport,
        tracer: Tracer,
        tracker: UsageTracker,
        memory: EpisodicMemory | None,
    ) -> None:
        self.p = pipeline
        self.s = pipeline.settings
        self.ticket = ticket
        self.repo_path = repo_path
        self.report = report
        self.tracer = tracer
        self.tracker = tracker
        self.memory = memory
        self.llm = MeteredLLM(pipeline.llm, tracker, tracer)
        self.review_llm = (
            MeteredLLM(pipeline.review_llm, tracker, tracer) if pipeline.review_llm else self.llm
        )
        self.git = GitRepo(repo_path)
        self.repo_cfg = RepoConfig()
        self.base_sha = ""
        self.branch = ""
        self.setup_cmd: str | None = None
        self.test_cmd: str | None = None
        self.setup_note = ""
        self.index: RepoIndex | None = None
        self.baseline: TestReport | None = None
        self.tests: TestReport | None = None
        self.review: Review | None = None
        self.plan: Plan | None = None
        self.summary = ""
        self.lesson = ""

    # ------------------------------------------------------------------------------------------
    def execute(self) -> None:
        self.prepare()
        sandbox = self.p.sandbox_factory(self.s, self.repo_path, self.repo_cfg.docker_image)
        try:
            self.setup_environment(sandbox)
            plan = self.make_plan()
            if plan.clarification_needed and plan.questions and self.s.ask_clarifications:
                self.report.status = RunStatus.needs_info
                self.report.questions = plan.questions
                self.report.summary = "The ticket needs clarification before it can be implemented safely."
                questions = "\n".join(f"- {q}" for q in plan.questions)
                self.p._notify(
                    self.ticket, f"❓ autodev needs more information before starting:\n\n{questions}"
                )
                return
            budget_hit = False
            try:
                self.implement(sandbox, plan)
            except BudgetExceededError as exc:
                budget_hit = True
                self.report.warnings.append(f"Budget exhausted: {exc}")
                self.tracer.event("budget.exhausted", reason=str(exc))
                if not self.git.changed_files(self.base_sha):
                    raise
                if self.test_cmd:
                    self.tests = run_tests(
                        sandbox, self.test_cmd, timeout=self.s.command_timeout_s, baseline=self.baseline
                    )
            self.finalize(budget_hit)
        finally:
            sandbox.close()

    def prepare(self) -> None:
        with self.tracer.span("phase", name="prepare"):
            if not self.git.is_repo():
                raise PipelineError(f"{self.repo_path} is not a git repository")
            self.git.ensure_excludes()
            if self.git.is_dirty():
                raise PipelineError("the working tree has uncommitted changes; commit or stash them first")
            self.base_sha = self.git.head_sha()
            self.branch = f"{self.s.branch_prefix}{self.ticket.branch_slug()}"
            self.git.checkout_branch(self.branch)
            self.report.base_sha, self.report.branch = self.base_sha, self.branch
            self.repo_cfg = load_repo_config(self.repo_path)
            self.setup_cmd, self.test_cmd = resolve_commands(self.repo_path, self.repo_cfg)
        with self.tracer.span("phase", name="index"):
            self.index = RepoIndex.build(self.repo_path, exclude=self.repo_cfg.exclude)
            self.tracer.event(
                "index",
                files=len(self.index.files),
                symbols=self.index.symbol_count,
                chunks=len(self.index.chunks),
            )

    def setup_environment(self, sandbox: Sandbox) -> None:
        if self.setup_cmd:
            with self.tracer.span("phase", name="setup"):
                result = sandbox.run(self.setup_cmd, timeout=self.s.command_timeout_s)
                self.tracer.event(
                    "setup", command=self.setup_cmd, exit_code=result.exit_code, duration_s=result.duration_s
                )
                if not result.ok:
                    self.setup_note = f"Note: the environment setup command failed:\n{result.render(1_500)}"
                    self.report.warnings.append(
                        f"setup command `{self.setup_cmd}` failed (exit {result.exit_code})"
                    )
        sandbox.lockdown()
        if self.test_cmd and self.s.baseline_tests:
            with self.tracer.span("phase", name="baseline"):
                self.baseline = run_tests(sandbox, self.test_cmd, timeout=self.s.command_timeout_s)
                self.report.baseline = {
                    "summary": self.baseline.summary,
                    "failed_tests": self.baseline.failed_tests[:50],
                }

    def _prompt_budget_chars(self) -> int:
        return int(self.s.context_budget() * 3.5 * 0.45)

    def make_plan(self) -> Plan:
        assert self.index is not None
        hints = ""
        if self.memory is not None:
            hints = self.memory.render(
                f"{self.ticket.title}\n{self.ticket.body}", exclude_key=self.ticket.key
            )
        extra = "\n".join(x for x in (self.repo_cfg.instructions.strip(), hints) if x)
        with self.tracer.span("phase", name="plan"):
            plan = make_plan(
                self.llm, self.ticket, self.index, test_command=self.test_cmd, extra=extra,
                budget_chars=self._prompt_budget_chars(),
            )  # fmt: skip
        if plan.test_command and not self.test_cmd:
            self.test_cmd = plan.test_command
        self.plan = plan
        self.report.plan = plan.to_dict()
        self.tracer.event("plan", risk=plan.risk, steps=len(plan.steps), files=plan.relevant_files)
        return plan

    def _task_messages(self, plan: Plan) -> list[Message]:
        assert self.index is not None
        budget = self._prompt_budget_chars()
        query = f"{self.ticket.title}\n{self.ticket.body}\n{plan.summary}"
        network_note = "" if self.s.sandbox == "local" else " and (after setup) without network access"
        instructions = (
            f"\nRepository guidelines:\n{self.repo_cfg.instructions.strip()}"
            if self.repo_cfg.instructions.strip()
            else ""
        )
        sys_prompt = CODER_SYSTEM.format(
            network_note=network_note,
            max_steps=self.s.max_steps,
            repo=self.report.repo,
            test_command=self.test_cmd or "none detected (find one or run focused checks)",
            instructions=instructions,
        )
        extras = []
        if self.baseline is not None:
            state = "passing" if self.baseline.passed and not self.baseline.failed_tests else "FAILING"
            failing = ", ".join(self.baseline.failed_tests[:15])
            extras.append(
                f"\nBaseline before your change: tests {state} ({self.baseline.summary}){': ' + failing if failing else ''}."
            )
        if self.setup_note:
            extras.append(self.setup_note)
        task = TASK_TEMPLATE.format(
            ticket=self.ticket.as_prompt(budget // 4),
            plan=truncate_middle(plan.render(), budget // 6, head_ratio=0.8),
            repo_map=self.index.repo_map(
                focus_text=query, focus_files=plan.relevant_files, max_chars=budget // 4
            ),
            snippets=render_snippets(self.index.search(query, k=6), budget // 4),
            extra="\n".join(extras) + "\n" if extras else "",
        )
        return [system(sys_prompt), user(task)]

    def implement(self, sandbox: Sandbox, plan: Plan) -> None:
        assert self.index is not None
        s = self.s
        ctx = ToolContext(
            root=self.repo_path,
            git=self.git,
            base_sha=self.base_sha,
            index=self.index,
            sandbox=sandbox,
            guard=PathGuard(self.repo_path, self.repo_cfg.protected_paths),
            policy=CommandPolicy(),
            test_command=self.test_cmd,
            command_timeout=s.command_timeout_s,
            output_limit=s.tool_output_limit(),
            allow_web=s.allow_web,
            baseline=self.baseline,
        )
        loop = AgentLoop(
            self.llm,
            build_registry(ctx),
            ctx,
            context=ContextManager(s.context_budget()),
            tracer=self.tracer,
            max_steps=s.max_steps,
        )
        messages = self._task_messages(plan)
        try:
            with self.tracer.span("phase", name="implement"):
                result = loop.run(messages)
            self.summary = result.summary
            fix_iterations = review_rounds = 0
            first_failure = ""
            while self.git.changed_files(self.base_sha):
                if self.test_cmd:
                    with self.tracer.span("phase", name="verify", iteration=fix_iterations):
                        self.tests = run_tests(
                            sandbox, self.test_cmd, timeout=s.command_timeout_s, baseline=self.baseline
                        )
                    self.tracer.event("verify", passed=self.tests.passed, summary=self.tests.summary)
                if self.tests is not None and not self.tests.passed:
                    first_failure = first_failure or self.tests.summary
                    if fix_iterations >= s.max_fix_iterations or loop.remaining == 0:
                        break
                    fix_iterations += 1
                    messages.append(
                        user(
                            FIX_TEMPLATE.format(
                                attempt=fix_iterations,
                                max_attempts=s.max_fix_iterations,
                                report=self.tests.render(max(1_500, s.tool_output_limit())),
                            )
                        )
                    )
                    with self.tracer.span("phase", name="fix", iteration=fix_iterations):
                        result = loop.run(messages)
                    self.summary = result.summary or self.summary
                    continue
                if s.self_review and review_rounds < s.max_review_rounds:
                    review_rounds += 1
                    with self.tracer.span("phase", name="review", round=review_rounds):
                        try:
                            self.review = review_changes(
                                self.review_llm,
                                ticket=self.ticket,
                                plan=plan,
                                diff=self.git.diff(self.base_sha),
                                tests=self.tests,
                                max_chars=int(s.context_budget() * 3.5 * 0.8),
                            )
                        except BudgetExceededError:
                            raise
                        except LLMError as exc:
                            self.report.warnings.append(f"self-review skipped: {exc}")
                            break
                    self.report.review = self.review.to_dict()
                    self.tracer.event("review", verdict=self.review.verdict, issues=len(self.review.issues))
                    if not self.review.approved and loop.remaining > 0:
                        messages.append(
                            user(
                                REVIEW_FEEDBACK_TEMPLATE.format(
                                    issues=self.review.render_issues(only_blocking=True)
                                )
                            )
                        )
                        with self.tracer.span("phase", name="address_review"):
                            result = loop.run(messages)
                        self.summary = result.summary or self.summary
                        continue
                break
            if fix_iterations:
                self.lesson = f"needed {fix_iterations} fix iteration(s); first failure: {first_failure}"[
                    :300
                ]
            self.report.metrics.fix_iterations = fix_iterations
            self.report.metrics.review_rounds = review_rounds
        finally:
            self.summary = self.summary or ctx.finish_summary
            self.report.metrics.steps = loop.steps_used
            self.report.metrics.tool_calls = loop.tool_calls
            self.tracer.write_json("transcript.json", [m.to_api() for m in messages])

    def finalize(self, budget_hit: bool) -> None:
        with self.tracer.span("phase", name="guardrails"):
            guard = PathGuard(self.repo_path, self.repo_cfg.protected_paths)
            changed = self.git.changed_files(self.base_sha)
            violations = [f for f in changed if guard.is_protected(f)]
            if violations:
                self.git.restore_paths(self.base_sha, violations)
                self.report.warnings.append(f"reverted changes to protected paths: {', '.join(violations)}")
                changed = self.git.changed_files(self.base_sha)
            if not changed:
                self.report.status = RunStatus.no_changes
                self.report.summary = self.summary or "The agent did not produce any changes."
                self.p._notify(
                    self.ticket,
                    f"⚪ autodev finished without producing a change.\n\n{self.report.summary[:1500]}",
                )
                return
            diff = self.git.diff(self.base_sha)
            secrets = scan_for_secrets(diff)
            if secrets:
                raise PipelineError(
                    "refusing to publish: possible secrets in the diff: " + "; ".join(secrets[:5])
                )
            changed_lines = self.git.changed_line_count(self.base_sha)
            oversized = changed_lines > self.repo_cfg.max_changed_lines
            if oversized:
                self.report.warnings.append(
                    f"large change ({changed_lines} lines > {self.repo_cfg.max_changed_lines}); opened as draft"
                )
            self.tracer.write_text("changes.patch", diff)

        verified = (self.tests is None or self.tests.passed) and not budget_hit
        self.report.changed_files = changed
        self.report.diff_stat = self.git.diff(self.base_sha, stat=True).strip()
        self.report.tests = self.tests.to_dict() if self.tests else None
        self.report.summary = self.summary or "Implemented the ticket."
        if self.tests is None:
            self.report.warnings.append("no test command was found; changes were not verified by tests")

        title = self._title()
        message = f"{title}\n\n{self.report.summary}\n\nRefs: {self.ticket.key}\nGenerated-by: autodev (run {self.report.run_id})"
        with self.tracer.span("phase", name="commit"):
            self.report.commit_sha = self.git.commit_all(
                message, author_name=self.s.commit_author_name, author_email=self.s.commit_author_email
            )
        if self.p.publisher is not None:
            draft = oversized or (not verified and self.s.draft_on_failure)
            with self.tracer.span("phase", name="publish", draft=draft):
                self.report.pr_url = self.p.publisher.publish(
                    git=self.git, branch=self.branch, title=title, body=self._pr_body(verified), draft=draft
                )
        self.report.status = RunStatus.succeeded if verified else RunStatus.partial
        where = self.report.pr_url or f"branch `{self.branch}`"
        if verified:
            tests = f" Tests: {self.tests.summary}." if self.tests else ""
            self.p._notify(self.ticket, f"✅ autodev implemented this ticket: {where}.{tests}")
        else:
            reason = (
                f"verification failing ({self.tests.summary})"
                if self.tests and not self.tests.passed
                else "budget exhausted"
            )
            self.p._notify(
                self.ticket, f"🟡 autodev opened a draft: {where} — {reason}. A human needs to take a look."
            )

    # ------------------------------------------------------------------------------------------
    def _title(self) -> str:
        if self.ticket.source == "github":
            return f"{self.ticket.title} ({self.ticket.key})"[:250]
        return f"[{self.ticket.key}] {self.ticket.title}"[:250]

    def _pr_body(self, verified: bool) -> str:
        r, t = self.report, self.ticket
        lines = ["## Summary", r.summary, ""]
        if t.source == "github" and t.number:
            lines.append(f"Closes #{t.number}")
        elif t.url:
            lines.append(f"Ticket: [{t.key}]({t.url})")
        else:
            lines.append(f"Ticket: {t.key}")
        if self.plan and self.plan.acceptance_criteria:
            lines += [
                "",
                "## Acceptance criteria",
                *[f"- [{'x' if verified else ' '}] {c}" for c in self.plan.acceptance_criteria],
            ]
        lines += ["", "## Verification"]
        if self.tests:
            icon = "✅" if self.tests.passed else "❌"
            lines.append(f"- {icon} `{self.tests.command}` → {self.tests.summary}")
            if self.tests.note:
                lines.append(f"  - {self.tests.note}")
        else:
            lines.append("- ⚠️ No test command found — changes are unverified.")
        if self.baseline:
            lines.append(f"- Baseline before change: {self.baseline.summary}")
        if self.review:
            lines.append(f"- Self-review: **{self.review.verdict}** — {self.review.summary}")
            if self.review.issues:
                lines += [
                    "",
                    "<details><summary>Review notes</summary>",
                    "",
                    self.review.render_issues(),
                    "",
                    "</details>",
                ]
        if self.tests and not self.tests.passed:
            excerpt = truncate_middle(self.tests.excerpt, 3_000)
            lines += [
                "",
                "<details><summary>Failing output</summary>",
                "",
                "```",
                excerpt,
                "```",
                "",
                "</details>",
            ]
        if r.warnings:
            lines += ["", "## Warnings", *[f"- {w}" for w in r.warnings]]
        lines += ["", "## Changes", "```", r.diff_stat, "```"]
        tr = self.tracker
        lines += [
            "",
            "<details><summary>Run details</summary>",
            "",
            "| run | model | LLM calls | prompt tokens | completion tokens | cost |",
            "|---|---|---|---|---|---|",
            f"| `{r.run_id}` | {r.model} | {tr.calls} | {tr.prompt_tokens:,} | {tr.completion_tokens:,} | ${tr.cost_usd:.4f} |",
            "",
            "</details>",
            "",
            "> 🤖 Generated by **autodev**. Review carefully before merging.",
        ]
        return redact("\n".join(lines))

    def memory_record(self) -> dict[str, object]:
        return {
            "ticket_key": self.ticket.key,
            "title": self.ticket.title,
            "status": self.report.status.value,
            "files": self.report.changed_files[:20],
            "summary": (self.report.summary or "")[:500],
            "lesson": self.lesson,
            "repo": self.report.repo,
        }
