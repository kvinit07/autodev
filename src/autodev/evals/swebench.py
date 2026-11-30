"""Generate SWE-bench predictions (``instance_id``/``model_name_or_path``/``model_patch`` JSONL).

Grade them with the official Docker-based harness, e.g.::

    python -m swebench.harness.run_evaluation --dataset_name princeton-nlp/SWE-bench_Lite \
        --predictions_path predictions.jsonl --max_workers 4 --run_id autodev
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path

from autodev.config import Settings
from autodev.llm.base import LLM
from autodev.models import Ticket
from autodev.pipeline import Pipeline
from autodev.repo.git import GitRepo

log = logging.getLogger(__name__)

TEST_PATHSPECS = (":(exclude,glob)**/tests/**", ":(exclude,glob)**/test_*.py", ":(exclude,glob)**/*_test.py")


def run_swebench(
    settings: Settings,
    instances_path: Path,
    out_path: Path,
    llm_factory: Callable[[], LLM],
    *,
    workdir: Path,
    limit: int | None = None,
    instance_ids: list[str] | None = None,
    include_tests: bool = False,
) -> int:
    instances = [
        json.loads(line) for line in instances_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if instance_ids:
        wanted = set(instance_ids)
        instances = [i for i in instances if i["instance_id"] in wanted]
    instances = instances[:limit] if limit else instances
    done = set()
    if out_path.exists():
        done = {
            json.loads(line)["instance_id"]
            for line in out_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    workdir.mkdir(parents=True, exist_ok=True)
    s = settings.model_copy(update={"baseline_tests": False, "ask_clarifications": False})
    written = 0
    with out_path.open("a", encoding="utf-8") as out:
        for inst in instances:
            iid, repo, base = inst["instance_id"], inst["repo"], inst["base_commit"]
            if iid in done:
                continue
            dest = workdir / iid
            if not dest.exists():
                GitRepo(workdir).git(
                    "clone",
                    "-q",
                    "--filter=blob:none",
                    f"https://github.com/{repo}.git",
                    str(dest),
                    timeout=3600,
                )
            git = GitRepo(dest)
            git.git("checkout", "-q", "-f", base)
            git.git("clean", "-fdq")
            problem = inst.get("problem_statement", "")
            title = (problem.strip().splitlines() or [iid])[0][:120]
            report = Pipeline(settings=s, llm=llm_factory(), repo_name=repo).run(
                Ticket(key=iid, title=title, body=problem, repo=repo), dest
            )
            args = ["diff", base]
            if not include_tests:
                args += ["--", ".", *TEST_PATHSPECS]
            patch = git.git(*args)
            out.write(
                json.dumps(
                    {
                        "instance_id": iid,
                        "model_name_or_path": f"autodev/{s.llm_model()}",
                        "model_patch": patch,
                    }
                )
                + "\n"
            )
            out.flush()
            written += 1
            log.info("%s: %s, patch %d bytes", iid, report.status.value, len(patch))
    return written
