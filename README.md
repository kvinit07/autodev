# autodev — an autonomous software engineer

[![ci](https://github.com/kvinit07/autodev/actions/workflows/ci.yml/badge.svg)](https://github.com/kvinit07/autodev/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Label a GitHub issue (or a Jira ticket) → get a tested pull request.**

autodev reads the ticket, understands the repository (AST + BM25 + PageRank repo map), plans, writes code
through tool calls, runs the tests in a sandbox, fixes its own failures, reviews its own diff, enforces
guardrails, and opens a PR — with a full trace of every LLM call and tool call.

It deploys for **$0**: the agent runs on GitHub-hosted Actions runners (ephemeral VMs = a free sandbox),
uses free LLM tiers (GitHub Models through the workflow's own token, or Gemini), and the optional control
plane fits on free container hosts with free Postgres.

```mermaid
flowchart LR
    T[Jira / GitHub issue] -->|label, /autodev, webhook| D{Dispatch}
    D -->|workflow_dispatch| P
    subgraph GA[GitHub Actions runner - ephemeral sandbox]
      P[prepare + index<br/>AST, BM25, PageRank] --> B[setup + baseline tests]
      B --> PL[plan<br/>JSON, may ask questions]
      PL --> I[implement<br/>tool-calling loop]
      I --> V{verify<br/>tests vs baseline}
      V -- new failures --> F[fix loop] --> V
      V -- pass --> R[self-review<br/>LLM-as-judge]
      R -- blocking issues --> I
      R -- approve --> G[guardrails<br/>secrets, protected paths, size]
      G --> PR[commit, push, PR]
    end
    PR --> C[comment on issue / Jira]
```

## Highlights

| Capability | How |
|---|---|
| **Ticket intake** | GitHub issues (label `autodev` or comment `/autodev <extra instructions>`), Jira Cloud (ADF) & Server/DC, free-form tasks |
| **Repository understanding** | Python `ast` + regex parsers for 11 more languages, symbol-aware chunking, code-aware BM25, Aider-style **personalised PageRank repo map** sized to the context window |
| **Planning** | Structured JSON plan with acceptance criteria; ambiguous tickets get **clarifying questions** instead of a guess |
| **Tool use** | `search_code`, `grep`, `find_symbol`, `list_files`, `read_file`, `edit_file` (exact or whitespace-tolerant; **rejects edits that break syntax**), `write_file`, `delete_file`, `run_command`, `run_tests`, `git_diff`, `fetch_url` (SSRF-safe "browser use", optional Playwright), `finish` |
| **Verification** | Runs the suite **before and after** the change so only *new* failures count (pytest, unittest, jest, vitest, go, cargo parsers) |
| **Self-correction** | Fix loop on failing tests + LLM-as-judge review loop on the final diff |
| **Memory** | Episodic memory of past runs (BM25 recall), persisted for free between Actions runs via `actions/cache` |
| **Guardrails** | Sandboxed commands with scrubbed credentials, path confinement, command policy, protected paths (CI workflows can't be edited), secret scanning of the diff, change-size limits, only `autodev/*` branches are ever pushed |
| **Budgets** | Max steps, tokens, cost and wall-clock; when a budget runs out, useful work ships as a **draft PR** |
| **Context management** | Progressive compaction that never splits a tool call from its result — works even with ~8k-token free tiers |
| **Observability** | JSONL trace + transcript + report + patch per run (uploaded as an Actions artifact), job summary, control-plane dashboard |
| **Evals** | Hidden-test-graded benchmark (`autodev eval`) and SWE-bench predictions export (`autodev swebench`) |
| **Providers** | Any OpenAI-compatible API: GitHub Models, Gemini, Cerebras, OpenAI, Azure OpenAI, Anthropic, Groq, OpenRouter, Ollama, vLLM… with retry/backoff, quota-aware fail-fast, automatic parameter adaptation and OAuth2 client-credentials for enterprise API gateways |

## Quickstart (local)

```bash
git clone https://github.com/kvinit07/autodev && cd autodev
make install                         # python3 -m venv .venv && pip install -e ".[dev]"
source .venv/bin/activate

# Pick a free provider:
export AUTODEV_PROVIDER=github GITHUB_TOKEN=$(gh auth token)      # GitHub Models
# export AUTODEV_PROVIDER=gemini GEMINI_API_KEY=...               # Gemini free tier (large context)
# export AUTODEV_PROVIDER=cerebras CEREBRAS_API_KEY=...           # Cerebras free tier: OpenAI gpt-oss-120b
# export AUTODEV_PROVIDER=azure AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com \
#        AUTODEV_MODEL=<deployment> AZURE_OPENAI_API_KEY=...      # Azure OpenAI (or AUTODEV_OAUTH_* below)

autodev doctor --ping                # verify config + a real round-trip to the model

# Implement a task in any local git repo (creates branch autodev/...; nothing is pushed)
autodev run --repo ../my-project --task "Add a --json flag to the export command"

# Work from a GitHub issue or Jira ticket and open a PR
autodev run --repo ../my-project --issue 42 --publish
autodev run --repo ../my-project --jira PROJ-123 --publish

autodev index --repo ../my-project --query "where are invoices totalled?"   # inspect retrieval
```

Every run writes `.autodev/runs/<run-id>/{trace.jsonl,transcript.json,report.json,changes.patch}`.

## Deploy for free in 5 minutes (GitHub Actions)

1. This repository lives at [github.com/kvinit07/autodev](https://github.com/kvinit07/autodev) (public repositories get free GitHub-hosted runner minutes).
2. In the repository you want autodev to work on, copy [examples/workflows/autodev.yml](examples/workflows/autodev.yml)
   to `.github/workflows/autodev.yml` (it uses `kvinit07/autodev@main`).
3. *(Optional)* set repository variables/secrets: `AUTODEV_PROVIDER` + `AUTODEV_API_KEY` to use Gemini/OpenAI/…;
   without them autodev uses **GitHub Models through the workflow token** — no keys at all.
4. Allow Actions to open PRs: *Settings → Actions → General → Workflow permissions →
   "Allow GitHub Actions to create and approve pull requests"*.
5. Label an issue `autodev` — or comment `/autodev use the existing retry helper` — and watch the PR appear.

Jira, the control plane (Render/Koyeb/Hugging Face + Neon Postgres) and self-hosting are covered in
[docs/deployment.md](docs/deployment.md).

## Configuration

All settings are environment variables (12-factor); a `.env` file in the working directory is also read.

| Variable | Default | Purpose |
|---|---|---|
| `AUTODEV_PROVIDER` | `github` | `github`, `gemini`, `cerebras`, `openai`, `azure`, `anthropic`, `groq`, `openrouter`, `ollama`, `custom` |
| `AUTODEV_MODEL` / `AUTODEV_REVIEW_MODEL` | provider default | model for the agent / for self-review (Azure: the deployment name) |
| `AUTODEV_API_KEY` | provider env var | or `GEMINI_API_KEY`, `CEREBRAS_API_KEY`, `OPENAI_API_KEY`, `AZURE_OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, …; GitHub Models uses `GITHUB_TOKEN` |
| `AUTODEV_BASE_URL` | provider default | any OpenAI-compatible endpoint (`custom`); for `azure` the resource/gateway endpoint (or `AZURE_OPENAI_ENDPOINT`) |
| `AUTODEV_AZURE_API_VERSION` | `2024-10-21` | Azure OpenAI `api-version` (or `OPENAI_API_VERSION` / `AZURE_OPENAI_API_VERSION`) |
| `AUTODEV_OAUTH_TOKEN_URL`, `AUTODEV_OAUTH_CLIENT_ID`, `AUTODEV_OAUTH_CLIENT_SECRET`, `AUTODEV_OAUTH_SCOPE` | — | OAuth2 client credentials for LLM gateways that require short-lived bearer tokens; tokens are cached, refreshed before expiry and after a 401, and take precedence over API keys |
| `AUTODEV_EXTRA_HEADERS` | — | JSON object of extra headers for every LLM request, e.g. `{"projectId": "…"}` (values are treated as secrets) |
| `AUTODEV_MAX_CONTEXT_TOKENS` | per provider | input budget per request (7k for GitHub Models' free tier) |
| `AUTODEV_MAX_STEPS` / `AUTODEV_MAX_FIX_ITERATIONS` / `AUTODEV_MAX_REVIEW_ROUNDS` | 40 / 3 / 1 | agent budgets |
| `AUTODEV_MAX_TOTAL_TOKENS` / `AUTODEV_MAX_COST_USD` / `AUTODEV_RUN_TIMEOUT_S` | 3M / 5 / 3600 | hard run budgets (set `AUTODEV_PRICE_INPUT_PER_MTOK` / `AUTODEV_PRICE_OUTPUT_PER_MTOK` to enforce cost) |
| `AUTODEV_SANDBOX` | `local` | `local` (disposable runners) or `docker` (shared hosts) |
| `AUTODEV_BASELINE_TESTS` / `AUTODEV_SELF_REVIEW` / `AUTODEV_ASK_CLARIFICATIONS` | `true` | pipeline phases |
| `AUTODEV_ALLOW_WEB` | `true` | enable the `fetch_url` tool |
| `AUTODEV_TRIGGER_LABEL` / `AUTODEV_TRIGGER_COMMAND` | `autodev` / `/autodev` | triggers |
| `AUTODEV_JIRA_BASE_URL`, `AUTODEV_JIRA_EMAIL`, `AUTODEV_JIRA_API_TOKEN` | — | Jira (email = Cloud; omit it for a Server/DC PAT) |
| `AUTODEV_JIRA_REVIEW_TRANSITION` | — | e.g. `In Review` after a successful PR |
| `AUTODEV_DATABASE_URL` | SQLite | control-plane store (`postgresql://…` for Neon) |
| `AUTODEV_GITHUB_WEBHOOK_SECRET`, `AUTODEV_JIRA_WEBHOOK_SECRET`, `AUTODEV_API_TOKEN` | — | control-plane auth |
| `AUTODEV_DISPATCH_MODE` | `github_actions` | or `inline` (runs in the server; pair with the Docker sandbox) |

### Per-repository config (`.autodev.yml`)

```yaml
setup: pip install -e ".[dev]"      # auto-detected for Python/Node/Go/Rust/Java/Ruby if omitted
test: python -m pytest -q
instructions: |                     # house rules appended to the agent prompt
  Use the repository's Result type for errors; never raise from handlers.
exclude: ["migrations/**"]          # hidden from retrieval
protected_paths: ["infra/**"]       # the agent may not modify these (CI workflows are always protected)
max_changed_lines: 1500             # larger diffs are opened as drafts
docker_image: node:22-slim          # image for AUTODEV_SANDBOX=docker
```

## Security model

- **Isolation** — on GitHub Actions each run is a fresh VM; elsewhere use `AUTODEV_SANDBOX=docker` (no new
  privileges, all capabilities dropped, memory/CPU/PID limits, network only during setup).
- **No credentials in the sandbox** — every command runs with an environment scrubbed of tokens, keys,
  `ACTIONS_*` (OIDC) and action inputs; checkout uses `persist-credentials: false` and pushes authenticate
  per command, so the token never touches disk.
- **Least privilege** — path confinement (no `..`, symlink escapes or `.git`), command policy (no `git push`,
  `sudo`, `curl | sh`, …), protected paths, and only `autodev/*` branches are pushed — never the default branch.
- **Output hygiene** — secrets are redacted from logs, traces, tool output and PR text; the final diff is
  scanned for credentials and the run is aborted if any are found.
- **Abuse resistance** — `/autodev` only works for owners/members/collaborators; webhooks are HMAC-verified
  and de-duplicated; the web tool blocks private and link-local addresses (SSRF).
- **Human in the loop** — autodev opens PRs; it never merges.

## Evaluation

```bash
autodev eval                                   # built-in suite, graded by hidden tests
autodev eval --task slugify --strict           # single task, non-zero exit on failure
autodev swebench --instances swe-bench-lite.jsonl --limit 20 --out predictions.jsonl
python -m swebench.harness.run_evaluation --dataset_name princeton-nlp/SWE-bench_Lite \
    --predictions_path predictions.jsonl --run_id autodev     # official Docker-based grading
```

The built-in tasks ship with reference solutions; the test suite proves every task is solvable and that
its hidden tests fail before the fix. Reports include resolve rate, tokens, cost, steps and duration — run
`make eval` (or the `eval` workflow) on every prompt/model change to catch regressions.

## Project layout

```
src/autodev/
  pipeline.py        orchestrator state machine (phases, budgets, guardrails, publishing)
  agent/             planner, tool-calling loop, context compaction, verifier, reviewer, memory, prompts
  tools/             tool registry (JSON schema, lenient args), built-in tools, SSRF-safe web reader
  repo/              git wrapper, code index (AST/regex/BM25/PageRank), .autodev.yml + command detection
  sandbox/           local (process group, ulimits, scrubbed env) and docker (hardened container)
  llm/               OpenAI-compatible client, metering & budgets, scripted LLM for tests
  integrations/      GitHub (issues, PRs), Jira (ADF), GitHub Actions entrypoint
  server/            FastAPI control plane, run store (SQLite/Postgres), dispatchers
  evals/             benchmark runner + tasks, SWE-bench exporter
tests/               unit + end-to-end tests (real git, real pytest, real HTTP against a fake LLM)
```

## Development

```bash
make check      # ruff + mypy + pytest (no network, no API keys needed)
make eval       # needs a configured provider
make serve      # control plane on http://localhost:8000
```

Design notes live in [docs/architecture.md](docs/architecture.md).

## Limitations & roadmap

- Symbol extraction outside Python is regex-based; tree-sitter grammars would make it exact.
- Retrieval is lexical + graph-based; an optional embedding re-ranker would help very large monorepos.
- One agent per ticket; decomposing epics across multiple agents is future work.
- Follow-up commands on pull requests (`/autodev address review comments`) are not supported yet.

## License

MIT
