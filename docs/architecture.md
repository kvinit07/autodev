# Architecture

autodev is a single-agent, tool-using system wrapped in a deterministic pipeline. The LLM decides *how* to
change the code; the pipeline decides *what is allowed* and *when the work is done*.

## 1. Pipeline (state machine)

```
prepare ─► index ─► setup ─► baseline ─► plan ─┬─► implement ─► verify ─┬─► review ─┬─► guardrails ─► commit ─► publish
                                              │                 ▲      │           │
                                              │        fix loop └──────┘           │
                                              │                 ▲                  │
                                              │   review loop   └──────────────────┘
                                              └─► needs_info (clarifying questions posted, nothing changed)
```

| Phase | Responsibility | Failure handling |
|---|---|---|
| prepare | refuse dirty trees, create `autodev/<ticket>` branch, load `.autodev.yml`, detect commands | hard fail (nothing touched) |
| index | discover files (`git ls-files`), parse symbols, chunk, build BM25 + reference graph | best effort per file |
| setup | install dependencies in the sandbox, then `lockdown()` (Docker: cut network) | warning, agent is told |
| baseline | run the suite on the untouched code | failures recorded as pre-existing |
| plan | JSON plan with acceptance criteria; may ask clarifying questions | 2 attempts, then fallback plan |
| implement | tool-calling loop until `finish` or step budget | budget → draft PR |
| verify | re-run tests, diff failures against baseline | fix loop (≤ `max_fix_iterations`) |
| review | LLM-as-judge on the final diff | blocking issues → agent loop → re-verify |
| guardrails | revert protected paths, scan for secrets, size limit | secrets → abort; size → draft |
| publish | commit, push (`--force` on `autodev/*` only), open/update PR, notify | PR updated on re-runs |

Statuses: `succeeded` (verified PR), `partial` (draft PR: failing tests or exhausted budget),
`no_changes`, `needs_info`, `failed`.

## 2. Repository understanding

1. **Discovery** — `git ls-files --cached --others --exclude-standard`, minus vendored/lock/minified/binary/huge files.
2. **Symbols** — Python via `ast` (classes, methods, functions with real signatures, constants); 11 other
   languages via anchored regexes (interfaces, types, impls, methods…).
3. **Chunking** — one chunk per top-level symbol; large classes split per method; gaps covered by
   overlapping windows. Chunk text is prefixed with its path and symbol for retrieval.
4. **BM25** — code-aware tokenizer (camelCase/snake_case splitting, light stemming, code stopwords).
5. **Repo map** — a file graph where `A → B` if A references identifiers defined in B (rare identifiers
   only), ranked with **personalised PageRank** seeded by BM25 hits on the ticket, files named in the ticket
   and the plan's `relevant_files`. The map lists top signatures per file and is truncated to a character
   budget derived from the model's context window.

The index is refreshed incrementally after every edit (including files changed by shell commands, detected
through `git status`).

## 3. The agent loop

- OpenAI-style function calling; tools return strings; all tool errors are converted into messages the model
  can act on (`ToolError`, `SecurityError`, unexpected exceptions) — a tool bug never kills a run.
- Arguments are parsed leniently (code fences, numeric strings, hallucinated extra keys) but validated
  against the JSON schema.
- `edit_file` is search/replace with a uniqueness requirement, a whitespace-tolerant fallback that re-indents
  the replacement, a "closest match" hint on failure, and a **syntax gate** (Python/JSON/YAML/TOML): an edit
  that would break a previously valid file is rejected and nothing is written.
- Loop detection (the same call 3× → warning), nudges when the model replies without tools, and a hard step
  budget shared across implement/fix/review phases.

### Context management

Free tiers can be as small as ~8k input tokens per request. `ContextManager.fit` compacts a *copy* of the
conversation in stages until it fits `budget − tool-schema tokens`:

1. elide bodies of older tool results (keep the last 6 intact),
2. shrink large arguments (e.g. `write_file` content) and prose in older assistant turns,
3. drop the oldest whole exchanges — never separating an assistant tool call from its results — and leave
   a progress note (files changed, last test result),
4. trim the task message (repo map, snippets) as a last resort.

If the provider still reports a context overflow, the budget shrinks by 30% and the step is retried.

## 4. Verification

The verifier runs the configured/detected test command, parses failing test ids and summaries for pytest,
unittest, jest, vitest, go and cargo, and compares against the **baseline** run:

- exit 0 → pass; pytest exit 5 ("no tests") → pass with a note;
- failures that all pre-date the change → pass with a note;
- any new failure, timeout or unparsable failure → fail, and the excerpt (FAILURES section / jest `●`
  blocks / tail) is fed back to the agent.

## 5. Safety

See the README's security model. Defence in depth: sandbox (VM or hardened container) → scrubbed
environment → command policy → path guard → protected paths re-checked after the run (shell commands can
bypass edit tools) → secret scan of the final diff → redaction of all outbound text → human PR review.

## 6. LLM client

`OpenAICompatLLM` speaks Chat Completions to any compatible endpoint:

- retries on 408/409/425/429/5xx and transport errors with jittered exponential backoff, honouring
  `retry-after`, `retry-after-ms` and `x-ratelimit-reset-*`;
- **fails fast** when a quota resets far in the future (e.g. daily limits) instead of hanging a runner;
- learns provider quirks from 400s (`max_tokens` → `max_completion_tokens`, unsupported `temperature`,
  `response_format`, `tool_choice`, oversized `max_tokens`) and remembers them for the rest of the run;
- authenticates with API keys or **OAuth2 client credentials** (bearer tokens cached, refreshed before expiry
  and once after a 401 — runs outlive one-hour gateway tokens) and speaks Azure OpenAI's
  `/openai/deployments/{name}?api-version=` routing, with optional extra headers for API gateways;
- `MeteredLLM` enforces token/cost/deadline budgets before every call and traces latency and usage.

## 7. Control plane

FastAPI app (stateless apart from the run store):

- `POST /webhooks/github` — HMAC (`X-Hub-Signature-256`), delivery de-duplication, same trigger rules as the
  Action (label / `/autodev` from trusted associations).
- `POST /webhooks/jira` — HMAC (`X-Hub-Signature`) or shared token; label-added detection from the changelog;
  project → repository mapping (`AUTODEV_JIRA_REPO_MAP` or a `repo:owner/name` label).
- `POST /api/runs`, `GET /api/runs[/{id}]`, `POST /api/runs/{id}/report` (bearer token), `GET /` dashboard,
  `GET /healthz`.
- Dispatchers: `github_actions` (default — the heavy, untrusted work runs on free ephemeral runners and
  reports back) or `inline` (bounded thread pool; use with the Docker sandbox).

## 8. Trade-offs

| Decision | Alternative | Why |
|---|---|---|
| Lexical + graph retrieval | embeddings / vector DB | zero infra, deterministic, strong on identifiers; embeddings are a drop-in re-ranker later |
| Search/replace edits | whole-file rewrites / unified diffs | fewer tokens, fewer hallucinated diffs, easy to validate |
| Single agent + deterministic pipeline | multi-agent swarm | predictable cost and behaviour, easy to evaluate and debug |
| GitHub Actions as compute | own workers | free, ephemeral, isolated, close to the code |
| JSONL traces | hosted tracing (Langfuse/OTel) | no dependency; trivially exported later |
