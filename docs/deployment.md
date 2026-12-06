# Deployment guide

Everything below runs on free tiers. Free-tier quotas change over time — check each provider's current
limits.

## A. GitHub Actions only (recommended, no servers)

1. Push this repository to GitHub as `kvinit07/autodev` (or keep it inside the target repo and use
   `uses: ./` like [.github/workflows/autodev.yml](../.github/workflows/autodev.yml)).
2. In each target repository add [examples/workflows/autodev.yml](../examples/workflows/autodev.yml) as
   `.github/workflows/autodev.yml`.
3. *Settings → Actions → General → Workflow permissions*: enable **"Allow GitHub Actions to create and approve
   pull requests"**.
4. Choose an LLM:
   - **GitHub Models (default, zero setup)** — the workflow's `models: read` permission lets `GITHUB_TOKEN`
     call the models API. Free-tier requests are small (~8k input tokens), which autodev handles with
     context compaction; best for small repositories and demos.
   - **Gemini (free tier, large context)** — create a key in Google AI Studio, then set the repository
     variable `AUTODEV_PROVIDER=gemini` and the secret `AUTODEV_API_KEY`.
   - **Cerebras (free tier, OpenAI's open-weight gpt-oss-120b, very fast)** — create a key at
     cloud.cerebras.ai, then set `AUTODEV_PROVIDER=cerebras` and the secret `AUTODEV_API_KEY`.
   - **Azure OpenAI (including deployments behind an API gateway)** — set `provider: azure`, `model:` to the
     deployment name and `base-url:` to the endpoint. Authenticate with an API key (`api-key:`), or, for
     gateways that issue short-lived tokens, with OAuth2 client credentials passed as step `env:`:

     ```yaml
     - uses: kvinit07/autodev@main
       with:
         provider: azure
         model: ${{ vars.AUTODEV_MODEL }}          # deployment name
         base-url: ${{ vars.AZURE_OPENAI_ENDPOINT }}
       env:
         OPENAI_API_VERSION: ${{ vars.OPENAI_API_VERSION }}
         AUTODEV_OAUTH_TOKEN_URL: ${{ vars.AUTODEV_OAUTH_TOKEN_URL }}
         AUTODEV_OAUTH_SCOPE: ${{ vars.AUTODEV_OAUTH_SCOPE }}
         AUTODEV_OAUTH_CLIENT_ID: ${{ vars.AUTODEV_OAUTH_CLIENT_ID }}
         AUTODEV_OAUTH_CLIENT_SECRET: ${{ secrets.AUTODEV_OAUTH_CLIENT_SECRET }}
         AUTODEV_EXTRA_HEADERS: ${{ secrets.AUTODEV_EXTRA_HEADERS }}   # e.g. {"projectId": "..."}
     ```

     The runner must be able to reach the endpoint (private gateways need a self-hosted runner).
     Reasoning deployments (o-series, GPT-5.x) are handled automatically: autodev sends
     `max_completion_tokens` and drops unsupported parameters such as `temperature`.
   - Any other provider — set `AUTODEV_PROVIDER`, `AUTODEV_MODEL` (variables) and `AUTODEV_API_KEY` (secret).
5. Create the `autodev` label, then label an issue or comment `/autodev`.

Notes

- PRs created with `GITHUB_TOKEN` do not trigger other workflows (a GitHub rule). autodev already ran the
  tests; to also run your CI on its PRs, pass a fine-grained PAT or GitHub App token as `github-token`.
- Non-Python projects: add the toolchain setup step (e.g. `actions/setup-node`) before the autodev step and
  a `.autodev.yml` with `setup`/`test` commands if auto-detection is not enough.
- Episodic memory is persisted between runs with `actions/cache`; traces are uploaded as artifacts.

## B. Jira without a server (Jira Automation → GitHub)

Create a Jira Automation rule:

- **Trigger:** *Field value changed → Labels* (or *Issue created*), condition: labels contain `autodev`.
- **Action:** *Send web request*
  - URL: `https://api.github.com/repos/OWNER/REPO/actions/workflows/autodev.yml/dispatches`
  - Method `POST`, headers `Authorization: Bearer <fine-grained PAT with Actions: write>`,
    `Accept: application/vnd.github+json`
  - Body: `{"ref": "main", "inputs": {"jira": "{{issue.key}}"}}`

Then add Jira credentials to the GitHub repository: variables `JIRA_BASE_URL`, `JIRA_EMAIL` (Cloud) and
secret `JIRA_API_TOKEN`. autodev reads the ticket, comments progress/PR links back on it, and (optionally)
transitions it via `AUTODEV_JIRA_REVIEW_TRANSITION`.

## C. Control plane (webhooks + dashboard)

The control plane receives GitHub/Jira webhooks, records runs, and dispatches work to GitHub Actions. It
needs ~100 MB of RAM.

### Render (free web service)

1. *New → Blueprint* → select this repository ([render.yaml](../render.yaml)).
2. Fill in `AUTODEV_GITHUB_TOKEN` (fine-grained PAT: *Actions: read & write*, *Metadata: read* on target
   repos), `AUTODEV_JIRA_REPO_MAP` (e.g. `{"PROJ": "acme/app"}`) and optionally `AUTODEV_DATABASE_URL`.
3. Free instances sleep when idle; the first webhook after a sleep may take ~1 minute (GitHub retries
   deliveries; duplicates are ignored).

### Persistent storage: Neon (free Postgres)

Create a project at neon.tech and set `AUTODEV_DATABASE_URL=postgresql://…?sslmode=require`. Without it the
store is SQLite inside the container (fine for demos, reset on redeploy).

### Other free hosts

- **Koyeb** — deploy the Dockerfile as a web service, port 8000, same environment variables.
- **Hugging Face Spaces (Docker)** — add `app_port: 8000` to the Space README metadata; set variables as
  Space secrets. The CPU basic tier also has enough memory for `AUTODEV_DISPATCH_MODE=inline`.

### Wire up the webhooks

- GitHub: *Repository/Org → Settings → Webhooks →* payload URL `https://<host>/webhooks/github`, content
  type JSON, secret = `AUTODEV_GITHUB_WEBHOOK_SECRET`, events *Issues* and *Issue comments*.
- Jira Cloud: *Settings → System → Webhooks →* URL `https://<host>/webhooks/jira` with the secret
  `AUTODEV_JIRA_WEBHOOK_SECRET` (or append `?token=<secret>`), events *Issue created/updated*.
- To show final results on the dashboard, set repository variable `AUTODEV_SERVER_URL` and secret
  `AUTODEV_SERVER_TOKEN` (= `AUTODEV_API_TOKEN`) in the target repositories.

### API

```bash
curl -X POST https://<host>/api/runs -H "Authorization: Bearer $AUTODEV_API_TOKEN" \
     -H 'Content-Type: application/json' -d '{"repo": "acme/app", "issue": 42}'
curl https://<host>/api/runs
```

## D. Self-hosted (inline mode)

```bash
docker compose up --build          # http://localhost:8000
```

Set `AUTODEV_DISPATCH_MODE=inline` to run jobs inside the server (clone → pipeline → PR). On shared hosts
also set `AUTODEV_SANDBOX=docker` so agent commands run in hardened throwaway containers (requires access
to a Docker daemon).
