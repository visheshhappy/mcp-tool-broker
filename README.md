# mcp-tool-broker

Answers plant questions by calling predefined Factigent APIs. Check the question (guardrails) →
find candidate APIs in the catalogue → LLM picks an API and fills parameters → schema validation →
call the API through an MCP server → check its data → LLM answers → check the answer.

Only GET operations are exposed as tools by default (`OPENAPI_ALLOWED_METHODS`), so the LLM
can read data but never train, delete or start jobs.

## Run with Docker

One command starts everything: the broker store, the Analytics API, both MCP servers, the tool catalogue
and the chat API. To run the pieces yourself instead, see [Run locally](#run-locally).

1. Clone the `factigent` repo next to this one, or set `ANALYTICS_API_DIR` in `.env` to its
   `factigent-analytics-api` folder.
2. Create `.env` as in [One-time setup](#1-one-time-setup). Fill in `CLICKHOUSE_URL` too, and
   `CLICKHOUSE_USER` and `CLICKHOUSE_PASSWORD` if your ClickHouse needs them.
3. Stop any copies you started by hand. They use the same ports (8090, 8100).
4. Start it:

```bash
docker compose up --build
```

It is ready when `docker compose ps` shows `chat-api` as healthy. The chat API is on
<http://127.0.0.1:8100> and the Analytics API on <http://127.0.0.1:8090>; `CHAT_PORT` and
`ANALYTICS_PORT` change that. The first build downloads base images and packages, and takes a few minutes.

- **Without a login**, on your own machine only: put `AUTH_DISABLED=true` and
  `BRAIN_AUTH_ENABLED=false` in `.env`. The CLI needs this:

  ```bash
  docker compose exec chat-api python -m mcp_broker.cli
  ```

- **After an API or the code changes**, run `docker compose up --build` again. It reloads the tools.
- **Local LLM:** `LLM_PROVIDER=local docker compose up` uses Ollama on your machine. For another
  server, set `DOCKER_LOCAL_LLM_BASE_URL`. `LOCAL_LLM_BASE_URL` is not used in Docker.
- **An API on your own machine** is at `host.docker.internal`, not `127.0.0.1`, in the addresses you
  put in `.env`.
- **Stop it** with `docker compose down`. Stored conversations are kept; adding `-v` deletes them.

## Run locally

Five pieces: the broker store (Postgres + pgvector), one MCP server per API source, the
tool sync, the tool embeddings, and the broker itself (CLI or HTTP API).

### 1. One-time setup

Needs Python 3.11+, Docker, and the Factigent Analytics API (`factigent-analytics-api` in the
`factigent` repo; its README says how to start it).
After pulling new code, run the `pip install` line again.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create `.env` from the example:

```bash
cp .env.example .env
```

Then fill in these. The rest works as it is:

| Setting | What to put there |
|---|---|
| `DATABASE_URL` | Replace `<db-password>` with `POSTGRES_PASSWORD` from `docker-compose.yml` |
| `LLM_API_KEY` | Your OpenAI key. Leave it empty to use only a [local LLM](#local-llm) |
| `OPENAPI_SOURCES_JSON` | Replace `<predictive-maintenance-host>:<port>`, twice. Ask the team lead for them |
| `FACTIGENT_JWT_PUBLIC_KEY_PATH` | Full path to `api-gateway/factigent-gateway/src/main/resources/public_key.der` in the `factigent` repo. It is a public key, not a secret |

`.env` is git-ignored. This repo is public, so keep keys, passwords and server addresses in `.env`
only.

### 2. Broker store

```bash
docker compose up -d postgres
docker exec -i factigent_pgvector psql -U factigent_app -d factigent_chatbot < scripts/init_db.sql
```

### 3. MCP server for each API source (keep each running in its own terminal)

**Shortcut:** `scripts/run_local.sh` does steps 3 and 5 (chat API) in one terminal. It starts
an MCP server for every source in `MCP_SERVERS_JSON`, then the chat API on 8100 (`CHAT_PORT`
to change it), and Ctrl+C stops them all. Add `--sync` to also run step 4 before the chat API
starts. Before starting anything, it checks that each API's spec can be read and each port is
free. Start the APIs and the pgvector store yourself first. Each output line is prefixed with
the process name. The manual steps below do the same thing one process per terminal.

```bash
scripts/run_local.sh            # MCP servers + chat API; loads the tool catalogue the first time
scripts/run_local.sh --sync     # after an API changes: also reload the tool catalogue
```

Add `--llm local` to use a [local LLM](#local-llm). On Windows, run it in WSL or follow the manual
steps below.

`.env` lists two sources. `OPENAPI_SOURCES_JSON` says where each API's spec lives, and
`MCP_SERVERS_JSON` says which port its MCP server listens on:

| Source | API it wraps | MCP server |
|---|---|---|
| `predictive_maintenance` | Predictive Maintenance API (dev cluster) | `http://127.0.0.1:8001/mcp` |
| `analytics` | Factigent Analytics API, run locally on 8080. Its `/api/v1/d/api-docs/chat` spec lists only the operations meant for the chat | `http://127.0.0.1:8005/mcp` |

Start the Analytics API first: its MCP server reads the API's spec once at startup.

Terminal 1:

```bash
source .venv/bin/activate
cd src
OPENAPI_SOURCE_NAME=predictive_maintenance MCP_PORT=8001 python -m mcp_broker.mcp_server
```

Terminal 2:

```bash
source .venv/bin/activate
cd src
OPENAPI_SOURCE_NAME=analytics MCP_PORT=8005 python -m mcp_broker.mcp_server
```

Each prints how many operations it exposes. Every source in `MCP_SERVERS_JSON` must be
running before step 4: the sync stops at the first server it can't reach. To add a source,
give it a name, add it to both JSON settings, and start its server on a new port.

When an API changes (for example a new Analytics API endpoint), restart its MCP server, then
re-run step 4. It also removes tools that no longer exist.

### 4. Load the tool catalogue (terminal 3; re-run whenever an API changes)

```bash
source .venv/bin/activate
cd src
python -m mcp_broker.sync_tools
python -m mcp_broker.embed_tools
```

### 5. Ask questions

The CLI and the chat API run the same flow (`src/mcp_broker/chat_engine.py`): input
guardrails, tool retrieval, the LLM picks and calls tools over MCP, guardrails on their results,
the LLM answers, output guardrails.

Interactive CLI:

```bash
python -m mcp_broker.cli
```

Chat API (from `src`, with the MCP servers running):

```bash
uvicorn mcp_broker.api:app --port 8100
```

Every `/v1/chat` call needs the user's Factigent login token, the same token the Factigent app
sends to its API gateway:

```bash
curl -s -X POST http://127.0.0.1:8100/v1/chat -H 'Content-Type: application/json' -H "Authorization: Bearer $TOKEN" -d '{"query":"Which machines are on Line 2?"}'
```

The response has `answer`, `status` (`answered`, `input_blocked` or `no_answer`),
`tool_calls` (which APIs were called, with their arguments) and `conversation_id`. Send the
`conversation_id` back to ask a follow-up in the same conversation; only the user who started
it can continue it. A failed LLM call returns 502. `GET /health` shows how many tools were
loaded, and `/docs` has the OpenAPI page.

**Past conversations** need the same token, and a user reaches only their own (404 otherwise):

| Request | What it does |
|---|---|
| `GET /v1/conversations?limit=50` | Lists them, latest first, with title and number of messages (at most 200) |
| `GET /v1/conversations/{id}` | All its messages, oldest first |
| `PATCH /v1/conversations/{id}` with `{"title": "..."}` | Renames it |
| `DELETE /v1/conversations/{id}` | Deletes it and its messages for good |

Blocked questions and failed LLM calls are not saved. Nothing deletes old conversations automatically.

- **The chat can ask back.** Asked "What is the temperature of the machine?", it replies "Which
  machine do you mean?" with no `tool_calls`. Send the user's reply with the same `conversation_id`.
- **Follow-ups are completed first.** One short LLM call turns the reply "Capsule_Filling" into "What is
  the temperature of Capsule_Filling?" before the tools are searched. The conversation keeps the user's words.
  "And the 24 hours before that?" becomes "between 48 and 24 hours ago", and the code works out its dates.
- **Off-topic questions** get a fixed reply. When there is no data for a question about the
  factory, the reply says what can't be looked up.
- **Tools load at startup.** After `sync_tools` and `embed_tools`, restart the API.
- **`BROKER_DEBUG=true`** prints the retrieval shortlist and each tool decision, like the CLI.

### Sign-in

The chat API accepts only tokens issued by the Factigent auth service (`src/mcp_broker/auth.py`):

- **Checks:** RS256 signature with the auth service's public key
  (`FACTIGENT_JWT_PUBLIC_KEY_PATH`), expiry, issuer `http://factigent.com`, and one of the roles
  in `CHAT_ALLOWED_ROLES`. The payload may be DEFLATE-compressed, as the auth service sends it.
- **Header:** `Authorization: Bearer <token>`, or `Fact-Auth-Token: Bearer <token>` as at the
  Factigent gateway.
- **Errors:** no token, a bad signature, an expired token or another issuer → 401; a role outside
  the list → 403.
- **The user:** `sub` names the user who owns the conversation. Token roles (without `ROLE_`)
  and permissions are what tool policies in `config/tool_policies.json` can require.
- **Passed on:** the token goes with every tool call as `Fact-Auth-Token`, and the MCP servers
  forward only that header to their API. The Analytics API checks it again and shows only the sites
  in the token's `locationaccess` claim.
- **Local testing without a token:** `AUTH_DISABLED=true` lets any caller in and trusts
  `X-User-Id`. Run the Analytics API with `BRAIN_AUTH_ENABLED=false` too. Never use either in a
  shared environment.

The CLI doesn't sign in. It calls the MCP servers directly, so it only works against an
Analytics API running with `BRAIN_AUTH_ENABLED=false`.

## Troubleshooting

- **Docker: `dependency failed to start`:** run `docker compose logs` with the service it names. For
  `mcp-predictive-maintenance`, the host in `OPENAPI_SOURCES_JSON` is a placeholder or can't be reached.
- **Docker: Analytics questions fail but others work:** ClickHouse can't be reached. Check `CLICKHOUSE_URL`
  and your VPN.
- **`Can't read the predictive_maintenance API spec`** from `run_local.sh`: the host in
  `OPENAPI_SOURCES_JSON` is still a placeholder, or you can't reach that server.
- **`No tool embeddings exist for the configured embedding model`:** the tool search index was
  built with another model. Run `scripts/run_local.sh --sync`, or step 4.
- **`RuntimeError: Client failed to connect: All connection attempts failed`** in `sync_tools`,
  the CLI or the chat API: one of the MCP servers in `MCP_SERVERS_JSON` isn't running. The
  "Configured MCP servers" lines show the URLs; start the missing one (step 3). Check with
  `lsof -nP -iTCP:8001 -iTCP:8005 -sTCP:LISTEN`.
- **401 from the chat API:** the token is missing, expired, signed with another key, or
  `FACTIGENT_JWT_PUBLIC_KEY_PATH` points at the wrong key. The `detail` says which.
- **Analytics tools fail with 401 in `tool_calls`:** the Analytics API uses a different public key
  from the chat API, or its MCP server was started before this version and doesn't forward the
  token. Restart it.
- **Analytics tools fail with 503 "Sign-in is not set up":** the Analytics API can't read the key at
  `FACTIGENT_JWT_PUBLIC_KEY_PATH`.
- **An Analytics API endpoint is missing from answers:** it isn't in `/api/v1/d/api-docs/chat`, or the MCP
  server still has the old spec. Restart it after the Analytics API, re-run `sync_tools` and `embed_tools`, then restart the
  CLI or chat API.
- **`FastMCPDeprecationWarning: Accessing Tool.inputSchema is deprecated`:** harmless.

## Questions to test with (predictive-maintenance API)

| Question | Expected tool |
|---|---|
| How many machines are there? | `/dashboard/machine-count` |
| List all machines | `/dashboard/machine-names` |
| How many healthy, warning and critical machines are there? | `/dashboard/summary` |
| Which machines are most at risk? | `/dashboard/top-risky-machines` |
| Show the latest alarms for Capsule_Polishing | `/dashboard/live-alarms` |
| Show the health trend of Capsule_Filling last week | `/dashboard/health-trend` |

## Questions to test with (Analytics API)

| Question | Expected tool |
|---|---|
| Which machines are on Line 2? | `getPlantLayout` |
| What does the Tablet_Coating machine measure? | `listMachineParameters` |
| What was the brush RPM of Capsule_Polishing in the last 24 hours? | `getParamTrend` |
| Compare Capsule_Filling's vacuum pressure and motor current over the last 8 hours | `compareMachineParams` |
| When was Capsule_Polishing's brush RPM highest today? | `getParamExtremes` |
| How long was Blister_Packaging's sealing temperature above 25 today? | `getParamTimeOutsideRange` |
| Was Capsule_Polishing's brush RPM higher today than yesterday? | `compareParamPeriods` |
| What is the health of Capsule_Filling? | `getMachineParameterHealth` |
| Is Capsule_Filling getting healthier or worse this week? | `getMachineHealthHistory` |
| What is the OEE of MACH-1? | `getOeeSummary` |
| What is our first-pass yield today? | `getPanelKpis` |
| Which shift is running now? | `listShifts` |

## Local LLM

The broker can use OpenAI or models on your own machine. Both sets of settings stay in `.env`;
`LLM_PROVIDER` picks one when the chat API, the CLI or `embed_tools` starts:

| `LLM_PROVIDER` | Choosing tools and writing answers | Tool search |
|---|---|---|
| `openai` (default) | `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_REASONING_EFFORT` | `EMBEDDING_*` |
| `local` | `LOCAL_LLM_BASE_URL`, `LOCAL_LLM_MODEL`, `LOCAL_LLM_REASONING_EFFORT` | `LOCAL_EMBEDDING_MODEL` |

With `local` the broker sends nothing to OpenAI and needs no OpenAI key. A missing local setting
or server is an error; it never falls back to OpenAI. Optional: `LOCAL_LLM_API_KEY`,
`LOCAL_LLM_TIMEOUT_SECONDS`, `LOCAL_LLM_TEMPERATURE` (0, the steadiest), and
`LOCAL_EMBEDDING_BASE_URL` when another server serves the embedding model.

Install [Ollama](https://ollama.com) and name the models in `.env`. `LOCAL_LLM_MODEL` takes any
Ollama model name; no name is fixed in the code:

```bash
LOCAL_LLM_MODEL=qwen3.5:4b
LOCAL_EMBEDDING_MODEL=qwen3-embedding:0.6b
```

`scripts/run_local.sh --llm local` uses the models if they are there and downloads them if not
(about 5 GB for these two). To do only that, run `python -m mcp_broker.local_models` from `src`
with `LLM_PROVIDER=local`. On a server without internet, copy Ollama's model folder there first.

Then choose for one run, without editing `.env`:

```bash
scripts/run_local.sh --llm local
scripts/run_local.sh --llm openai
scripts/run_local.sh --llm local --model llama3.2   # try another local LLM
```

`GET /health` and the metrics line name the LLM in use. Any server with the OpenAI API works,
such as vLLM.

- **Context size.** Ollama may default to 4096 tokens and cut longer prompts without an error. So
  the broker makes a copy of the model with `LOCAL_LLM_CONTEXT_TOKENS` (32768), named like
  `factigent-qwen3.5-4b-ctx32768`. It shares the model's files and takes no extra disk space. For
  other servers, set the context size there and use `LOCAL_LLM_CONTEXT_TOKENS=0`.
- **Test a new model before relying on it.** Small models differ a lot in how well they choose
  tools.
- **The tool search index holds one model at a time.** `run_local.sh` rebuilds it when the model
  changed, which takes a few seconds. If you start the chat API yourself, run
  `python -m mcp_broker.embed_tools` with the same `LLM_PROVIDER` first. Two chat APIs with
  different providers can't share a database.
- **An embedding model must return 256 dimensions**, the size of the database column.

To prove it on macOS, start the chat API with every connection outside this machine blocked:

```bash
cd src
sandbox-exec -f ../config/local-only.sb uvicorn mcp_broker.api:app --port 8100
```

The MCP servers stay outside the sandbox because they call the Factigent APIs.

## Guardrails

Small checks run at three points. They are fixed rules: offline, no model, about a millisecond per
question. `.env` chooses them:

| Setting | Runs on | Default checks |
|---|---|---|
| `GUARDRAILS_INPUT` | the question, before the LLM sees it or it is saved | `too_long`, `secrets`, `personal_data`, `prompt_injection` |
| `GUARDRAILS_TOOL_RESULT` | every text in an API result, before the LLM sees it | `secrets`, `prompt_injection` |
| `GUARDRAILS_OUTPUT` | the answer, before the user sees it or it is saved | `secrets`, `internal_addresses`, `prompt_leak` |

- A bad question is refused with a reason. In results and answers, the bad part is masked; an
  answer that quotes our instructions is refused.
- `name:log` only records what a check finds, for trying it out. `GUARDRAILS_ENABLED=false` turns
  everything off. An unknown name stops the start, and a check that crashes refuses the text.
- The metrics line has `guardrail_reason` and `guardrail_findings`, never the text itself.
- `secrets` uses the key formats from [detect-secrets](https://github.com/Yelp/detect-secrets).
- `personal_data` can also run on results and answers. It is off there by default, because it
  would hide the contact details in user lists that the user may see.
- `prompt_injection` knows common English wordings, not every trick. The real limits are in the
  code: read-only tools, called with the user's own login.

**Add a check:** add a file to `src/mcp_broker/guardrails/checks/` and name it in `.env`.

```python
@register
class NoShouting(Check):
    name = "no_shouting"
    stages = frozenset({"input"})

    def run(self, text, stage):
        return Finding(message="Quietly, please.") if text.isupper() else None
```

**Optional model-based checks** from [Guardrails AI](https://www.guardrailsai.com):
`hub_toxic_language`, `hub_jailbreak` and `hub_topic`. They need internet and a free token to
install, and add time to every question:

```bash
pip install "guardrails-ai>=0.6"
guardrails configure
guardrails hub install hub://guardrails/toxic_language hub://guardrails/detect_jailbreak \
  hub://guardrails/restricttotopic
```

## Time and tokens

Every `/v1/chat` request that passes sign-in ends as one JSON line in the chat API's output,
prefixed `[chat]` under `scripts/run_local.sh`. That script also appends it to
`logs/chat-metrics.jsonl`; with plain `uvicorn`, set `CHAT_METRICS_FILE` to get a file. The line
has:

- **`total_ms` and `steps`:** time in total and per step: `load_conversation`,
  `input_guardrails`, `complete_question` (follow-ups only), `search_tools`, `choose_tool`,
  `call_tool`, `tool_result_guardrails`, `check_if_done`, `write_answer`, `output_guardrails`,
  `save_messages`. A step that runs more than once is added up, with its number of `calls`. `other_ms` is time outside every step.
- **`tools`:** each API tool called, with its time and success.
- **`llm`:** calls and tokens as reported by the model. `cached_input_tokens` and
  `reasoning_tokens` are parts of the input and output counts. `failed_attempts` counts calls
  that failed and were tried again.
- **`status`, `guardrail_reason` and `guardrail_findings`:** how it ended, and what the
  guardrails refused or masked. `http_502` is a failed LLM call.

It never holds the question, the answer, tool arguments, the user or a token. Use
`conversation_id` to find the stored messages.

Average, p50, p95 and maximum over the logged requests (from `src`):

```bash
python -m mcp_broker.chat_metrics
```

## Checking what happened

```bash
docker exec -it factigent_pgvector psql -U factigent_app -d factigent_chatbot
```

```sql
SELECT server_name, COUNT(*), COUNT(embedding) FROM mcp_tools GROUP BY 1;
SELECT role, LEFT(content, 120), created_at FROM conversation_messages ORDER BY id DESC LIMIT 10;
```

## Tests

```bash
PYTHONPATH=src:tests python -m pytest tests
```
