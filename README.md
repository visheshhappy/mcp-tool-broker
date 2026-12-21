# mcp-tool-broker

Answers plant questions by calling predefined Factigent APIs. Guardrails → find candidate
APIs in the catalogue → LLM picks an API and fills parameters → schema validation → call the
API through an MCP server → answer.

Only GET operations are exposed as tools by default (`OPENAPI_ALLOWED_METHODS`), so the LLM
can read data but never train, delete or start jobs.

## Run locally

Five pieces: the broker store (Postgres + pgvector), one MCP server per API source, the
tool sync, the tool embeddings, and the broker itself (CLI or HTTP API).

### 1. One-time setup

Needs Python 3.11+ and Docker.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Guardrails uses validators from the Guardrails Hub, which needs a free token from
https://hub.guardrailsai.com/keys:

```bash
guardrails configure
guardrails hub install hub://guardrails/detect_jailbreak hub://guardrails/detect_pii \
  hub://guardrails/restricttotopic hub://guardrails/secrets_present hub://guardrails/toxic_language
```

Create `.env` from the example and set `LLM_API_KEY`:

```bash
cp .env.example .env
```

### 2. Broker store

```bash
docker compose up -d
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
scripts/run_local.sh            # MCP servers + chat API
scripts/run_local.sh --sync     # also reload the tool catalogue (after an API changes)
```


`.env` lists two sources. `OPENAPI_SOURCES_JSON` says where each API's spec lives, and
`MCP_SERVERS_JSON` says which port its MCP server listens on:

| Source | API it wraps | MCP server |
|---|---|---|
| `predictive_maintenance` | Predictive Maintenance API (dev cluster) | `http://127.0.0.1:8001/mcp` |
| `brain` | Factigent Brain API, run locally from `factigent-brain-api` on 8090 | `http://127.0.0.1:8004/mcp` |

Start the Brain API first: its MCP server reads the API's spec once at startup.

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
OPENAPI_SOURCE_NAME=brain MCP_PORT=8004 python -m mcp_broker.mcp_server
```

Each prints how many operations it exposes. Every source in `MCP_SERVERS_JSON` must be
running before step 4: the sync stops at the first server it can't reach. To add a source,
give it a name, add it to both JSON settings, and start its server on a new port.

When an API changes (for example a new Brain API endpoint), restart its MCP server, then
re-run step 4.

### 4. Load the tool catalogue (terminal 3; re-run whenever an API changes)

```bash
source .venv/bin/activate
cd src
python -m mcp_broker.sync_tools
python -m mcp_broker.embed_tools
```

### 5. Ask questions

The CLI and the chat API run the same flow (`src/mcp_broker/chat_engine.py`): input
guardrails, tool retrieval, the LLM picks and calls tools over MCP, the LLM answers, output
guardrails.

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
  forward only that header to their API. The Brain API checks it again and shows only the sites
  in the token's `locationaccess` claim.
- **Local testing without a token:** `AUTH_DISABLED=true` lets any caller in and trusts
  `X-User-Id`. Run the Brain API with `BRAIN_AUTH_ENABLED=false` too. Never use either in a
  shared environment.

The CLI doesn't sign in. It calls the MCP servers directly, so it only works against a Brain API
running with `BRAIN_AUTH_ENABLED=false`.

## Troubleshooting

- **`RuntimeError: Client failed to connect: All connection attempts failed`** in `sync_tools`,
  the CLI or the chat API: one of the MCP servers in `MCP_SERVERS_JSON` isn't running. The
  "Configured MCP servers" lines show the URLs; start the missing one (step 3). Check with
  `lsof -nP -iTCP:8001 -iTCP:8004 -sTCP:LISTEN`.
- **401 from the chat API:** the token is missing, expired, signed with another key, or
  `FACTIGENT_JWT_PUBLIC_KEY_PATH` points at the wrong key. The `detail` says which.
- **Brain tools fail with 401 in `tool_calls`:** the Brain API uses a different public key from
  the chat API, or the brain MCP server was started before this version and doesn't forward the
  token. Restart it.
- **A Brain API endpoint is missing from answers:** the brain MCP server still has the old
  spec. Restart it after the Brain API, re-run `sync_tools` and `embed_tools`, then restart the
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

## Questions to test with (Brain API)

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

## Checking what happened

```bash
docker exec -it factigent_pgvector psql -U factigent_app -d factigent_chatbot
```

```sql
SELECT server_name, COUNT(*), COUNT(embedding) FROM mcp_tools GROUP BY 1;
SELECT role, LEFT(content, 120), created_at FROM conversation_messages ORDER BY id DESC LIMIT 10;
```
