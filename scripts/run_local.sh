#!/usr/bin/env bash
# Start the broker locally in one terminal: one MCP server per source in
# MCP_SERVERS_JSON, then the chat API. Ctrl+C stops them all.
#
#   scripts/run_local.sh          start the MCP servers and the chat API
#   scripts/run_local.sh --llm local|openai
#                                 choose where the models run, the LLM and
#                                 tool search; otherwise LLM_PROVIDER in .env
#   scripts/run_local.sh --sync   also reload the tool catalogue (sync_tools +
#                                 embed_tools) before the chat API starts
#
# Settings come from .env, as for the other commands. CHAT_PORT (default 8100)
# sets the chat API's port. The APIs themselves (the Brain API, Predictive
# Maintenance) and the pgvector store must already be running.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHAT_PORT="${CHAT_PORT:-8100}"
SYNC=false
while [ $# -gt 0 ]; do
    case "$1" in
        --sync) SYNC=true ;;
        --llm)
            case "${2:-}" in
                openai|local) export LLM_PROVIDER="$2"; shift ;;
                *) echo "--llm needs openai or local" >&2; exit 2 ;;
            esac ;;
        -h|--help) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown option: $1 (see --help)" >&2; exit 2 ;;
    esac
    shift
done

if [ ! -f "$ROOT/.venv/bin/activate" ]; then
    echo "No .venv in $ROOT. Create it first (README, step 1)." >&2
    exit 1
fi
# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"
cd "$ROOT/src"
export PYTHONUNBUFFERED=1
# One line per chat request: time and tokens. Summary: see README, "Time and tokens".
export CHAT_METRICS_FILE="${CHAT_METRICS_FILE:-$ROOT/logs/chat-metrics.jsonl}"

# Stop everything this script started when it exits or on Ctrl+C.
trap 'trap - INT TERM EXIT; echo; echo "Stopping..."; pkill -TERM -P $$ 2>/dev/null; wait 2>/dev/null' INT TERM EXIT

port_open() { (echo >"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }

wait_for_port() { # name port pid
    for _ in $(seq 1 90); do
        if port_open "$2"; then return 0; fi
        if ! kill -0 "$3" 2>/dev/null; then
            echo "$1 exited during startup; see its output above." >&2
            exit 1
        fi
        sleep 1
    done
    echo "$1 did not start listening on port $2 within 90 seconds." >&2
    exit 1
}

# Prefix each line with the process name so the output stays readable.
run() { # name command...
    local name="$1"; shift
    "$@" 2>&1 | awk -v p="[$name] " '{ print p $0; fflush() }' &
}

# name, port and spec URL of every MCP server, read from .env.
SOURCES="$(python - <<'EOF'
import json, os, sys
from urllib.parse import urlparse
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.getcwd()), ".env"))
servers = json.loads(os.environ.get("MCP_SERVERS_JSON") or "{}")
sources = json.loads(os.environ.get("OPENAPI_SOURCES_JSON") or "{}")
if not servers:
    sys.exit("MCP_SERVERS_JSON is empty: nothing to start.")
for name, url in servers.items():
    if name not in sources:
        sys.exit(f"'{name}' is in MCP_SERVERS_JSON but not in OPENAPI_SOURCES_JSON.")
    parsed = urlparse(url)
    if parsed.hostname not in ("127.0.0.1", "localhost"):
        sys.exit(f"'{name}' MCP server is at {url}; this script only starts local ones.")
    print(name, parsed.port, sources[name]["openapi_url"])
EOF
)"

# Check everything before starting anything.
while read -r name port spec; do
    if port_open "$port"; then
        echo "Port $port ($name MCP server) is already in use. Stop the old server first:" >&2
        echo "  lsof -nP -iTCP:$port -sTCP:LISTEN" >&2
        exit 1
    fi
    if ! curl -s -f -o /dev/null --max-time 10 "$spec"; then
        echo "Can't read the $name API spec at $spec. Start that API first." >&2
        exit 1
    fi
done <<<"$SOURCES"
if port_open "$CHAT_PORT"; then
    echo "Port $CHAT_PORT (chat API) is already in use. Stop the old one, or set CHAT_PORT." >&2
    exit 1
fi

# With the local LLM, check that it is there and load it into memory, so that
# the first question doesn't wait for that.
python - <<'EOF'
import sys

import httpx

from mcp_broker.settings import get_settings

try:
    llm = get_settings().active_llm
    embedding = get_settings().active_embedding
except RuntimeError as exc:
    sys.exit(str(exc))
print(f"LLM: {llm.model} ({llm.provider})")
print(f"Tool search: {embedding.model} ({llm.provider})")
if llm.provider == "local":
    try:
        response = httpx.post(
            f"{llm.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {llm.api_key}"},
            json={
                "model": llm.model,
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 5,
            },
            timeout=llm.timeout_seconds,
        )
    except httpx.HTTPError as exc:
        sys.exit(f"No local LLM server at {llm.base_url} ({exc}). Start Ollama first.")
    if response.status_code != 200:
        sys.exit(
            f"The local LLM server can't run {llm.model}: {response.text[:300]}\n"
            "See README, 'Local LLM'."
        )
EOF

while read -r name port spec; do
    echo "Starting the $name MCP server on port $port"
    run "$name" env OPENAPI_SOURCE_NAME="$name" MCP_PORT="$port" python -m mcp_broker.mcp_server
    wait_for_port "$name MCP server" "$port" "$!"
done <<<"$SOURCES"

if [ "$SYNC" = true ]; then
    echo "Reloading the tool catalogue"
    python -m mcp_broker.sync_tools 2>&1 | awk '{ print "[sync] " $0; fflush() }'
    python -m mcp_broker.embed_tools 2>&1 | awk '{ print "[sync] " $0; fflush() }'
fi

# Tool search needs the tools embedded with the model in use. Quick when they
# already are.
if [ "$SYNC" = false ]; then
    echo "Checking the tool search index"
    python -m mcp_broker.embed_tools 2>&1 | awk '/^Embedding model:|^Embeddings generated:|Error|error/ { print "[index] " $0; fflush() }'
fi

echo "Starting the chat API on port $CHAT_PORT"
run chat uvicorn mcp_broker.api:app --port "$CHAT_PORT"
wait_for_port "chat API" "$CHAT_PORT" "$!"

echo
echo "Ready. Chat API: http://127.0.0.1:$CHAT_PORT/v1/chat (docs at /docs). Ctrl+C stops everything."
wait
