"""
/v1/chat contract, with the engine and conversation store replaced by
fakes so no database, MCP server or LLM is needed.
"""

from collections import OrderedDict
import uuid

from fastapi.testclient import TestClient

from mcp_broker import api
from mcp_broker.auth import TokenVerifier
from mcp_broker.chat_engine import ChatOutcome, ToolCallRecord
from mcp_broker.mcp_gateway import _forward_headers
from jwt_helpers import PUBLIC_KEY, make_token

NOW = "2026-12-25T10:00:00Z"


class FakeStore:
    def __init__(self):
        self.conversations = {}
        self.messages = []

    async def create_conversation(self, *, user_id):
        conversation_id = str(uuid.uuid4())
        self.conversations[conversation_id] = user_id
        return conversation_id

    async def exists(self, *, user_id, conversation_id):
        uuid.UUID(conversation_id)
        return self.conversations.get(conversation_id) == user_id

    async def get_recent_turns(self, *, user_id, conversation_id, limit):
        return [m for m in self.messages if m[0] == conversation_id]

    async def add_message(self, *, user_id, conversation_id, role, content):
        self.messages.append((conversation_id, role, content))

    async def list_recent_conversations(self, *, user_id, limit):
        return [
            {"id": id, "title": "t", "created_at": NOW, "updated_at": NOW, "message_count": 2}
            for id, owner in self.conversations.items()
            if owner == user_id
        ][:limit]

    async def get_all_messages(self, *, user_id, conversation_id):
        return [
            {"id": n, "role": m[1], "content": m[2], "created_at": NOW}
            for n, m in enumerate(self.messages)
            if m[0] == conversation_id and self.conversations[conversation_id] == user_id
        ]

    async def rename_conversation(self, *, user_id, conversation_id, title):
        self.renamed = title
        return self.conversations.get(conversation_id) == user_id

    async def delete_conversation(self, *, user_id, conversation_id):
        if self.conversations.get(conversation_id) != user_id:
            return False
        del self.conversations[conversation_id]
        return True


class FakeEngine:
    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = []

    async def answer(self, *, query, user, history, conversation_context):
        self.calls.append((query, user.user_id, list(history)))
        self.forwarded = dict(_forward_headers.get())
        self.user = user
        return self.outcome


class FakeResources:
    def __init__(self, engine):
        self.engine = engine
        self.tool_count = 2
        self.read_only_tool_count = 2
        self.llm_provider = "local"
        self.llm_model = "test-model"


def client_with(outcome):
    api.state.conversation_store = FakeStore()
    api.state.resources = FakeResources(FakeEngine(outcome))
    api.state.contexts = OrderedDict()
    api.state.verifier = TokenVerifier(PUBLIC_KEY)
    # No "with": the lifespan, which connects to real services, is skipped.
    return TestClient(api.app)


def ask(client, body, user="u1"):
    token = make_token(sub=user)
    return client.post("/v1/chat", json=body, headers={"Authorization": f"Bearer {token}"})


def test_answer_with_tool_calls_and_stored_messages():
    client = client_with(
        ChatOutcome(
            status="answered",
            answer="Line 2 has 9 machines.",
            query="Which machines are on Line 2?",
            tool_calls=[ToolCallRecord("brain", "getPlantLayout", {"line": "2"}, True)],
        )
    )
    response = ask(client, {"query": "Which machines are on Line 2?"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["answer"] == "Line 2 has 9 machines."
    assert body["tool_calls"] == [
        {"server": "brain", "tool": "getPlantLayout", "arguments": {"line": "2"}, "success": True}
    ]
    roles = [m[1] for m in api.state.conversation_store.messages]
    assert roles == ["user", "assistant"]


def test_follow_up_gets_history_and_only_owner_can_continue():
    client = client_with(ChatOutcome(status="answered", answer="ok", query="q"))
    first = ask(client, {"query": "q"}).json()
    ask(client, {"query": "follow up", "conversation_id": first["conversation_id"]})
    _, _, history = api.state.resources.engine.calls[-1]
    assert [m[1] for m in history] == ["user", "assistant"]

    other = ask(client, {"query": "x", "conversation_id": first["conversation_id"]}, user="u2")
    assert other.status_code == 404


def test_blocked_input_is_not_stored():
    client = client_with(ChatOutcome(status="input_blocked", answer="Not allowed."))
    body = ask(client, {"query": "bad"}).json()
    assert body["status"] == "input_blocked"
    assert body["answer"] == "Not allowed."
    assert api.state.conversation_store.messages == []


def test_no_answer_gives_a_hint():
    client = client_with(ChatOutcome(status="no_answer", query="q"))
    body = ask(client, {"query": "q"}).json()
    assert body["status"] == "no_answer"
    assert "machine" in body["answer"]


def test_llm_failure_is_502_and_bad_input_is_rejected():
    client = client_with(ChatOutcome(status="llm_error", error="timeout"))
    assert ask(client, {"query": "q"}).status_code == 502
    assert client.post("/v1/chat", json={"query": "q"}).status_code == 401
    assert ask(client, {"query": ""}).status_code == 422
    assert ask(client, {"query": "q", "conversation_id": "not-a-uuid"}).status_code == 400


def test_no_token_or_bad_token_is_401_and_wrong_role_is_403():
    client = client_with(ChatOutcome(status="answered", answer="ok", query="q"))
    missing = client.post("/v1/chat", json={"query": "q"})
    assert missing.status_code == 401
    assert missing.headers["WWW-Authenticate"] == "Bearer"
    # X-User-Id alone no longer identifies anyone.
    assert client.post("/v1/chat", json={"query": "q"}, headers={"X-User-Id": "u1"}).status_code == 401
    expired = make_token(expires_in=-120)
    assert client.post("/v1/chat", json={"query": "q"}, headers={"Authorization": f"Bearer {expired}"}).status_code == 401
    guest = make_token(roles=("ROLE_GUEST",))
    assert client.post("/v1/chat", json={"query": "q"}, headers={"Authorization": f"Bearer {guest}"}).status_code == 403
    assert api.state.resources.engine.calls == []


def test_token_identifies_the_user_and_is_passed_to_tools():
    client = client_with(ChatOutcome(status="answered", answer="ok", query="q"))
    token = make_token(sub="anita", roles=("ROLE_ADMIN",))
    response = client.post("/v1/chat", json={"query": "q"}, headers={"Fact-Auth-Token": f"Bearer {token}"})
    assert response.status_code == 200
    engine = api.state.resources.engine
    assert engine.user.user_id == "anita"
    assert engine.user.roles == {"admin"}
    assert engine.user.scopes == {"view_limits"}
    assert engine.forwarded == {"Fact-Auth-Token": f"Bearer {token}"}
    # Nothing leaks into calls made outside the request.
    assert _forward_headers.get() == {}


def test_health_names_the_llm():
    client = client_with(ChatOutcome(status="answered", answer="ok", query="q"))
    body = client.get("/health").json()
    assert (body["llm_provider"], body["llm_model"]) == ("local", "test-model")


def signed_in(client, method, path="", user="u1", **kwargs):
    headers = {"Authorization": f"Bearer {make_token(sub=user)}"}
    return client.request(method, f"/v1/conversations{path}", headers=headers, **kwargs)


def test_a_user_lists_opens_renames_and_deletes_a_conversation():
    client = client_with(ChatOutcome(status="answered", answer="9 machines.", query="How many?"))
    id = ask(client, {"query": "How many?"}).json()["conversation_id"]

    [listed] = signed_in(client, "GET").json()["conversations"]
    assert (listed["id"], listed["message_count"]) == (id, 2)
    opened = signed_in(client, "GET", f"/{id}").json()
    assert [(m["role"], m["content"]) for m in opened["messages"]] == [
        ("user", "How many?"),
        ("assistant", "9 machines."),
    ]
    assert signed_in(client, "PATCH", f"/{id}", json={"title": " Count "}).status_code == 204
    assert api.state.conversation_store.renamed == "Count"
    assert signed_in(client, "DELETE", f"/{id}").status_code == 204
    assert id not in api.state.contexts
    assert signed_in(client, "GET", f"/{id}").status_code == 404
    assert signed_in(client, "GET").json() == {"conversations": []}


def test_another_users_conversation_looks_missing():
    client = client_with(ChatOutcome(status="answered", answer="ok", query="q"))
    id = ask(client, {"query": "q"}).json()["conversation_id"]
    assert signed_in(client, "GET", user="u2").json() == {"conversations": []}
    for method, body in (("GET", None), ("PATCH", {"title": "x"}), ("DELETE", None)):
        assert signed_in(client, method, f"/{id}", user="u2", json=body).status_code == 404
    assert signed_in(client, "GET", f"/{id}").status_code == 200


def test_conversations_need_sign_in_and_valid_input():
    client = client_with(ChatOutcome(status="answered"))
    path = f"/v1/conversations/{uuid.uuid4()}"
    for method, url in (("GET", "/v1/conversations"), ("GET", path), ("PATCH", path), ("DELETE", path)):
        assert client.request(method, url).status_code == 401
    assert signed_in(client, "GET", "/not-a-uuid").status_code == 422
    assert signed_in(client, "GET", "?limit=0").status_code == 422
    assert signed_in(client, "PATCH", f"/{uuid.uuid4()}", json={"title": "  "}).status_code == 422


def test_a_conversation_deleted_while_answering_is_not_saved():
    client = client_with(ChatOutcome(status="answered", answer="ok", query="q"))
    store, engine = api.state.conversation_store, api.state.resources.engine
    answer = engine.answer

    async def answer_after_delete(**kwargs):
        store.conversations.clear()
        return await answer(**kwargs)

    engine.answer = answer_after_delete
    assert ask(client, {"query": "q"}).status_code == 404
    assert store.messages == []
