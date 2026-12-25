"""
Factigent chat API: the broker's tool workflow over HTTP.

POST /v1/chat answers one question, using the same engine as the CLI
(mcp_broker.chat_engine). Conversations are stored in PostgreSQL, so a
client continues one by sending back the conversation_id it was given.
/v1/conversations lists, opens, renames and deletes the user's own.

Every request except /health needs the user's Factigent login token
(Authorization: Bearer <jwt>); see mcp_broker.auth. The token is passed on
to the APIs the tools call, so each API sees the same user.

Run:
    PYTHONPATH=src uvicorn mcp_broker.api:app --port 8100
"""

from __future__ import annotations

import os
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, StringConstraints

from mcp_broker import chat_metrics
from mcp_broker.auth import (
    AuthError,
    ForbiddenError,
    Identity,
    TokenVerifier,
    auth_disabled,
    extract_token,
)
from mcp_broker.chat_engine import EngineResources, build_engine
from mcp_broker.conversation_store import ConversationStore
from mcp_broker.db import Database
from mcp_broker.guardrails import Guardrails
from mcp_broker.mcp_gateway import forwarding_headers
from mcp_broker.models import UserContext
from mcp_broker.settings import get_settings

MAX_HISTORY_TURNS = 10

# Identifiers found in earlier tool results, per conversation, so that a
# follow-up like "and its motor current?" can reuse the machine. Kept in
# memory: lost on restart, which only means the LLM asks again.
MAX_CONTEXTS_IN_MEMORY = 1000

NO_ANSWER_MESSAGE = (
    "I could not find data to answer that. Try naming the machine and "
    "the parameter, for example \"What is the brush RPM of "
    "Capsule_Polishing today?\"."
)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10_000)
    conversation_id: str | None = Field(
        default=None,
        description="Leave out to start a new conversation.",
    )


class ToolCall(BaseModel):
    server: str
    tool: str
    arguments: dict[str, Any]
    success: bool


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    status: Literal["answered", "input_blocked", "no_answer"] = Field(
        description=(
            "answered: answer is the reply. input_blocked: the question "
            "was refused by the input guardrails and answer says why. "
            "no_answer: no API returned data that could answer it."
        )
    )
    tool_calls: list[ToolCall] = Field(
        default_factory=list,
        description="The API tools called to produce the answer, in order.",
    )


class Conversation(BaseModel):
    id: str
    title: str = Field(description="The first question, shortened, unless renamed.")
    created_at: datetime
    updated_at: datetime
    message_count: int


class ConversationList(BaseModel):
    conversations: list[Conversation]


class Message(BaseModel):
    id: int
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime


class ConversationMessages(BaseModel):
    id: str
    messages: list[Message] = Field(description="Oldest first.")


class RenameRequest(BaseModel):
    title: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
    ]


class HealthResponse(BaseModel):
    status: str
    llm_provider: str = Field(description="openai or local (LLM_PROVIDER).")
    llm_model: str
    tools: int
    read_only_tools: int


class AppState:
    """Objects created once at startup and shared by every request."""

    db: Database
    conversation_store: ConversationStore
    resources: EngineResources
    contexts: OrderedDict[str, dict[str, list[Any]]]
    # None only when AUTH_DISABLED=true (local testing).
    verifier: TokenVerifier | None


state = AppState()


def _debug_enabled() -> bool:
    return os.getenv("BROKER_DEBUG", "false").strip().casefold() in {
        "1",
        "true",
        "yes",
        "on",
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    chat_metrics.configure_logging()

    if auth_disabled():
        print(
            "WARNING: AUTH_DISABLED=true. /v1/chat accepts any caller and "
            "trusts X-User-Id. Local testing only."
        )
        state.verifier = None
    else:
        state.verifier = TokenVerifier.from_environment()

    # Before anything is opened: a wrong check name must stop the start.
    guardrails = Guardrails(settings)

    state.db = Database()
    await state.db.open()
    state.resources = None  # type: ignore[assignment]

    try:
        state.conversation_store = ConversationStore(state.db)
        await state.conversation_store.ensure_schema()

        state.resources = await build_engine(
            settings=settings,
            db=state.db,
            guardrails=guardrails,
            debug=_debug_enabled(),
        )
        state.contexts = OrderedDict()

        print(
            f"Factigent chat API ready: {state.resources.tool_count} tools, "
            f"{state.resources.read_only_tool_count} read-only. "
            f"LLM: {state.resources.llm_model} ({state.resources.llm_provider})."
        )
        print(f"Guardrails: {guardrails.describe()}")

        yield
    finally:
        if getattr(state, "resources", None) is not None:
            await state.resources.close()

        await state.db.close()


app = FastAPI(
    title="Factigent Chat API",
    description=(
        "Ask plant questions in plain language. The broker picks the "
        "Factigent APIs that can answer, calls them, and replies."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
async def root() -> dict[str, str]:
    return {
        "service": "Factigent MCP Tool Broker",
        "status": "running",
    }


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        llm_provider=state.resources.llm_provider,
        llm_model=state.resources.llm_model,
        tools=state.resources.tool_count,
        read_only_tools=state.resources.read_only_tool_count,
    )


def _context_for(conversation_id: str) -> dict[str, list[Any]]:
    contexts = state.contexts
    context = contexts.pop(conversation_id, None)

    if context is None:
        context = {}

    contexts[conversation_id] = context

    while len(contexts) > MAX_CONTEXTS_IN_MEMORY:
        contexts.popitem(last=False)

    return context


bearer = HTTPBearer(
    auto_error=False,
    description="The user's Factigent login token.",
)


def _unauthorized(message: str) -> HTTPException:
    return HTTPException(
        status_code=401,
        detail=message,
        headers={"WWW-Authenticate": "Bearer"},
    )


async def current_identity(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    fact_auth_token: str | None = Header(
        default=None,
        alias="Fact-Auth-Token",
        description="The token as 'Bearer <jwt>', instead of Authorization.",
        include_in_schema=False,
    ),
    x_user_id: str | None = Header(
        default=None,
        alias="X-User-Id",
        description="Only with AUTH_DISABLED=true (local testing).",
        include_in_schema=False,
    ),
) -> Identity:
    if state.verifier is None:
        user_id = str(x_user_id or "").strip()
        if not user_id:
            raise HTTPException(
                status_code=400,
                detail="AUTH_DISABLED is on: send X-User-Id.",
            )
        return Identity(user_id=user_id, roles=frozenset({"ROLE_ADMIN"}))

    try:
        token = extract_token(
            f"{credentials.scheme} {credentials.credentials}" if credentials else None,
            fact_auth_token,
        )
        if token is None:
            raise AuthError("Sign in: this API needs a Factigent login token.")
        return state.verifier.verify(token)
    except AuthError as exc:
        raise _unauthorized(str(exc))
    except ForbiddenError as exc:
        raise HTTPException(status_code=403, detail=str(exc))


def _not_found() -> HTTPException:
    """The same for someone else's conversation, so ids can't be probed."""
    return HTTPException(status_code=404, detail="Conversation not found.")


def _user_context(identity: Identity) -> UserContext:
    # Tool policies match roles without the ROLE_ prefix ("admin") and
    # permissions as scopes.
    return UserContext(
        user_id=identity.user_id,
        roles={
            role.removeprefix("ROLE_").casefold() for role in identity.roles
        },
        scopes=set(identity.permissions),
    )


@app.post("/v1/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    identity: Identity = Depends(current_identity),
) -> ChatResponse:
    with chat_metrics.collect() as metrics:
        try:
            response = await _answer(request, identity, metrics)
        except HTTPException as exc:
            metrics.status = f"http_{exc.status_code}"
            raise
        metrics.status = response.status
        return response


async def _answer(
    request: ChatRequest,
    identity: Identity,
    metrics: chat_metrics.ChatMetrics,
) -> ChatResponse:
    user_id = identity.user_id
    user = _user_context(identity)
    store = state.conversation_store

    conversation_id = request.conversation_id

    with chat_metrics.step("load_conversation"):
        if conversation_id:
            try:
                exists = await store.exists(
                    user_id=user_id,
                    conversation_id=conversation_id,
                )
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail="conversation_id is not a valid id.",
                )

            if not exists:
                raise _not_found()

            history = await store.get_recent_turns(
                user_id=user_id,
                conversation_id=conversation_id,
                limit=MAX_HISTORY_TURNS,
            )
        else:
            conversation_id = await store.create_conversation(user_id=user_id)
            history = []

    metrics.conversation_id = conversation_id

    # The tools' APIs get the same token, so they check the same user.
    headers = (
        {"Fact-Auth-Token": f"Bearer {identity.token}"} if identity.token else {}
    )

    with forwarding_headers(headers):
        outcome = await state.resources.engine.answer(
            query=request.query,
            user=user,
            history=history,
            conversation_context=_context_for(conversation_id),
        )

    if outcome.status == "input_blocked":
        return ChatResponse(
            conversation_id=conversation_id,
            answer=outcome.answer or "",
            status="input_blocked",
        )

    if outcome.status in {"llm_auth_error", "llm_error"}:
        raise HTTPException(
            status_code=502,
            detail=f"The language model call failed: {outcome.error}",
        )

    if outcome.status == "no_answer":
        answer = NO_ANSWER_MESSAGE
        status = "no_answer"
    else:
        answer = outcome.answer or ""
        status = "answered"

    with chat_metrics.step("save_messages"):
        # Deleted by its user while the answer was being written.
        if not await store.exists(user_id=user_id, conversation_id=conversation_id):
            raise _not_found()
        await store.add_message(
            user_id=user_id,
            conversation_id=conversation_id,
            role="user",
            content=outcome.query or request.query,
        )
        await store.add_message(
            user_id=user_id,
            conversation_id=conversation_id,
            role="assistant",
            content=answer,
        )

    return ChatResponse(
        conversation_id=conversation_id,
        answer=answer,
        status=status,
        tool_calls=[
            ToolCall(
                server=call.server,
                tool=call.tool,
                arguments=call.arguments,
                success=call.success,
            )
            for call in outcome.tool_calls
        ],
    )


@app.get("/v1/conversations", response_model=ConversationList)
async def list_conversations(
    limit: int = Query(default=50, ge=1, le=200),
    identity: Identity = Depends(current_identity),
) -> dict[str, Any]:
    """The signed-in user's conversations, latest first."""
    return {
        "conversations": await state.conversation_store.list_recent_conversations(
            user_id=identity.user_id, limit=limit
        )
    }


@app.get("/v1/conversations/{conversation_id}", response_model=ConversationMessages)
async def open_conversation(
    conversation_id: UUID,
    identity: Identity = Depends(current_identity),
) -> dict[str, Any]:
    owned = {"user_id": identity.user_id, "conversation_id": str(conversation_id)}
    if not await state.conversation_store.exists(**owned):
        raise _not_found()
    return {
        "id": str(conversation_id),
        "messages": await state.conversation_store.get_all_messages(**owned),
    }


@app.patch("/v1/conversations/{conversation_id}", status_code=204)
async def rename_conversation(
    conversation_id: UUID,
    request: RenameRequest,
    identity: Identity = Depends(current_identity),
) -> None:
    if not await state.conversation_store.rename_conversation(
        user_id=identity.user_id,
        conversation_id=str(conversation_id),
        title=request.title,
    ):
        raise _not_found()


@app.delete("/v1/conversations/{conversation_id}", status_code=204)
async def delete_conversation(
    conversation_id: UUID,
    identity: Identity = Depends(current_identity),
) -> None:
    """Deletes the conversation and its messages for good."""
    if not await state.conversation_store.delete_conversation(
        user_id=identity.user_id, conversation_id=str(conversation_id)
    ):
        raise _not_found()
    state.contexts.pop(str(conversation_id), None)
