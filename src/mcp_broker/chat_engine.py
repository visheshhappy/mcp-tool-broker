"""
One question in, one answer out: the broker's tool workflow, shared by the
CLI and the /v1/chat API.

The steps are the ones the CLI has always run:

1. input guardrails
2. up to MAX_TOOL_STEPS rounds of: retrieve a shortlist of authorized
   read-only tools, let the LLM pick one, validate and complete its
   arguments, call it over MCP, clean its result with the tool-result
   guardrails, ask the LLM whether more tools are needed
3. the LLM writes the answer from all tool results
4. output guardrails

Storing messages and keeping conversation history are left to the caller.
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from mcp_broker import chat_metrics
from mcp_broker.cli import (
    LLM_SHORTLIST_LIMIT,
    MAX_TOOL_STEPS,
    RETRIEVAL_LIMIT,
    apply_required_schema_defaults,
    build_candidate_map,
    build_retrieval_query,
    build_retriever,
    canonicalize_schema_values,
    compact_value,
    is_invalid_api_key_error,
    is_read_only_tool,
    normalize_query,
    print_candidates,
    resolve_mcp_servers,
    resolve_policy_path,
    resolve_required_from_context,
    safe_call,
    tool_call_signature,
    update_validated_context,
    validate_arguments,
)
from mcp_broker.db import Database
from mcp_broker.guardrails import Guardrails
from mcp_broker.llm import OpenAICompatibleChatModel
from mcp_broker.mcp_gateway import MCPGateway
from mcp_broker.models import ChatTurn, UserContext
from mcp_broker.registry import ToolRegistry
from mcp_broker.request_context import TrustedRequestContext

# A rewritten follow-up longer than this is not a question any more.
MAX_QUESTION_CHARS = 1000

NO_SUPPORTED_TOOL_ANSWER = (
    "I can only answer questions supported by the available Factigent "
    "APIs and machine/business data."
)

UNRESOLVED_TOOL_ANSWER = (
    "I could not safely resolve the selected API tool from the "
    "authorized shortlist."
)


def _words(text: str) -> set[str]:
    return {w for w in re.split(r"[^a-z0-9]+", text.lower()) if len(w) >= 4}


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def copied_example(tool: Any, arguments: dict[str, Any], conversation: str) -> str | None:
    """
    The required field whose value the model took from the tool's own examples.

    Descriptions name a machine ("What is the temperature of Capsule_Filling?")
    and a small model can answer for that one when the user named none. A value
    counts as copied when the tool's text has it and nothing like it is in the
    conversation; a misspelled or partial name still counts as the user's.
    """

    schema = tool.input_schema or {}
    examples = _squash(f"{tool.description} {json.dumps(schema, default=str)}")
    said = _squash(conversation)
    said_words = _words(conversation)

    for name in schema.get("required") or []:
        value = arguments.get(name)
        field_schema = (schema.get("properties") or {}).get(name) or {}
        if not isinstance(value, str) or "enum" in field_schema:
            continue
        wanted = _squash(value)
        if not wanted or wanted in said or wanted not in examples:
            continue
        if not any(
            difflib.get_close_matches(word, said_words, n=1, cutoff=0.8)
            for word in _words(value)
        ):
            return name
    return None


@dataclass
class ToolCallRecord:
    server: str
    tool: str
    arguments: dict[str, Any]
    success: bool


@dataclass
class ChatOutcome:
    """
    query is the user's own message, for storing it.

    status:
      answered        answer holds the reply
      input_blocked   the input guardrails refused the question; answer
                      holds the message to show
      no_answer       no tool result could be turned into an answer
      llm_auth_error  the LLM rejected the API key
      llm_error       the LLM call failed; error holds the reason
    """

    status: str
    answer: str | None = None
    query: str | None = None
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    output_blocked: bool = False
    error: str | None = None


class ChatEngine:
    def __init__(
        self,
        *,
        retriever: Any,
        gateway: MCPGateway,
        llm: OpenAICompatibleChatModel,
        guardrails: Guardrails,
        trusted_request_context: TrustedRequestContext,
        max_output_tokens: int = 2000,
        debug: bool = False,
    ) -> None:
        self.retriever = retriever
        self.gateway = gateway
        self.llm = llm
        self.guardrails = guardrails
        self.trusted_request_context = trusted_request_context
        self.max_output_tokens = max_output_tokens
        self.debug = debug

    def _log(self, *parts: Any) -> None:
        if self.debug:
            print(*parts)

    async def _complete_question(
        self,
        query: str,
        history: list[ChatTurn],
    ) -> str:
        """
        A follow-up such as "Capsule_Filling" as a complete question. The tool
        search sees only this text, so it has to say what the user wants. When
        the rewrite fails, the user's own words are used.
        """

        if not history:
            return query

        try:
            with chat_metrics.step("complete_question"):
                question = await self.llm.complete_question(
                    query=query, history=history
                )
        except Exception as exc:
            self._log("\nCould not complete the question:", type(exc).__name__)
            return query

        if not question or len(question) > max(MAX_QUESTION_CHARS, len(query)):
            return query
        # It can combine several messages that were each harmless.
        if not self.guardrails.validate_input(question).allowed:
            return query

        self._log("\nComplete question:", question)
        return question

    async def answer(
        self,
        *,
        query: str,
        user: UserContext,
        history: list[ChatTurn],
        conversation_context: dict[str, list[Any]],
    ) -> ChatOutcome:
        """
        Answer one question. conversation_context carries identifiers
        found in earlier tool results (machine ids and similar) so that
        follow-up questions can reuse them; the caller keeps it per
        conversation and this method updates it in place.
        """

        with chat_metrics.step("input_guardrails"):
            input_guard = self.guardrails.validate_input(query)

        if not input_guard.allowed:
            chat_metrics.guardrail_blocked(input_guard.reason)
            return ChatOutcome(
                status="input_blocked",
                answer=input_guard.message,
            )

        asked = normalize_query(input_guard.safe_text or query)
        query = await self._complete_question(asked, history)

        tool_context: list[dict[str, Any]] = []
        tool_calls: list[ToolCallRecord] = []
        executed_signatures: set[str] = set()
        final_answer: str | None = None
        last_tool_reference: str | None = None

        # Stop when a retrieval step would repeat the previous one with no
        # new tool result in between.
        previous_retrieval_query: str | None = None
        previous_context_size = 0

        for step in range(1, MAX_TOOL_STEPS + 1):
            retrieval_query = build_retrieval_query(
                original_query=query,
                tool_context=tool_context,
            )

            if (
                step > 1
                and retrieval_query == previous_retrieval_query
                and len(tool_context) == previous_context_size
            ):
                self._log(
                    "\nNo new MCP context was produced; "
                    "stopping repeated retrieval."
                )
                break

            previous_retrieval_query = retrieval_query
            previous_context_size = len(tool_context)

            with chat_metrics.step("search_tools"):
                candidates = await self.retriever.retrieve(
                    query=retrieval_query,
                    user=user,
                    limit=RETRIEVAL_LIMIT,
                )

            candidates = [
                candidate
                for candidate in candidates
                if is_read_only_tool(candidate.tool)
            ][:LLM_SHORTLIST_LIMIT]

            if not candidates:
                if not tool_context:
                    self._log(
                        "\nNo relevant authorized read-only tool was found."
                    )
                break

            if self.debug:
                print_candidates(candidates, step)

            candidate_tools = [candidate.tool for candidate in candidates]

            # ------------------------------------------------
            # LLM TOOL SELECTION
            # ------------------------------------------------
            try:
                with chat_metrics.step("choose_tool"):
                    decision = await self.llm.choose_tool(
                        query=query,
                        history=history,
                        tools=candidate_tools,
                        tool_context=tool_context,
                    )
            except Exception as exc:
                return self._llm_failure(exc, asked, tool_calls)

            if not decision.tool_name:
                if not tool_context:
                    # The model's question ("Which machine?") or what it
                    # cannot look up. It has none for off-topic questions.
                    final_answer = (
                        decision.direct_answer or NO_SUPPORTED_TOOL_ANSWER
                    )
                break

            selected_tool = build_candidate_map(candidate_tools).get(
                decision.tool_name
            )

            if selected_tool is None:
                # Do not retrieve again: with no new tool result the same
                # shortlist would come back and use up the steps.
                self._log(
                    "\nLLM selected a tool reference that could not be "
                    "resolved against the authorized shortlist:",
                    decision.tool_name,
                )
                final_answer = UNRESOLVED_TOOL_ANSWER
                break

            # ------------------------------------------------
            # SCHEMA-DRIVEN ARGUMENT HANDLING
            # ------------------------------------------------
            (
                trusted_arguments,
                injected_request_fields,
            ) = self.trusted_request_context.apply_to_tool(
                selected_tool,
                decision.arguments or {},
            )

            arguments, _ = validate_arguments(selected_tool, trusted_arguments)
            arguments = apply_required_schema_defaults(selected_tool, arguments)
            arguments = canonicalize_schema_values(selected_tool, arguments)

            example_field = copied_example(
                selected_tool,
                arguments,
                "\n".join(
                    [
                        asked,
                        *(turn.content for turn in history),
                        json.dumps(
                            [tool_context, conversation_context],
                            ensure_ascii=False,
                            default=str,
                        ),
                    ]
                ),
            )
            if example_field:
                self._log("\nValue copied from the tool's example:", example_field)
                # machineId -> machine
                label = re.sub(r"(?<=[a-z])([A-Z])", r" \1", example_field).lower()
                label = re.sub(r"[ _]id$", "", label).replace("_", " ")
                final_answer = f"Which {label} do you mean?"
                break

            (
                arguments,
                missing_fields,
                auto_resolved_fields,
            ) = resolve_required_from_context(
                selected_tool,
                arguments,
                conversation_context,
            )

            self._log("\n========== LLM TOOL DECISION ==========")
            self._log("Step:", step)
            self._log("Server:", selected_tool.server_name)
            self._log("Tool:", selected_tool.name)

            if injected_request_fields:
                self._log(
                    "Trusted request fields injected:",
                    ", ".join(injected_request_fields),
                )

            if auto_resolved_fields:
                self._log(
                    "Auto-resolved required context:",
                    ", ".join(auto_resolved_fields),
                )

            self._log(
                "Arguments:",
                json.dumps(
                    arguments,
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                ),
            )

            # ------------------------------------------------
            # MISSING REQUIRED CONTEXT
            # ------------------------------------------------
            if missing_fields:
                tool_context.append(
                    {
                        "success": False,
                        "stage": "argument_validation",
                        "server": selected_tool.server_name,
                        "tool": selected_tool.name,
                        "arguments": arguments,
                        "missing_required_fields": missing_fields,
                        "message": (
                            "The selected API genuinely requires "
                            "additional identifiers. Choose an "
                            "authorized read-only context/discovery/"
                            "listing tool that can resolve them. "
                            "Do not invent optional hierarchy fields."
                        ),
                    }
                )
                self._log(
                    "\nRequired context not known yet:",
                    ", ".join(missing_fields),
                )
                continue

            # ------------------------------------------------
            # DUPLICATE CALL GUARD
            # ------------------------------------------------
            signature = tool_call_signature(
                selected_tool.server_name,
                selected_tool.name,
                arguments,
            )

            if signature in executed_signatures:
                tool_context.append(
                    {
                        "success": False,
                        "stage": "duplicate_call_guard",
                        "server": selected_tool.server_name,
                        "tool": selected_tool.name,
                        "arguments": arguments,
                        "message": (
                            "The exact same MCP call was already "
                            "executed in this request. Choose another "
                            "tool or finish."
                        ),
                    }
                )
                self._log("\nDuplicate MCP tool call blocked.")
                continue

            executed_signatures.add(signature)

            # ------------------------------------------------
            # MCP EXECUTION
            # ------------------------------------------------
            with chat_metrics.tool_call(
                selected_tool.server_name, selected_tool.name
            ) as measured_call:
                raw_result = await safe_call(
                    gateway=self.gateway,
                    tool=selected_tool,
                    arguments=arguments,
                )
                success = bool(
                    isinstance(raw_result, dict)
                    and raw_result.get("success", True)
                )
                measured_call["success"] = success

            with chat_metrics.step("tool_result_guardrails"):
                raw_result = self.guardrails.clean_tool_result(raw_result)

            last_tool_reference = selected_tool.registry_id

            tool_calls.append(
                ToolCallRecord(
                    server=selected_tool.server_name,
                    tool=selected_tool.name,
                    arguments=arguments,
                    success=success,
                )
            )

            update_validated_context(conversation_context, raw_result)
            tool_context.append(compact_value(raw_result))

            # ------------------------------------------------
            # CONTINUATION CHECK
            # ------------------------------------------------
            if step < MAX_TOOL_STEPS:
                try:
                    with chat_metrics.step("check_if_done"):
                        needs_more_tools = await self.llm.needs_more_tools(
                            query=query,
                            history=history,
                            tool_context=tool_context,
                        )
                except Exception as exc:
                    self._log(
                        "\nTool continuation check failed:",
                        f"{type(exc).__name__}: {exc}",
                    )
                    break

                if not needs_more_tools:
                    break

        if final_answer is None:
            if not tool_context:
                return ChatOutcome(
                    status="no_answer",
                    query=asked,
                    tool_calls=tool_calls,
                )

            try:
                with chat_metrics.step("write_answer"):
                    final_answer = await self.llm.answer(
                        query=query,
                        history=history,
                        tool_name=last_tool_reference or "factigent_workflow",
                        tool_result={"tool_calls": tool_context},
                        max_output_tokens=self.max_output_tokens,
                    )
            except Exception as exc:
                return self._llm_failure(exc, asked, tool_calls)

        # ----------------------------------------------------
        # OUTPUT GUARDRAILS
        # ----------------------------------------------------
        with chat_metrics.step("output_guardrails"):
            output_guard = self.guardrails.validate_output(final_answer)
        output_blocked = not output_guard.allowed

        if output_blocked:
            chat_metrics.guardrail_blocked(output_guard.reason)
            self._log(
                "\nOUTPUT GUARDRAIL BLOCKED RESPONSE",
                "\nReason:",
                output_guard.reason,
            )
            final_answer = output_guard.message
        else:
            final_answer = output_guard.safe_text or final_answer

        return ChatOutcome(
            status="answered",
            answer=final_answer,
            query=asked,
            tool_calls=tool_calls,
            output_blocked=output_blocked,
        )

    def _llm_failure(
        self,
        exc: Exception,
        query: str,
        tool_calls: list[ToolCallRecord],
    ) -> ChatOutcome:
        if is_invalid_api_key_error(exc):
            return ChatOutcome(
                status="llm_auth_error",
                query=query,
                tool_calls=tool_calls,
                error="The LLM rejected the API key.",
            )

        return ChatOutcome(
            status="llm_error",
            query=query,
            tool_calls=tool_calls,
            error=f"{type(exc).__name__}: {exc}",
        )


# ============================================================
# BUILDING AND CLOSING THE ENGINE
# ============================================================


class EngineResources:
    """The engine plus everything it holds open, closed together."""

    def __init__(
        self,
        *,
        engine: ChatEngine,
        tool_count: int,
        read_only_tool_count: int,
        llm_provider: str,
        llm_model: str,
    ) -> None:
        self.engine = engine
        self.llm_provider = llm_provider
        self.llm_model = llm_model
        self.tool_count = tool_count
        self.read_only_tool_count = read_only_tool_count

    async def close(self) -> None:
        engine = self.engine
        closed: set[int] = set()

        for target in (
            engine.retriever,
            getattr(engine.retriever, "pg_retriever", None),
            getattr(engine.retriever, "vector_retriever", None),
            engine.gateway,
            engine.llm,
        ):
            if target is None or id(target) in closed:
                continue

            close_method = getattr(target, "close", None)

            if close_method is None:
                continue

            closed.add(id(target))
            result = close_method()

            if hasattr(result, "__await__"):
                await result


async def build_engine(
    *,
    settings: Any,
    db: Database,
    guardrails: Guardrails,
    debug: bool = False,
) -> EngineResources:
    """
    Discover the live MCP tools, keep the read-only ones, and build the
    retriever, LLM client and engine. Raises RuntimeError when something
    required is missing.
    """

    connection = settings.active_llm

    mcp_servers = resolve_mcp_servers(settings)

    if not mcp_servers:
        raise RuntimeError("No MCP servers are configured.")

    gateway = MCPGateway(servers=mcp_servers)

    try:
        registry = ToolRegistry(
            gateway=gateway,
            policy_path=resolve_policy_path(settings),
        )

        tools = await registry.refresh()

        if not tools:
            raise RuntimeError("No MCP tools were discovered.")

        read_only_tools = [tool for tool in tools if is_read_only_tool(tool)]

        if not read_only_tools:
            raise RuntimeError("No read-only MCP tools are available.")

        retriever = await build_retriever(db, read_only_tools)
    except BaseException:
        close_method = getattr(gateway, "close", None)
        if close_method is not None:
            result = close_method()
            if hasattr(result, "__await__"):
                await result
        raise

    llm = OpenAICompatibleChatModel(
        base_url=connection.base_url,
        api_key=connection.api_key,
        model=connection.model,
        timeout_seconds=connection.timeout_seconds,
        max_retries=3,
        reasoning_effort=connection.reasoning_effort,
        temperature=connection.temperature,
    )

    engine = ChatEngine(
        retriever=retriever,
        gateway=gateway,
        llm=llm,
        guardrails=guardrails,
        trusted_request_context=TrustedRequestContext.from_environment(),
        max_output_tokens=int(
            getattr(settings, "llm_max_output_tokens", 2000) or 2000
        ),
        debug=debug,
    )

    return EngineResources(
        engine=engine,
        tool_count=len(tools),
        read_only_tool_count=len(read_only_tools),
        llm_provider=connection.provider,
        llm_model=connection.model,
    )
