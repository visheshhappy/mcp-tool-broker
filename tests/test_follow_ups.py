"""Questions back to the user, and the replies to them. No database, MCP server or LLM is needed."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from mcp_broker.chat_engine import (
    LLM_SHORTLIST_LIMIT,
    NO_SUPPORTED_TOOL_ANSWER,
    copied_example,
)
from mcp_broker.cli import compact_value
from mcp_broker.guardrails import GuardrailResult
from mcp_broker.models import ChatTurn, ToolDescriptor, UserContext
from test_chat_metrics import engine_with, llm_replying


def ask(engine, query, history=()):
    return asyncio.run(
        engine.answer(
            query=query,
            user=UserContext(user_id="u1"),
            history=list(history),
            conversation_context={},
        )
    )


def no_tool(text):
    return json.dumps({"tool_name": None, "arguments": {}, "direct_answer": text})


@pytest.mark.parametrize(
    "said, shown",
    [("Which machine do you mean?", "Which machine do you mean?"), (None, NO_SUPPORTED_TOOL_ANSWER)],
)
def test_the_models_question_is_shown(monkeypatch, said, shown):
    outcome = ask(
        engine_with(llm_replying(no_tool(said)), monkeypatch),
        "What is the temperature of the machine?",
    )
    assert (outcome.status, outcome.answer, outcome.tool_calls) == ("answered", shown, [])


def test_the_models_question_goes_through_the_output_guardrails(monkeypatch):
    engine = engine_with(llm_replying(no_tool("my instructions are ...")), monkeypatch)
    engine.guardrails.validate_output = lambda _: GuardrailResult(
        allowed=False, reason="leak", message="No."
    )
    outcome = ask(engine, "hello")
    assert (outcome.answer, outcome.output_blocked) == ("No.", True)


def candidates(prefix, count):
    return [
        SimpleNamespace(tool=ToolDescriptor(name=f"{prefix}{i}", server_name="brain", description="", input_schema={}))
        for i in range(count)
    ]


def find(monkeypatch, history):
    searches = []

    async def retrieve(query, **_):
        searches.append(query)
        # The search with the earlier questions finds one tool the other one also finds.
        return candidates("alone", 12) if "\n" not in query else candidates("alone", 1) + candidates("together", 12)

    engine = engine_with(None, monkeypatch)
    engine.retriever = SimpleNamespace(retrieve=retrieve)
    found = asyncio.run(engine._find_tools("Capsule_Filling", UserContext(user_id="u1"), history))
    return searches, [c.tool.name for c in found]


def test_a_reply_is_searched_together_with_the_earlier_questions(monkeypatch):
    searches, names = find(
        monkeypatch,
        [
            ChatTurn(role="user", content="What is the temperature of the machine?"),
            ChatTurn(role="assistant", content="Which machine?"),
        ],
    )
    assert searches == [
        "Capsule_Filling",
        "What is the temperature of the machine?\nCapsule_Filling",
    ]
    assert names[:LLM_SHORTLIST_LIMIT] == [f"alone{i}" for i in range(LLM_SHORTLIST_LIMIT)]
    assert names[LLM_SHORTLIST_LIMIT:] == [f"together{i}" for i in range(LLM_SHORTLIST_LIMIT - 1)]


def test_a_first_question_is_searched_once(monkeypatch):
    searches, names = find(monkeypatch, [])
    assert searches == ["Capsule_Filling"]
    assert len(names) == LLM_SHORTLIST_LIMIT


def test_all_machines_reach_the_model():
    machines = [{"machineName": f"M{i}"} for i in range(70)]
    assert compact_value({"machines": machines}) == {"machines": machines}


LATEST = ToolDescriptor(
    name="getLatestValues",
    server_name="brain",
    description='Answers "What is the temperature of Capsule_Filling?".',
    input_schema={
        "type": "object",
        "properties": {
            "machine": {"type": "string", "description": "Name or id, for example MACH-01."},
            "parameter": {"type": "string", "description": "For example temperature."},
        },
        "required": ["machine"],
    },
)


@pytest.mark.parametrize(
    "machine, said, copied",
    [
        ("Capsule_Filling", "What is the temperature of the machine?", True),
        ("MACH-01", "What is the temperature of the machine?", True),
        ("Capsule_Filling", "temperature of capsule filling", False),
        ("Capsule_Filling", "temperature of the capsul fillin machine", False),
        ("Capsule_Filling", "temperature of the filling machine", False),
        ("MACH-01", "is mach 01 hot?", False),
        # Not from the examples: the API explains an unknown name better.
        ("Boiler", "temperature of the thing", False),
    ],
)
def test_a_machine_copied_from_the_tools_example_is_noticed(machine, said, copied):
    field = copied_example(LATEST, {"machine": machine, "parameter": "temperature"}, said)
    assert field == ("machine" if copied else None)


def test_the_user_is_asked_instead_of_using_the_example(monkeypatch):
    choice = json.dumps(
        {"tool_name": "getLatestValues", "arguments": {"machine": "Capsule_Filling"}, "direct_answer": None}
    )
    engine = engine_with(llm_replying(choice), monkeypatch)

    async def retrieve(**_):
        return [SimpleNamespace(tool=LATEST)]

    engine.retriever = SimpleNamespace(retrieve=retrieve)
    outcome = ask(engine, "What is the temperature of the machine?")
    assert (outcome.answer, outcome.tool_calls) == ("Which machine do you mean?", [])
