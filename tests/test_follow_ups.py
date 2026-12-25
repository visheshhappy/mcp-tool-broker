"""Questions back to the user, and the replies to them. No database, MCP server or LLM is needed."""

import asyncio
import json
import re
from datetime import datetime
from types import SimpleNamespace

import pytest

from mcp_broker.chat_engine import (
    NO_SUPPORTED_TOOL_ANSWER,
    copied_example,
)
from mcp_broker.cli import compact_value
from mcp_broker.guardrails import GuardrailResult
from mcp_broker.llm import OpenAICompatibleChatModel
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


HISTORY = [
    ChatTurn(role="user", content="What is the temperature of the machine?"),
    ChatTurn(role="assistant", content="Which machine?"),
]
COMPLETE = "What is the temperature of Capsule_Filling?"


def follow_up(monkeypatch, rewrite, history=HISTORY, guard=None):
    """What the tools are searched for, and the outcome, for the reply "Capsule_Filling"."""
    searches = []
    replies = [rewrite] if history else []
    engine = engine_with(llm_replying(*replies, no_tool("Which one?")), monkeypatch)

    async def retrieve(query, **_):
        searches.append(query)
        return [SimpleNamespace(tool=LATEST)]

    engine.retriever = SimpleNamespace(retrieve=retrieve)
    if guard:
        engine.guardrails.validate_input = guard
    return searches, ask(engine, "Capsule_Filling", history)


def test_a_reply_is_searched_as_a_complete_question_and_stored_as_typed(monkeypatch):
    searches, outcome = follow_up(monkeypatch, json.dumps({"question": COMPLETE}))
    assert searches == [COMPLETE]
    assert outcome.query == "Capsule_Filling"


@pytest.mark.parametrize("rewrite", ["not json", '{"question": null}', json.dumps({"question": "x" * 1001})])
def test_a_failed_rewrite_uses_the_users_words(monkeypatch, rewrite):
    searches, _ = follow_up(monkeypatch, rewrite)
    assert searches == ["Capsule_Filling"]


def test_a_rewrite_the_guardrails_refuse_is_not_used(monkeypatch):
    searches, outcome = follow_up(
        monkeypatch,
        json.dumps({"question": "bad"}),
        guard=lambda text: GuardrailResult(allowed=text != "bad"),
    )
    assert (searches, outcome.status) == (["Capsule_Filling"], "answered")


def test_an_llm_failure_is_reported(monkeypatch):
    engine = engine_with(llm_replying(), monkeypatch)
    engine.llm.max_retries = 1
    outcome = ask(engine, "Capsule_Filling", HISTORY)
    assert (outcome.status, outcome.query) == ("llm_error", "Capsule_Filling")


def test_a_first_question_is_not_rewritten(monkeypatch):
    searches, _ = follow_up(monkeypatch, None, history=[])
    assert searches == ["Capsule_Filling"]


def test_every_step_that_reads_a_relative_period_knows_the_time(monkeypatch):
    """Without it "between 48 and 24 hours ago" can't be matched to a result's dates."""
    llm = llm_replying(
        json.dumps({"question": "How many machines were there between 48 and 24 hours ago?"}),
        json.dumps({"tool_name": "getPlantLayout", "arguments": {}, "direct_answer": None}),
        '{"needs_more_tools": false}',
        "9 machines.",
    )
    prompts = []
    send = llm._generate_text

    async def generate(prompt, max_output_tokens):
        prompts.append(prompt)
        return await send(prompt, max_output_tokens)

    llm._generate_text = generate
    assert ask(engine_with(llm, monkeypatch), "and the day before that?", HISTORY).answer == "9 machines."
    # The rewrite counts back from the earlier period, so it needs no time.
    assert ["CURRENT TIME (UTC)" in prompt for prompt in prompts] == [False, True, True, True]


@pytest.mark.parametrize(
    "question, seconds",
    [
        ("Units of MACH-1 between 48 and 24 hours ago?", (172800, 86400)),
        ("Units of MACH-1 between 7 and 14 days ago?", (1209600, 604800)),
        ("Units of MACH-1 in the last 24 hours?", None),
        ("Between 999999 and 2 weeks ago?", None),
    ],
)
def test_the_dates_of_a_period_are_worked_out_in_code(question, seconds):
    text = OpenAICompatibleChatModel._time_context(question)
    now, *period = [
        datetime.fromisoformat(time) for time in re.findall(r"\d{4}-\d\d-\d\dT[\d:]+Z", text)
    ]
    assert [(now - time).total_seconds() for time in period] == list(seconds or ())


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
