"""Time and token metrics: no database, MCP server or LLM is needed."""

import asyncio
import json
import logging
from types import SimpleNamespace

import httpx
import pytest

from mcp_broker import chat_engine, chat_metrics
from mcp_broker.chat_engine import ChatEngine, ChatOutcome
from mcp_broker.guardrails import GuardrailResult
from mcp_broker.llm import OpenAICompatibleChatModel
from mcp_broker.models import ToolDescriptor, UserContext
from test_chat_api import ask, client_with


@pytest.fixture
def lines():
    """The metrics lines logged during the test."""
    records = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(json.loads(record.getMessage()))
    chat_metrics.logger.addHandler(handler)
    level = chat_metrics.logger.level
    chat_metrics.logger.setLevel(logging.INFO)
    yield records
    chat_metrics.logger.removeHandler(handler)
    chat_metrics.logger.setLevel(level)


def llm_replying(*replies, usage=True):
    """The real LLM client, with the HTTP calls answered from replies."""
    queue = list(replies)

    def handle(request):
        body = {"choices": [{"message": {"content": queue.pop(0)}}]}
        if usage:
            body["usage"] = {
                "prompt_tokens": 1000,
                "completion_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": 400},
                "completion_tokens_details": {"reasoning_tokens": 20},
            }
        return httpx.Response(200, json=body)

    llm = OpenAICompatibleChatModel("http://llm.test/v1", "test", "test-model")
    llm.client = httpx.AsyncClient(
        base_url="http://llm.test/v1/", transport=httpx.MockTransport(handle)
    )
    return llm


def engine_with(llm, monkeypatch, *, blocked=False):
    tool = ToolDescriptor(
        name="getPlantLayout",
        server_name="brain",
        description="Machines per line",
        input_schema={"type": "object", "properties": {}},
    )

    async def retrieve(**_):
        return [SimpleNamespace(tool=tool)]

    async def call(**_):
        return {"success": True, "data": {"machines": 9}}

    monkeypatch.setattr(chat_engine, "safe_call", call)
    monkeypatch.setattr(chat_engine, "is_read_only_tool", lambda _: True)
    result = (
        GuardrailResult(allowed=False, reason="jailbreak", message="No.")
        if blocked
        else GuardrailResult(allowed=True)
    )
    return ChatEngine(
        retriever=SimpleNamespace(retrieve=retrieve),
        gateway=None,
        llm=llm,
        guardrails=SimpleNamespace(
            validate_input=lambda _: result,
            clean_tool_result=lambda result: result,
            validate_output=lambda text: GuardrailResult(allowed=True, safe_text=text),
        ),
        trusted_request_context=SimpleNamespace(
            apply_to_tool=lambda _, arguments: (arguments, [])
        ),
    )


def run(engine):
    async def go():
        with chat_metrics.collect() as metrics:
            outcome = await engine.answer(
                query="Which machines are on Line 2?",
                user=UserContext(user_id="u1"),
                history=[],
                conversation_context={},
            )
            metrics.status = outcome.status

    asyncio.run(go())


CHOICE = '{"tool_name": "getPlantLayout", "arguments": {}, "direct_answer": null}'
DONE = '{"needs_more_tools": false}'


def test_every_step_is_timed_and_tokens_are_added_up(lines, monkeypatch):
    run(engine_with(llm_replying(CHOICE, DONE, "Line 2 has 9 machines."), monkeypatch))

    [line] = lines
    assert line["status"] == "answered"
    assert list(line["steps"]) == [
        "input_guardrails",
        "search_tools",
        "choose_tool",
        "call_tool",
        "tool_result_guardrails",
        "check_if_done",
        "write_answer",
        "output_guardrails",
    ]
    assert line["steps"]["choose_tool"]["input_tokens"] == 1000
    assert "input_tokens" not in line["steps"]["call_tool"]
    assert line["llm"] == {
        "model": "test-model",
        "calls": 3,
        "input_tokens": 3000,
        "cached_input_tokens": 1200,
        "output_tokens": 150,
        "reasoning_tokens": 60,
        "total_tokens": 3150,
        "calls_without_usage": 0,
        "failed_attempts": 0,
    }
    [tool] = line["tools"]
    assert (tool["server"], tool["tool"], tool["success"]) == ("brain", "getPlantLayout", True)
    # No question, answer or arguments in the log.
    assert "Line 2" not in json.dumps(line)


def test_a_model_without_token_counts_is_reported(lines, monkeypatch):
    run(engine_with(llm_replying(CHOICE, DONE, "ok", usage=False), monkeypatch))
    assert lines[0]["llm"]["total_tokens"] == 0
    assert lines[0]["llm"]["calls_without_usage"] == 3


def test_a_retried_llm_call_is_counted(lines, monkeypatch):
    llm = llm_replying()
    replies = [httpx.Response(503), CHOICE, DONE, "ok"]

    def handle(_):
        reply = replies.pop(0)
        if isinstance(reply, httpx.Response):
            return reply
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    llm.client = httpx.AsyncClient(
        base_url="http://llm.test/v1/", transport=httpx.MockTransport(handle)
    )
    run(engine_with(llm, monkeypatch))
    assert lines[0]["status"] == "answered"
    assert lines[0]["llm"]["failed_attempts"] == 1
    assert lines[0]["llm"]["calls"] == 3


def test_a_blocked_question_logs_the_reason_and_uses_no_tokens(lines, monkeypatch):
    run(engine_with(llm_replying(), monkeypatch, blocked=True))
    assert lines[0]["status"] == "input_blocked"
    assert lines[0]["guardrail_reason"] == "jailbreak"
    assert lines[0]["llm"]["calls"] == 0


def test_the_api_logs_one_line_per_request_also_when_it_fails(lines):
    client = client_with(ChatOutcome(status="answered", answer="ok", query="q"))
    body = ask(client, {"query": "secret question"}).json()
    assert lines[0]["conversation_id"] == body["conversation_id"]
    assert list(lines[0]["steps"]) == ["load_conversation", "save_messages"]
    assert "secret question" not in json.dumps(lines[0])
    assert "u1" not in json.dumps({**lines[0], "conversation_id": None})

    client = client_with(ChatOutcome(status="llm_error", error="timeout"))
    ask(client, {"query": "q"})
    assert lines[1]["status"] == "http_502"

    # Not signed in: refused before anything is measured.
    client.post("/v1/chat", json={"query": "q"})
    assert len(lines) == 2


def test_steps_do_nothing_outside_a_request(lines):
    with chat_metrics.step("choose_tool"):
        chat_metrics.llm_usage("m", {"usage": {"prompt_tokens": 5}})
    assert lines == []


def test_requests_at_the_same_time_are_kept_apart(lines):
    async def one(tokens):
        with chat_metrics.collect():
            with chat_metrics.step("choose_tool"):
                await asyncio.sleep(0.01)
                chat_metrics.llm_usage("m", {"usage": {"prompt_tokens": tokens}})

    async def both():
        await asyncio.gather(one(1), one(2))

    asyncio.run(both())
    assert sorted(line["llm"]["input_tokens"] for line in lines) == [1, 2]


def test_file_and_summary(tmp_path, monkeypatch):
    path = tmp_path / "logs" / "metrics.jsonl"
    monkeypatch.setenv("CHAT_METRICS_FILE", str(path))
    chat_metrics.configure_logging()
    try:
        for _ in range(2):
            with chat_metrics.collect() as metrics:
                metrics.status = "answered"
                with chat_metrics.step("choose_tool"):
                    pass
    finally:
        monkeypatch.setenv("CHAT_METRICS_FILE", "")
        chat_metrics.configure_logging()

    summary = chat_metrics.summarize(chat_metrics._read(path))
    assert "2 requests: 2 answered" in summary
    assert "choose_tool" in summary
    assert chat_metrics.percentile(list(range(1, 101)), 95) == 95
    assert chat_metrics.percentile([7], 50) == 7
