"""LLM_PROVIDER switches the LLM and the embeddings, and local never uses the cloud."""

import asyncio
import json
from datetime import UTC, datetime

import httpx
import pytest

from mcp_broker import embed_tools, pg_retriever
from mcp_broker.llm import OpenAICompatibleChatModel
from mcp_broker.models import ToolDescriptor
from mcp_broker.settings import Settings

BOTH = {
    "llm_api_key": "cloud-key",
    "llm_base_url": "https://cloud.test/v1",
    "llm_model": "cloud-model",
    "llm_reasoning_effort": "low",
    "local_llm_base_url": "http://local.test/v1/",
    "local_llm_model": "local-model",
    "local_llm_context_tokens": 0,
    "local_llm_api_key": "",
    "local_llm_reasoning_effort": "none",
    "embedding_api_key": "",
    "embedding_base_url": "https://cloud.test/v1",
    "embedding_model": "cloud-embedding",
    "local_embedding_model": "local-embedding",
    "local_embedding_base_url": "",
}


def settings(**values):
    return Settings(_env_file=None, **{**BOTH, **values})


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)


def test_openai_is_the_default():
    llm = settings().active_llm
    assert (llm.provider, llm.base_url, llm.model) == (
        "openai",
        "https://cloud.test/v1",
        "cloud-model",
    )


def test_local_never_gets_the_cloud_key():
    chosen = settings(llm_provider="local")
    llm = chosen.active_llm
    assert (llm.provider, llm.base_url, llm.model) == (
        "local",
        "http://local.test/v1",
        "local-model",
    )
    assert llm.api_key != "cloud-key"
    assert llm.reasoning_effort == "none"
    assert llm.temperature == 0
    assert settings().active_llm.temperature is None
    embedding = chosen.active_embedding
    assert (embedding.base_url, embedding.model) == (
        "http://local.test/v1",
        "local-embedding",
    )
    assert embedding.api_key != "cloud-key"


def test_openai_keeps_its_embeddings():
    embedding = settings().active_embedding
    assert (embedding.base_url, embedding.model, embedding.api_key) == (
        "https://cloud.test/v1",
        "cloud-embedding",
        "cloud-key",
    )


@pytest.mark.parametrize(
    "build", [embed_tools.build_embedding_provider, pg_retriever._build_default_embedding_provider]
)
def test_questions_and_tools_use_the_same_local_model(build, monkeypatch):
    chosen = settings(llm_provider="local")
    monkeypatch.setattr(embed_tools, "get_settings", lambda: chosen)
    monkeypatch.setattr(pg_retriever, "get_settings", lambda: chosen)
    provider, model, dimensions = build()
    assert provider.endpoint == "http://local.test/v1/embeddings"
    assert (model, dimensions) == ("local-embedding", 256)


def test_the_environment_switches_it(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "local")
    assert settings().active_llm.provider == "local"


def test_missing_settings_are_reported():
    with pytest.raises(RuntimeError, match="LOCAL_LLM_MODEL"):
        settings(llm_provider="local", local_llm_model="").active_llm
    with pytest.raises(RuntimeError, match="LOCAL_EMBEDDING_MODEL"):
        settings(llm_provider="local", local_embedding_model="").active_embedding
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        settings(llm_api_key="").active_llm
    # The local LLM works without a cloud key.
    assert settings(llm_provider="local", llm_api_key="").active_llm.model == "local-model"


def test_the_key_is_not_printed():
    assert "cloud-key" not in repr(settings().active_llm)


@pytest.mark.parametrize("effort", ["none", ""])
def test_reasoning_effort_is_sent_or_left_out(effort):
    sent = []

    def handle(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    llm = OpenAICompatibleChatModel("http://x/v1", "k", "m", reasoning_effort=effort)
    llm.client = httpx.AsyncClient(
        base_url="http://x/v1/", transport=httpx.MockTransport(handle)
    )
    asyncio.run(llm._generate_text("hi", 200))
    assert sent[0].get("reasoning_effort") == (effort or None)


def test_the_ollama_copy_is_named_after_the_model_and_context():
    chosen = settings(
        llm_provider="local",
        local_llm_model="qwen3.5:4b",
        local_llm_context_tokens=32768,
    )
    assert chosen.active_llm.model == "factigent-qwen3.5-4b-ctx32768"


def test_tool_choice_is_told_the_current_time():
    llm = OpenAICompatibleChatModel("http://x/v1", "k", "m")
    prompts = []

    async def reply(prompt, max_output_tokens):
        prompts.append(prompt)
        return '{"tool_name": "trend", "arguments": {}, "direct_answer": null}'

    llm._generate_text = reply
    tool = ToolDescriptor(server_name="brain", name="trend")
    decision = asyncio.run(llm.choose_tool("the last 12 hours?", [], [tool]))
    assert decision.tool_name == "trend"
    assert datetime.now(UTC).strftime("%Y-%m-%dT%H:") in prompts[0]
