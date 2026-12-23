import json

import httpx
import pytest

from mcp_broker import local_models
from mcp_broker.settings import Settings


class FakeServer:
    """Just enough of Ollama's API, or of another server without it."""

    def __init__(self, models=(), ollama=True, known=("llm:4b", "embed:1b")):
        self.models, self.ollama, self.known = set(models), ollama, known
        self.pulled, self.created = [], []

    def __call__(self, request):
        path = request.url.path
        body = json.loads(request.content or "{}")
        if path == "/v1/chat/completions":
            return httpx.Response(200 if body["model"] in self.models else 404, json={})
        if not self.ollama:
            return httpx.Response(404)
        if path == "/api/show":
            return httpx.Response(200 if body["model"] in self.models else 404)
        if path == "/api/pull":
            if body["model"] not in self.known:
                return httpx.Response(200, text='{"error": "file does not exist"}\n')
            self.pulled.append(body["model"])
            self.models.add(body["model"])
            return httpx.Response(200, text='{"status": "success"}\n')
        if path == "/api/create":
            self.created.append((body["model"], body["from"], body["parameters"]))
            self.models.add(body["model"])
        return httpx.Response(200, json={})


def prepare(monkeypatch, server, **values):
    client = httpx.Client(transport=httpx.MockTransport(server))
    for name in ("get", "post", "stream"):
        monkeypatch.setattr(local_models.httpx, name, getattr(client, name))
    settings = Settings(
        _env_file=None,
        **{
            "llm_provider": "local",
            "local_llm_base_url": "http://local.test/v1",
            "local_llm_model": "llm:4b",
            "local_llm_context_tokens": 32768,
            "local_embedding_model": "embed:1b",
            "local_embedding_base_url": "",
            **values,
        },
    )
    local_models.prepare(settings)
    return settings


def test_missing_models_are_downloaded(monkeypatch):
    server = FakeServer()
    settings = prepare(monkeypatch, server)
    assert server.pulled == ["llm:4b", "embed:1b"]
    assert server.created == [(settings.active_llm.model, "llm:4b", {"num_ctx": 32768})]


def test_present_models_are_used_as_they_are(monkeypatch):
    server = FakeServer(models=["llm:4b", "embed:1b"])
    prepare(monkeypatch, server)
    assert server.pulled == []


def test_an_unknown_model_is_an_error(monkeypatch):
    with pytest.raises(RuntimeError, match="Can't download typo"):
        prepare(monkeypatch, FakeServer(), local_llm_model="typo")


def test_other_servers_serve_the_model_under_its_own_name(monkeypatch):
    server = FakeServer(models=["llm:4b"], ollama=False)
    settings = prepare(monkeypatch, server, local_llm_context_tokens=0)
    assert settings.active_llm.model == "llm:4b"

    with pytest.raises(RuntimeError, match="LOCAL_LLM_CONTEXT_TOKENS=0"):
        prepare(monkeypatch, server)


def test_openai_touches_no_local_server(monkeypatch):
    prepare(monkeypatch, None, llm_provider="openai")
