"""
Get the local models ready: python -m mcp_broker.local_models

Uses the models that .env names. With Ollama, a missing one is downloaded, and
the LLM gets a copy with the context size we need: Ollama's own default can be
4096 tokens, and it cuts a longer prompt without an error. The copy shares the
model's files, so it takes no extra disk space. Other servers, such as vLLM,
must already serve the models. Does nothing when LLM_PROVIDER is openai.
"""

from __future__ import annotations

import json
import sys

import httpx

from mcp_broker.settings import Settings, get_settings

# Between two progress messages of a download.
READ_TIMEOUT = httpx.Timeout(10, read=300)


def _ollama_url(base_url: str) -> str | None:
    """The server's own API address, or None when it isn't Ollama."""
    root = base_url.removesuffix("/v1")
    try:
        response = httpx.get(f"{root}/api/version", timeout=10)
    except httpx.HTTPError as exc:
        raise RuntimeError(
            f"No local LLM server at {base_url} ({exc}). Start it first."
        ) from exc
    return root if response.status_code == 200 else None


def _has_model(ollama: str, model: str) -> bool:
    return (
        httpx.post(f"{ollama}/api/show", json={"model": model}, timeout=30).status_code
        == 200
    )


def _download(ollama: str, model: str) -> None:
    print(f"Downloading {model} (first time only)", flush=True)
    printed = -1
    try:
        with httpx.stream(
            "POST", f"{ollama}/api/pull", json={"model": model}, timeout=READ_TIMEOUT
        ) as response:
            for line in response.iter_lines():
                event = json.loads(line)
                if event.get("error"):
                    raise RuntimeError(f"Can't download {model}: {event['error']}")
                total = event.get("total") or 0
                # The model itself, not the small files around it.
                if total > 50_000_000:
                    percent = 100 * event.get("completed", 0) // total // 10 * 10
                    if percent > printed:
                        printed = percent
                        print(f"  {percent}% of {total / 1e9:.1f} GB", flush=True)
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Can't download {model}: {exc}") from exc
    if not _has_model(ollama, model):
        raise RuntimeError(f"Can't download {model}. Check the name in .env.")


def _set_context(ollama: str, model: str, served: str, tokens: int) -> None:
    """Create the copy again every time, so that it follows a newer model."""
    response = httpx.post(
        f"{ollama}/api/create",
        json={
            "model": served,
            "from": model,
            "parameters": {"num_ctx": tokens},
            "stream": False,
        },
        timeout=READ_TIMEOUT,
    )
    if response.status_code != 200:
        raise RuntimeError(f"Can't prepare {model}: {response.text[:300]}")


def _load(settings: Settings) -> None:
    """Load the LLM into memory, so the first question doesn't wait for it."""
    llm = settings.active_llm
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
    if response.status_code != 200:
        raise RuntimeError(
            f"The local LLM server can't run {llm.model}: {response.text[:300]}"
        )


def prepare(settings: Settings) -> None:
    if settings.llm_provider != "local":
        return

    llm = settings.active_llm
    embedding = settings.active_embedding

    ollama = _ollama_url(llm.base_url)
    if ollama is None and settings.local_llm_context_tokens:
        raise RuntimeError(
            f"The server at {llm.base_url} isn't Ollama. Set the context size on "
            "that server, and LOCAL_LLM_CONTEXT_TOKENS=0 in .env."
        )
    if ollama is not None:
        if not _has_model(ollama, settings.local_llm_model):
            _download(ollama, settings.local_llm_model)
        if settings.local_llm_context_tokens:
            _set_context(
                ollama,
                settings.local_llm_model,
                llm.model,
                settings.local_llm_context_tokens,
            )

    embedding_server = (
        ollama
        if embedding.base_url == llm.base_url
        else _ollama_url(embedding.base_url)
    )
    if embedding_server is not None and not _has_model(
        embedding_server, embedding.model
    ):
        _download(embedding_server, embedding.model)

    _load(settings)


def main() -> None:
    settings = get_settings()
    try:
        llm = settings.active_llm
        print(f"LLM: {llm.model} ({llm.provider})")
        print(f"Tool search: {settings.active_embedding.model} ({llm.provider})")
        prepare(settings)
    except (RuntimeError, httpx.HTTPError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
