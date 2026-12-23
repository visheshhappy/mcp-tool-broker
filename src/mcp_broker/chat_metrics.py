"""
Time and tokens spent on one chat request.

The API opens a ChatMetrics for each request with collect(). The engine, the
LLM client and the embedding client report to it through the module functions
below, which do nothing when no request is being measured (the CLI, sync jobs).

Each request ends as one JSON log line. Questions, answers, tool arguments,
user names and tokens are never part of it: conversation_id is enough to find
the stored messages.

Summary of the logged requests:
    python -m mcp_broker.chat_metrics [file]
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

logger = logging.getLogger("mcp_broker.chat_metrics")


@dataclass
class StepMetrics:
    calls: int = 0
    seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class ChatMetrics:
    status: str = "error"
    conversation_id: str | None = None
    model: str | None = None
    guardrail_reason: str | None = None
    # What the checks found, e.g. "output:secrets:mask". Never the text.
    guardrail_findings: dict[str, int] = field(default_factory=dict)
    steps: dict[str, StepMetrics] = field(default_factory=dict)
    tools: list[dict[str, Any]] = field(default_factory=list)
    llm_calls: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    embedding_tokens: int = 0
    # LLM replies that came without token counts, so that a low total is
    # not mistaken for a cheap request.
    llm_calls_without_usage: int = 0
    # Attempts that failed and were retried or given up on. Their wait is in
    # the step's time.
    llm_failed_attempts: int = 0
    current_step: str | None = None
    started: float = field(default_factory=time.perf_counter)

    def as_dict(self) -> dict[str, Any]:
        total = time.perf_counter() - self.started
        measured = sum(step.seconds for step in self.steps.values())
        steps: dict[str, Any] = {}

        for name, step in self.steps.items():
            entry: dict[str, Any] = {
                "ms": _ms(step.seconds),
                "calls": step.calls,
            }
            if step.input_tokens or step.output_tokens:
                entry["input_tokens"] = step.input_tokens
                entry["output_tokens"] = step.output_tokens
            steps[name] = entry

        return {
            "event": "chat_request",
            "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "conversation_id": self.conversation_id,
            "status": self.status,
            "guardrail_reason": self.guardrail_reason,
            "guardrail_findings": self.guardrail_findings,
            "total_ms": _ms(total),
            "steps": steps,
            "other_ms": _ms(max(0.0, total - measured)),
            "tools": self.tools,
            "llm": {
                "model": self.model,
                "calls": self.llm_calls,
                "input_tokens": self.input_tokens,
                "cached_input_tokens": self.cached_input_tokens,
                "output_tokens": self.output_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "total_tokens": self.input_tokens + self.output_tokens,
                "calls_without_usage": self.llm_calls_without_usage,
                "failed_attempts": self.llm_failed_attempts,
            },
            "embedding_tokens": self.embedding_tokens,
        }


_current: ContextVar[ChatMetrics | None] = ContextVar("chat_metrics", default=None)


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


def _count(value: Any) -> int:
    return value if isinstance(value, int) and value > 0 else 0


# ============================================================
# COLLECTING
# ============================================================


@contextmanager
def collect() -> Iterator[ChatMetrics]:
    """Measure everything done inside the block and log it at the end."""
    metrics = ChatMetrics()
    reset = _current.set(metrics)
    try:
        yield metrics
    finally:
        _current.reset(reset)
        logger.info(json.dumps(metrics.as_dict(), ensure_ascii=False))


@contextmanager
def step(name: str) -> Iterator[None]:
    """Add the block's time to a step. Steps follow each other, never nest."""
    metrics = _current.get()
    if metrics is None:
        yield
        return

    metrics.current_step = name
    entry = metrics.steps.setdefault(name, StepMetrics())
    entry.calls += 1
    started = time.perf_counter()
    try:
        yield
    finally:
        entry.seconds += time.perf_counter() - started
        metrics.current_step = None


@contextmanager
def tool_call(server: str, tool: str) -> Iterator[dict[str, Any]]:
    """Time one API tool call. Set ["success"] on the yielded entry."""
    entry: dict[str, Any] = {"server": server, "tool": tool, "success": False}
    started = time.perf_counter()
    try:
        with step("call_tool"):
            yield entry
    finally:
        entry["ms"] = _ms(time.perf_counter() - started)
        metrics = _current.get()
        if metrics is not None:
            metrics.tools.append(entry)


def guardrail_blocked(reason: str | None) -> None:
    metrics = _current.get()
    if metrics is not None:
        metrics.guardrail_reason = reason


def guardrail_finding(stage: str, check: str, action: str) -> None:
    """Count what a check found. The action is block, mask or log."""
    metrics = _current.get()
    if metrics is not None:
        key = f"{stage}:{check}:{action}"
        metrics.guardrail_findings[key] = metrics.guardrail_findings.get(key, 0) + 1


def llm_usage(model: str, response: dict[str, Any]) -> None:
    """Record the token counts of one Chat Completions response."""
    metrics = _current.get()
    if metrics is None:
        return

    metrics.model = model
    metrics.llm_calls += 1

    usage = response.get("usage")
    if not isinstance(usage, dict):
        metrics.llm_calls_without_usage += 1
        return

    input_tokens = _count(usage.get("prompt_tokens"))
    output_tokens = _count(usage.get("completion_tokens"))
    metrics.input_tokens += input_tokens
    metrics.output_tokens += output_tokens
    # Both are parts of the two counts above, not extra tokens.
    metrics.cached_input_tokens += _count(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    )
    metrics.reasoning_tokens += _count(
        (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    )

    if metrics.current_step is not None:
        entry = metrics.steps[metrics.current_step]
        entry.input_tokens += input_tokens
        entry.output_tokens += output_tokens


def llm_attempt_failed() -> None:
    metrics = _current.get()
    if metrics is not None:
        metrics.llm_failed_attempts += 1


def embedding_usage(response: dict[str, Any]) -> None:
    metrics = _current.get()
    usage = response.get("usage")
    if metrics is not None and isinstance(usage, dict):
        metrics.embedding_tokens += _count(usage.get("total_tokens"))


# ============================================================
# LOGGING
# ============================================================


def configure_logging() -> None:
    """
    Write the metrics lines to stdout and, when CHAT_METRICS_FILE is set, to
    that file as well (10 MB, 5 old files kept).
    """
    load_dotenv()
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    path = os.getenv("CHAT_METRICS_FILE", "").strip()

    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            RotatingFileHandler(
                path, maxBytes=10_000_000, backupCount=5, encoding="utf-8"
            )
        )

    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)


# ============================================================
# SUMMARY
# ============================================================


def percentile(values: list[int], percent: int) -> int:
    """Nearest-rank percentile: always one of the measured values."""
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * percent // 100))
    return ordered[rank - 1]


def summarize(requests: list[dict[str, Any]]) -> str:
    if not requests:
        return "No chat requests logged yet."

    statuses: dict[str, int] = {}
    steps: dict[str, list[int]] = {}
    for request in requests:
        statuses[request["status"]] = statuses.get(request["status"], 0) + 1
        for name, entry in request["steps"].items():
            steps.setdefault(name, []).append(entry["ms"])

    rows = [("total", [request["total_ms"] for request in requests])]
    rows += sorted(steps.items(), key=lambda item: -sum(item[1]))

    lines = [
        f"{len(requests)} requests: "
        + ", ".join(f"{count} {name}" for name, count in sorted(statuses.items())),
        "",
        f"{'Time per request (ms)':<24}{'requests':>9}{'average':>9}{'p50':>8}{'p95':>8}{'max':>8}",
    ]
    for name, values in rows:
        lines.append(
            f"{name:<24}{len(values):>9}{round(sum(values) / len(values)):>9}"
            f"{percentile(values, 50):>8}{percentile(values, 95):>8}{max(values):>8}"
        )

    lines += ["", f"{'LLM tokens':<24}{'average':>9}{'max':>9}{'sum':>11}"]
    for key in (
        "input_tokens",
        "cached_input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "total_tokens",
    ):
        values = [request["llm"][key] for request in requests]
        lines.append(
            f"{key:<24}{round(sum(values) / len(values)):>9}{max(values):>9}{sum(values):>11}"
        )

    missing = sum(request["llm"]["calls_without_usage"] for request in requests)
    if missing:
        lines.append(f"{missing} LLM calls gave no token counts and are not included.")

    return "\n".join(lines)


def _read(path: Path) -> list[dict[str, Any]]:
    requests = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict) and entry.get("event") == "chat_request":
            requests.append(entry)
    return requests


def main() -> None:
    default = Path(__file__).resolve().parents[2] / "logs" / "chat-metrics.jsonl"
    path = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else os.getenv("CHAT_METRICS_FILE", "").strip() or default
    )
    if not path.is_file():
        sys.exit(f"No metrics file at {path}.")
    print(summarize(_read(path)))


if __name__ == "__main__":
    main()
