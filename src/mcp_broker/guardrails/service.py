from __future__ import annotations

import importlib
import logging
import pkgutil
from dataclasses import dataclass
from typing import Any

from mcp_broker import chat_metrics
from mcp_broker.guardrails import checks
from mcp_broker.guardrails.base import REGISTRY, Check, Finding, Stage
from mcp_broker.settings import Settings

logger = logging.getLogger(__name__)

CHECK_FAILED = "This could not be checked safely, so it was stopped. Please try again."
REMOVED = "[removed by a guardrail]"


@dataclass(frozen=True)
class GuardrailResult:
    allowed: bool
    reason: str | None = None
    message: str = ""
    safe_text: str | None = None


@dataclass(frozen=True)
class ActiveCheck:
    check: Check
    # Only record what the check finds; change nothing.
    log_only: bool


class Guardrails:
    """Runs the checks that the settings name, in the order they name them."""

    def __init__(self, settings: Settings) -> None:
        for module in pkgutil.iter_modules(checks.__path__):
            importlib.import_module(f"{checks.__name__}.{module.name}")

        configured: dict[Stage, str] = {
            "input": settings.guardrails_input,
            "tool_result": settings.guardrails_tool_result,
            "output": settings.guardrails_output,
        }
        built: dict[str, Check] = {}
        self._checks: dict[Stage, list[ActiveCheck]] = {
            stage: (
                self._build(stage, names, settings, built)
                if settings.guardrails_enabled
                else []
            )
            for stage, names in configured.items()
        }

    @staticmethod
    def _build(
        stage: Stage, names: str, settings: Settings, built: dict[str, Check]
    ) -> list[ActiveCheck]:
        active = []
        for entry in filter(None, (part.strip() for part in names.split(","))):
            name, _, mode = entry.partition(":")
            check_type = REGISTRY.get(name)
            if check_type is None or stage not in check_type.stages:
                known = sorted(n for n, c in REGISTRY.items() if stage in c.stages)
                raise RuntimeError(
                    f"GUARDRAILS_{stage.upper()}: no check named {name!r}. "
                    f"Available: {', '.join(known)}."
                )
            if mode not in {"", "log"}:
                raise RuntimeError(
                    f"GUARDRAILS_{stage.upper()}: {entry!r} should be "
                    f"{name!r} or '{name}:log'."
                )
            if name not in built:
                built[name] = check_type(settings)
            active.append(ActiveCheck(built[name], log_only=mode == "log"))
        return active

    def describe(self) -> str:
        """One line for the startup log."""
        if not any(self._checks.values()):
            return "OFF"
        return "; ".join(
            f"{stage}: "
            + (
                ", ".join(
                    active.check.name + (" (log only)" if active.log_only else "")
                    for active in stage_checks
                )
                or "none"
            )
            for stage, stage_checks in self._checks.items()
        )

    def validate_input(self, text: str) -> GuardrailResult:
        # The question is one line for the checks, the LLM and the history.
        question = " ".join(str(text or "").split())
        if not question:
            return GuardrailResult(
                allowed=False, reason="empty", message="Please enter a valid question."
            )
        return self._validate(question, "input")

    def validate_output(self, text: str) -> GuardrailResult:
        answer = str(text or "").strip()
        if not answer:
            return GuardrailResult(
                allowed=False,
                reason="empty_output",
                message="The response could not be generated safely.",
            )
        return self._validate(answer, "output")

    def clean_tool_result(self, value: Any) -> Any:
        """
        Check every text in an API result. A refused text is replaced, so one
        bad text doesn't cost the user the rest of the answer.
        """
        if not self._checks["tool_result"]:
            return value

        # Results repeat the same names many times.
        seen: dict[str, str] = {}

        def clean(item: Any) -> Any:
            if isinstance(item, str):
                if item not in seen:
                    result = self._validate(item, "tool_result")
                    seen[item] = (
                        result.safe_text or "" if result.allowed else REMOVED
                    )
                return seen[item]
            if isinstance(item, dict):
                return {key: clean(child) for key, child in item.items()}
            if isinstance(item, (list, tuple)):
                return [clean(child) for child in item]
            return item

        return clean(value)

    def _validate(self, text: str, stage: Stage) -> GuardrailResult:
        for active in self._checks[stage]:
            name = active.check.name
            try:
                finding = active.check.run(text, stage)
            except Exception as exc:
                # A check that breaks must not let the text through. The
                # error can quote the text, so only its type is logged.
                logger.error("Guardrail %s failed: %s", name, type(exc).__name__)
                finding = Finding(message=CHECK_FAILED)

            if finding is None:
                continue

            action = "block" if finding.clean_text is None else "mask"
            chat_metrics.guardrail_finding(
                stage, name, "log" if active.log_only else action
            )
            if active.log_only:
                continue
            if finding.clean_text is None:
                return GuardrailResult(
                    allowed=False, reason=name, message=finding.message
                )
            text = finding.clean_text

        return GuardrailResult(allowed=True, safe_text=text)
